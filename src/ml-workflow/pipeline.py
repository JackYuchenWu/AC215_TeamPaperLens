"""Vertex AI Pipeline: build the dataset, evaluate zero-shot, sweep LoRA ranks, select, export the scorer.

    prepare-data (CPU) -> baseline (L4) -> lora r=4 -> r=8 -> ... (L4, one at a time) -> select-best -> export-scorer

Outputs follow STORAGE.md: training variants in gs://<bucket>/finetune-runs/<run>/model/<variant>/
(<variant> = baseline | lora-r<rank>), the exported scorer in gs://<bucket>/models/scorer/<run>-<variant>/
and the pointer gs://<bucket>/models/scorer/latest.json.

Each step is one of the project's own containers:
    prepare-data   src/finetune-data  (python -m finetune_data.cloud)   raw GCS datasets -> shards on GCS
    baseline/lora  src/model-finetune (python -m finetune.train)        shards -> adapter, metrics.json on GCS
    select-best    lightweight Python component                         metrics -> Vertex metrics, best variant
    export-scorer  src/model-finetune (python -m finetune.export)       merged float16 model -> models/scorer/

The LoRA steps run sequentially (parallelism 1: the project's quota is one L4). The best rank is chosen
on the VALIDATION score, so the test numbers stay an unbiased estimate; export-scorer publishes it only
if it reaches the absolute floor, beats zero-shot on CNFOOD-241 and BD-Food33, does not hurt the MS2
photos, and is not worse than the model in latest.json (thresholds.json, passed in by run_pipeline.py).
Images are read from the environment when this module is imported (run_pipeline.py sets them), so a
compiled pipeline.json pins exact image tags.
"""

# no `from __future__ import annotations`: KFP reads the component type annotations at runtime
import os
from typing import List, NamedTuple

from kfp import dsl

DATA_IMAGE = os.environ.get("DATA_IMAGE", "us-central1-docker.pkg.dev/ac215-513523/dishmatch/finetune-data:latest")
TRAIN_IMAGE = os.environ.get("TRAIN_IMAGE", "us-central1-docker.pkg.dev/ac215-513523/dishmatch/model-finetune:latest")
GPU = os.environ.get("PIPELINE_GPU", "NVIDIA_L4")
# L4s in us-central1 are often sold out: a GPU job that waits ~30 min without capacity fails with
# "Resources are insufficient". Retry such steps instead of failing the whole pipeline (8 attempts,
# 10 min apart: about 5 h of shortage per step).
GPU_RETRIES = int(os.environ.get("PIPELINE_GPU_RETRIES", "8"))


def on_gpu(task):
    task.set_accelerator_type(GPU).set_accelerator_limit(1).set_cpu_limit("8").set_memory_limit("32G")
    task.set_retry(num_retries=GPU_RETRIES, backoff_duration="600s", backoff_factor=1.0, backoff_max_duration="600s")
    return task


# $0 data uri  $1 out_root  $2 run  $3 variant name  $4 lora_target  $5 rank  $6 alpha (0 = 2*rank)
# $7 epochs  $8 max_steps  $9 eval_max_per_source  $10 metrics output path.
# LoRA variants are named <name>-r<rank>; the W&B / model-card run name is <run>-<variant>.
TRAIN_SCRIPT = r"""
set -euo pipefail
r="${5%.*}"; alpha="${6%.*}"            # loop items can arrive as "4.0" (list parameters are JSON numbers)
variant="$3"
if [ "$4" != "none" ]; then variant="$3-r$r"; fi
if [ "$alpha" = "0" ]; then alpha=$((2 * r)); fi
python -m finetune.train --data-dir "$0" --output-dir "$1/$variant" --run-name "$2-$variant" --lora-target "$4" \
  --lora-r "$r" --lora-alpha "$alpha" --epochs "$7" --max-steps "${8%.*}" --eval-max-per-source "${9%.*}" \
  --wandb-mode offline --tags "pipeline,$variant"
mkdir -p "$(dirname "${10}")"
printf '%s' "$1/$variant/metrics.json" > "${10}"
"""


@dsl.container_component
def prepare_data(raw_uri: str, out_uri: str, limit_per_class: int, data_uri: dsl.OutputPath(str)):
    return dsl.ContainerSpec(image=DATA_IMAGE, command=["python", "-m", "finetune_data.cloud"],
                             args=["--raw-uri", raw_uri, "--out-uri", out_uri, "--limit-per-class", limit_per_class,
                                   "--data-uri-out", data_uri])


@dsl.container_component
def train(data_uri: str, out_root: str, run: str, name: str, lora_target: str, lora_r: int, lora_alpha: int,
          epochs: float, max_steps: int, eval_max_per_source: int, metrics_uri: dsl.OutputPath(str)):
    return dsl.ContainerSpec(image=TRAIN_IMAGE, command=["bash", "-c", TRAIN_SCRIPT],
                             args=[data_uri, out_root, run, name, lora_target, lora_r, lora_alpha, epochs, max_steps,
                                   eval_max_per_source, metrics_uri])


@dsl.container_component
def export_scorer(source: str, baseline: str, models_root: str, max_regression: float, min_gain: float,
                  min_menu_top1: float, decision: dsl.OutputPath(str)):
    return dsl.ContainerSpec(image=TRAIN_IMAGE, command=["python", "-m", "finetune.export"],
                             args=["--source", source, "--baseline", baseline, "--models-root", models_root,
                                   "--max-regression", max_regression, "--min-gain", min_gain,
                                   "--min-menu-top1", min_menu_top1,
                                   "--pipeline-job", dsl.PIPELINE_JOB_NAME_PLACEHOLDER, "--decision-out", decision])


@dsl.component(base_image="python:3.12-slim", packages_to_install=["google-cloud-storage>=2.18"])
def select_best(baseline_metrics: str, lora_metrics: List[str], summary_uri: str, metrics: dsl.Output[dsl.Metrics]
                ) -> NamedTuple("Outputs", [("best_uri", str), ("baseline_uri", str), ("best_rank", int)]):
    """Pick the LoRA variant with the best VALIDATION score; log every rank's numbers; write a summary."""
    import json
    from collections import namedtuple

    from google.cloud import storage

    client = storage.Client()

    def split(uri: str) -> tuple:
        bucket, _, name = uri[len("gs://"):].partition("/")
        return bucket, name

    def load(uri: str) -> dict:
        b, n = split(uri)
        return json.loads(client.bucket(b).blob(n).download_as_text())

    base = load(baseline_metrics)["test"]
    for key in ("cnfood241/en", "bd33/en", "ccap/en"):
        if key in base:
            metrics.log_metric(f"zeroshot_{key.replace('/', '_')}_menu_top1", round(base[key]["menu_top1"], 4))
    runs = []
    for uri in lora_metrics:
        m = load(uri)
        folder = uri.rsplit("/", 1)[0]
        card = load(folder + "/model_card.json")
        t = m["test"]
        row = {"rank": card["lora"]["r"], "variant": folder.rsplit("/", 1)[-1], "uri": folder,
               "model_id": card["config"]["run_name"], "val_score": round(m["best_val_score"], 4),
               "best_step": m["best_step"],
               "test_menu_top1": {k: round(v["menu_top1"], 4) for k, v in t.items()},
               "test_top1": {k: round(v["top1"], 4) for k, v in t.items()},
               "images_per_s": round(m["train_log"][-1]["images_per_s"], 1) if m.get("train_log") else None,
               "trainable_params": card["params"]["trainable"]}
        runs.append(row)
        metrics.log_metric(f"r{row['rank']}_val_score", row["val_score"])
        for key in ("cnfood241/en", "bd33/en", "ccap/en"):
            if key in t:
                metrics.log_metric(f"r{row['rank']}_{key.replace('/', '_')}_menu_top1", row["test_menu_top1"][key])
    runs.sort(key=lambda r: r["rank"])
    best = max(runs, key=lambda r: r["val_score"])
    metrics.log_metric("best_rank", best["rank"])
    summary = {"baseline_test_menu_top1": {k: round(v["menu_top1"], 4) for k, v in base.items()}, "runs": runs,
               "best": best["variant"], "selected_on": "validation score"}
    b, n = split(summary_uri)
    client.bucket(b).blob(n).upload_from_string(json.dumps(summary, indent=1), content_type="application/json")
    print(json.dumps(summary))
    out = namedtuple("Outputs", ["best_uri", "baseline_uri", "best_rank"])
    return out(best["uri"], baseline_metrics.rsplit("/", 1)[0], best["rank"])


@dsl.pipeline(name="dishmatch-siglip-finetune",
              description="Dataset build, zero-shot baseline, LoRA rank sweep of SigLIP 2, selection, scorer export")
def finetune_pipeline(raw_uri: str, data_uri: str, run: str, run_root: str, models_root: str, summary_uri: str,
                      lora_ranks: List[int] = [4, 8, 16, 32], limit_per_class: int = 0, lora_target: str = "both",
                      epochs: float = 1.0, max_steps: int = 0, eval_max_per_source: int = 0,
                      max_regression: float = 0.02, min_gain: float = 0.0, min_menu_top1: float = 0.95):
    data = prepare_data(raw_uri=raw_uri, out_uri=data_uri, limit_per_class=limit_per_class)
    data.set_display_name("prepare-data").set_cpu_limit("8").set_memory_limit("32G")

    baseline = train(data_uri=data.outputs["data_uri"], out_root=run_root, run=run, name="baseline",
                     lora_target="none", lora_r=16, lora_alpha=0, epochs=epochs, max_steps=max_steps,
                     eval_max_per_source=eval_max_per_source)
    on_gpu(baseline.set_display_name("baseline-zeroshot"))

    with dsl.ParallelFor(items=lora_ranks, parallelism=1, name="lora-rank-sweep") as rank:   # one L4 at a time
        lora = train(data_uri=data.outputs["data_uri"], out_root=run_root, run=run, name="lora",
                     lora_target=lora_target, lora_r=rank, lora_alpha=0, epochs=epochs, max_steps=max_steps,
                     eval_max_per_source=eval_max_per_source)
        on_gpu(lora.set_display_name("lora-train").after(baseline))

    best = select_best(baseline_metrics=baseline.outputs["metrics_uri"],
                       lora_metrics=dsl.Collected(lora.outputs["metrics_uri"]), summary_uri=summary_uri)
    best.set_display_name("select-best")

    exp = export_scorer(source=best.outputs["best_uri"], baseline=best.outputs["baseline_uri"],
                        models_root=models_root, max_regression=max_regression, min_gain=min_gain,
                        min_menu_top1=min_menu_top1)
    exp.set_display_name("export-scorer").set_cpu_limit("8").set_memory_limit("32G")
