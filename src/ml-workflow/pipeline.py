"""Vertex AI Pipeline: build the dataset, evaluate zero-shot, fine-tune with LoRA, compare, promote.

    prepare-data (CPU)  ->  baseline (L4, zero-shot eval)  ->  lora (L4, train + eval)  ->  compare-and-promote

Each step is one of the project's own containers:
    prepare-data   src/finetune-data  (python -m finetune_data.cloud)   raw GCS datasets -> shards on GCS
    baseline/lora  src/model-finetune (python -m finetune.train)        shards -> adapter, metrics.json on GCS
    compare        lightweight Python component                         metrics -> Vertex metrics + promotion

The two GPU steps run one after the other (the project's quota is one L4). Images are read from the
environment when this module is imported (run_pipeline.py sets them), so a compiled pipeline.json
pins exact image tags.
"""

# no `from __future__ import annotations`: KFP reads the component type annotations at runtime
import os

from kfp import dsl

DATA_IMAGE = os.environ.get("DATA_IMAGE", "us-central1-docker.pkg.dev/ac215-513523/dishmatch/finetune-data:latest")
TRAIN_IMAGE = os.environ.get("TRAIN_IMAGE", "us-central1-docker.pkg.dev/ac215-513523/dishmatch/model-finetune:latest")
GPU = os.environ.get("PIPELINE_GPU", "NVIDIA_L4")

TRAIN_SCRIPT = """
set -euo pipefail
python -m finetune.train --data-dir "$0" --output-dir "$1/$2" --run-name "$2" --lora-target "$3" \
  --lora-r "$4" --lora-alpha "$5" --epochs "$6" --max-steps "$7" --eval-max-per-source "$8" \
  --wandb-mode offline --tags "pipeline,$2"
mkdir -p "$(dirname "$9")"
printf '%s' "$1/$2/metrics.json" > "$9"
"""


@dsl.container_component
def prepare_data(raw_uri: str, out_uri: str, limit_per_class: int, data_uri: dsl.OutputPath(str)):
    return dsl.ContainerSpec(image=DATA_IMAGE, command=["python", "-m", "finetune_data.cloud"],
                             args=["--raw-uri", raw_uri, "--out-uri", out_uri, "--limit-per-class", limit_per_class,
                                   "--data-uri-out", data_uri])


@dsl.container_component
def train(data_uri: str, out_root: str, name: str, lora_target: str, lora_r: int, lora_alpha: int, epochs: float,
          max_steps: int, eval_max_per_source: int, metrics_uri: dsl.OutputPath(str)):
    return dsl.ContainerSpec(image=TRAIN_IMAGE, command=["bash", "-c", TRAIN_SCRIPT],
                             args=[data_uri, out_root, name, lora_target, lora_r, lora_alpha, epochs, max_steps,
                                   eval_max_per_source, metrics_uri])


@dsl.component(base_image="python:3.12-slim", packages_to_install=["google-cloud-storage>=2.18"])
def compare_and_promote(baseline_metrics: str, lora_metrics: str, promote_uri: str, min_gain: float,
                        max_regression: float, metrics: dsl.Output[dsl.Metrics]) -> str:
    """Promote the adapter if menu top-1 rises on CNFOOD-241 and BD-Food33 and the MS2 photos do not
    drop by more than max_regression. Promotion copies the run folder to promote_uri."""
    import json

    from google.cloud import storage

    client = storage.Client()

    def load(uri: str) -> dict:
        bucket, _, name = uri[len("gs://"):].partition("/")
        return json.loads(client.bucket(bucket).blob(name).download_as_text())

    base, lora = load(baseline_metrics)["test"], load(lora_metrics)["test"]
    for key in sorted(lora):
        for m in ("top1", "menu_top1", "match_ece"):
            metrics.log_metric(f"{key.replace('/', '_')}_{m}_zeroshot", round(base[key][m], 4))
            metrics.log_metric(f"{key.replace('/', '_')}_{m}_lora", round(lora[key][m], 4))
    gains = {k: lora[k]["menu_top1"] - base[k]["menu_top1"] for k in ("cnfood241/en", "bd33/en") if k in lora}
    drop = base.get("ccap/en", {}).get("menu_top1", 0) - lora.get("ccap/en", {}).get("menu_top1", 0)
    promote = all(g >= min_gain for g in gains.values()) and drop <= max_regression
    metrics.log_metric("promoted", int(promote))

    if promote:
        src_bucket, _, src_prefix = lora_metrics[len("gs://"):].partition("/")
        src_prefix = src_prefix.rsplit("/", 1)[0] + "/"
        dst_bucket, _, dst_prefix = promote_uri[len("gs://"):].partition("/")
        sb, db = client.bucket(src_bucket), client.bucket(dst_bucket)
        for blob in client.list_blobs(src_bucket, prefix=src_prefix):
            rel = blob.name[len(src_prefix):]
            if rel.startswith(("adapter/", "scale_bias.json", "model_card.json", "metrics.json")):
                sb.copy_blob(blob, db, dst_prefix.rstrip("/") + "/" + rel)
    decision = {"promoted": promote, "menu_top1_gain": gains, "ms2_photos_drop": round(drop, 4),
                "adapter": promote_uri if promote else None, "source": lora_metrics.rsplit("/", 1)[0]}
    print(json.dumps(decision))
    return json.dumps(decision)


@dsl.pipeline(name="dishmatch-siglip-finetune",
              description="Dataset build, zero-shot baseline, LoRA fine-tuning of SigLIP 2, comparison and promotion")
def finetune_pipeline(raw_uri: str, data_uri: str, run_root: str, promote_uri: str, limit_per_class: int = 0,
                      lora_target: str = "both", lora_r: int = 16, lora_alpha: int = 32, epochs: float = 2.0,
                      max_steps: int = 0, eval_max_per_source: int = 0, min_gain: float = 0.0,
                      max_regression: float = 0.02):
    data = prepare_data(raw_uri=raw_uri, out_uri=data_uri, limit_per_class=limit_per_class)
    data.set_display_name("prepare-data").set_cpu_limit("8").set_memory_limit("32G")

    baseline = train(data_uri=data.outputs["data_uri"], out_root=run_root, name="baseline", lora_target="none",
                     lora_r=lora_r, lora_alpha=lora_alpha, epochs=epochs, max_steps=max_steps,
                     eval_max_per_source=eval_max_per_source)
    baseline.set_display_name("baseline-zeroshot")

    lora = train(data_uri=data.outputs["data_uri"], out_root=run_root, name="lora", lora_target=lora_target,
                 lora_r=lora_r, lora_alpha=lora_alpha, epochs=epochs, max_steps=max_steps,
                 eval_max_per_source=eval_max_per_source)
    lora.set_display_name("lora-train").after(baseline)       # one L4 at a time

    for task in (baseline, lora):
        task.set_accelerator_type(GPU).set_accelerator_limit(1).set_cpu_limit("8").set_memory_limit("32G")

    compare = compare_and_promote(baseline_metrics=baseline.outputs["metrics_uri"],
                                  lora_metrics=lora.outputs["metrics_uri"], promote_uri=promote_uri,
                                  min_gain=min_gain, max_regression=max_regression)
    compare.set_display_name("compare-and-promote")
