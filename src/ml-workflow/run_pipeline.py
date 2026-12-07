"""Compile the pipeline to pipeline.json and submit it to Vertex AI Pipelines.

    python run_pipeline.py --smoke                # small subset, ranks 4 and 8, 60 steps each
    python run_pipeline.py                        # full: whole dataset, ranks 4,8,16,32, 1 epoch each (~8 h)
    python run_pipeline.py --ranks 8,16 --epochs 2
    python run_pipeline.py --compile-only

Credentials: application default credentials, or an access token in GCP_TOKEN (what
src/ml-workflow/run.sh passes from `gcloud auth print-access-token`).
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="20 photos per class, 60 steps, 200 eval photos per source")
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--project", default=os.environ.get("VERTEX_PROJECT") or os.environ.get("GCP_PROJECT", "ac215-513523"))
    p.add_argument("--region", default=os.environ.get("VERTEX_REGION", "us-central1"))
    p.add_argument("--bucket", default=os.environ.get("GCS_BUCKET") or "ac215-513523-dishmatch")
    p.add_argument("--data-version", default="")
    p.add_argument("--ranks", default="4,8,16,32", help="LoRA ranks to sweep (alpha = 2 x rank)")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--no-cache", action="store_true")
    a = p.parse_args()

    import pipeline                                     # reads DATA_IMAGE / TRAIN_IMAGE from the environment
    from kfp import compiler

    spec = HERE / "pipeline.json"
    compiler.Compiler().compile(pipeline.finetune_pipeline, str(spec))
    print(f"compiled {spec} (data image {pipeline.DATA_IMAGE}, train image {pipeline.TRAIN_IMAGE})")
    if a.compile_only:
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run = f"{'smoke' if a.smoke else 'full'}-{stamp}"
    gs = f"gs://{a.bucket}"
    version = a.data_version or ("smoke" if a.smoke else "v1")
    params = {
        "raw_uri": f"{gs}/raw/v1",
        "data_uri": f"{gs}/finetune/{version}",
        "run": run,
        "run_root": f"{gs}/finetune-runs/{run}/model",
        "models_root": f"{gs}/models/{'scorer-smoke' if a.smoke else 'scorer'}",
        "summary_uri": f"{gs}/finetune-runs/{run}/sweep_summary.json",
        "lora_ranks": [int(r) for r in a.ranks.split(",")],
        "epochs": a.epochs,
    }
    if a.smoke:
        params.update(limit_per_class=20, max_steps=60, eval_max_per_source=200, lora_ranks=[4, 8])

    from google.cloud import aiplatform

    creds = None
    if os.environ.get("GCP_TOKEN"):
        from google.oauth2.credentials import Credentials

        creds = Credentials(os.environ["GCP_TOKEN"])
    aiplatform.init(project=a.project, location=a.region, staging_bucket=f"{gs}/pipeline-staging", credentials=creds)
    job = aiplatform.PipelineJob(display_name=f"dishmatch-siglip-{run}", template_path=str(spec),
                                 pipeline_root=f"{gs}/pipeline-root", parameter_values=params,
                                 enable_caching=not a.no_cache, labels={"app": "dishmatch", "run": run})
    job.submit(service_account=os.environ.get("PIPELINE_SA") or None)
    print(json.dumps({"run": run, "job": job.resource_name, "console": job._dashboard_uri(), "params": params}, indent=1))


if __name__ == "__main__":
    main()
