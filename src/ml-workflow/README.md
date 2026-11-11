# ml-workflow: Vertex AI Pipeline

One pipeline automates the whole fine-tuning workflow. Each step reuses one of the project's own
containers.

```
prepare-data (8 CPU)  ──►  baseline-zeroshot (1× L4)  ──►  lora-train (1× L4)  ──►  compare-and-promote
raw datasets → shards      SigLIP 2 zero-shot eval         LoRA training + eval     metrics + promotion
```

| Step | Container | What it does |
|---|---|---|
| `prepare-data` | `finetune-data` (`python -m finetune_data.cloud`) | Downloads the raw datasets from `gs://…/raw/v1`, then decodes, deduplicates, splits and shards them. Writes to `gs://…/finetune/<version>`. Skips the work if that version was already built with the same configuration |
| `baseline-zeroshot` | `model-finetune` | Zero-shot evaluation of SigLIP 2 on the test set → `gs://…/pipeline-runs/<run>/baseline/metrics.json` |
| `lora-train` | `model-finetune` | LoRA fine-tuning and evaluation → `gs://…/pipeline-runs/<run>/lora/` (adapter, metrics, model card, W&B log) |
| `compare-and-promote` | Python (`google-cloud-storage`) | Logs zero-shot vs LoRA metrics to the Vertex UI. If menu top-1 rises on CNFOOD-241 and BD-Food33, and the MS2 photos drop by no more than `max_regression`, it copies the adapter to `gs://…/models/siglip-lora/<run>/` |

The GPU steps run one after another, because the project has one L4. Caching is on, so a rerun with
the same inputs skips the steps that already succeeded.

## Run

```bash
bash src/ml-workflow/run.sh --smoke          # 20 photos per class, 60 steps: tests the whole pipeline in about 40 min
bash src/ml-workflow/run.sh                  # full: whole dataset, 2 epochs, about 5 h
bash src/ml-workflow/run.sh --lora-r 32      # another LoRA rank
bash src/ml-workflow/run.sh --compile-only   # regenerate pipeline.json only
```

`run.sh` builds a small submitter image with `kfp` and `google-cloud-aiplatform`, compiles
`pipeline.py` to `pipeline.json`, and submits it with your gcloud credentials. Nothing else runs
locally. Follow the run in the console under Vertex AI → Pipelines.

## Parameters

| Parameter | Default | |
|---|---|---|
| `raw_uri` | `gs://ac215-513523-dishmatch/raw/v1` | BD-Food33/, CNFOOD-241.zip, chinese_food_caption/ |
| `data_uri` | `gs://…/finetune/v1` (smoke: `finetune/smoke`) | dataset version to build or reuse |
| `lora_target`, `lora_r`, `lora_alpha` | `both`, 16, 32 | adapter |
| `epochs`, `max_steps` | 2, 0 | training length |
| `limit_per_class`, `eval_max_per_source` | 0, 0 | subsampling (smoke run) |
| `min_gain`, `max_regression` | 0.0, 0.02 | promotion rule |

## Requirements

- **Images:** `us-central1-docker.pkg.dev/ac215-513523/dishmatch/finetune-data:latest` and
  `…/model-finetune:latest`.
- **Raw data:** in `gs://ac215-513523-dishmatch/raw/v1`.
- **Service account:** pipeline steps run as the project's default compute service account. Set
  `PIPELINE_SA` to use another one. The submitting account needs **Service Account User** on that
  account:

```bash
gcloud iam service-accounts add-iam-policy-binding 155769169649-compute@developer.gserviceaccount.com \
  --project ac215-513523 --member user:<account> --role roles/iam.serviceAccountUser
```
