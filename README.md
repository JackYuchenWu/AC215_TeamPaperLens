# Dish-to-Menu Matcher

Upload a dish photo and one or more menu photos; the API returns which menu item the dish is, with a
ranked list and a confidence level. Qwen3.5-9B reads the menus; SigLIP 2 So400m, fine-tuned with LoRA,
matches the photo against the items.

## Changes since MS2

| Area | MS2 | MS3 |
|---|---|---|
| Menu reading | PaddleOCR + rules | Qwen3.5-9B (vLLM) on a GPU VM |
| Matching | zero-shot CLIP B/32 | SigLIP 2 So400m + LoRA adapter fine-tuned on Chinese and Bangladeshi dishes |
| Training | local CPU containers | serverless Vertex AI custom job (1× L4), tracked in W&B |
| Backend | local Docker Compose | Cloud Run (`dishmatch-api`) + GPU model server on a VM |
| Monitoring | – | structured JSON logs in Cloud Logging |
| New code | – | `src/finetune-data`, `src/model-finetune`, `src/deployment/deploy_cloudrun.sh`, adapter loading in `src/model-server/scorer` |

## Architecture

```
 client ──HTTPS──► Cloud Run: api-service (FastAPI, no weights) ──VPC──► GPU VM (L4): vLLM Qwen3.5-9B :8001
                                                                                     scorer SigLIP 2 + LoRA :8003
 Vertex AI custom job (L4): finetune-data shards (GCS) ──► LoRA training ──► adapter + metrics (GCS) ──► W&B
```

## Repository

```
src/api-service/      backend API (FastAPI)              src/model-server/   vLLM + SigLIP scorer (GPU VM)
src/finetune-data/    dataset build (dedupe, splits)     src/model-finetune/ LoRA trainer, Vertex job scripts
src/dishmatch-core/   shared schemas, prompts, logging   src/deployment/     VM, Cloud Run, adapter scripts
src/ml-workflow/      Vertex AI pipeline (KFP)
docs/ms3/             MS3 evidence (screenshots)         reports/ms3/        work log, results
```

## Training (reproduce)

Data: BD-Food33 (33 dishes) and CNFOOD-241 (241 dishes) in `./Datasets`. Shards: 68,231 train /
3,753 val / 9,408 test images, data fingerprint `431d037a2704`.

```bash
cp .env.example .env                                   # set GCP_PROJECT, WANDB_API_KEY
docker compose -f docker-compose.pipeline.yml --profile finetune run --rm finetune-data
gcloud storage rsync -r data/finetune/v1 gs://ac215-513523-dishmatch/finetune/v1
BUILD=local bash src/model-finetune/vertex/build_image.sh               # image -> Artifact Registry
VERTEX_SA=none bash src/model-finetune/vertex/submit.sh all             # baseline, LoRA, text-only LoRA in one job
gcloud ai custom-jobs list --project ac215-513523 --region us-central1  # status
```

**Vertex job:** `g2-standard-8` with 1× NVIDIA L4 in us-central1. The image is
`us-central1-docker.pkg.dev/ac215-513523/dishmatch/model-finetune`. The data comes from GCS, and the
outputs go to `gs://ac215-513523-dishmatch/finetune-runs/<run>/model/{baseline,lora,lora-text}`.
Every submitted job spec is kept in `src/model-finetune/vertex/jobs/`.

**Model:** LoRA with rank 16 and alpha 32 on the q/k/v/out projections of both towers, training
7.96M of 1.14B parameters. Training uses a sigmoid loss with several positives per text, 2 epochs,
and batches of 64 photos: 32 dishes × 2 photos each, from one cuisine. Details are in
[src/model-finetune/README.md](src/model-finetune/README.md).

**W&B:** project `wuzongmian-harvard-university/dishmatch-siglip`. The jobs log offline, and you
upload with `bash src/model-finetune/sync_wandb.sh data/finetune-runs/<run>`. See
[docs/ms3/wandb_experiment_tracking.md](docs/ms3/wandb_experiment_tracking.md).

**Results** (test set, top-1 on a 10-item menu):

| | Zero-shot | LoRA, text tower | **LoRA, both towers** |
|---|---|---|---|
| CNFOOD-241 (8,514 photos) | 0.891 | 0.977 | **0.981** |
| BD-Food33 (174 photos) | 0.937 | 1.000 | **1.000** |
| MS2 photos (720, never trained on) | 0.871 | 0.882 | 0.872 |

## Deployment (Cloud Run)

```bash
bash src/deployment/vm_bind_internal.sh      # once: model server listens on the VM's internal IP
bash src/deployment/deploy_cloudrun.sh       # build, push, deploy, smoke test; rerun to redeploy
bash src/deployment/pull_adapter.sh gs://ac215-513523-dishmatch/finetune-runs/all-vertex-v3/model/lora   # serve the adapter from GCS
```

**Service:** `dishmatch-api` in us-west1, with 1 vCPU, 1 GiB memory, a 300 s timeout and 0 to 3
instances. It allows unauthenticated access.

**Connection to the models:** Cloud Run uses Direct VPC egress to reach the VM's internal IP.
`MODEL_API_KEY` comes from Secret Manager.

**Redeploy and rollback:** rerun the deploy script, or set `SKIP_BUILD=1` for a configuration-only
change. To roll back, run `gcloud run services update-traffic dishmatch-api --region us-west1 --to-revisions <rev>=100`.

The full configuration is in [src/deployment/README.md](src/deployment/README.md#serverless-backend-on-cloud-run-ms3).
The models answer only while the GPU VM runs, which you start with `make vm-start`.

## ML pipeline (Vertex AI Pipelines)

`prepare-data` → `baseline-zeroshot` → LoRA rank sweep (r = 4, 8, 16, 32) → `select-best` →
`export-scorer`. It is one KFP pipeline built from the project's containers, and the best rank is
picked on validation. The raw datasets are in `gs://ac215-513523-dishmatch/raw/v1`. The winner is
exported as a merged model to `gs://…/models/scorer/<model_id>/`, and `latest.json` is updated only
if it beats zero-shot and the current model. Details: [src/ml-workflow/README.md](src/ml-workflow/README.md).

**Full run** `dishmatch-siglip-finetune-20261111023433`: succeeded in 8 h 05 min on one L4. Each rank
ran 1 epoch (1,067 steps, about 2 h). W&B runs are named `full-20261111-023432-lora-r<rank>`.

| Rank (alpha = 2r) | Trainable params | Val score | CNFOOD menu top-1 | BD menu top-1 | MS2 photos | CNFOOD top-1 |
|---|---|---|---|---|---|---|
| zero-shot | 0 | 0.914 | 0.891 | 0.937 | 0.871 | 0.524 |
| 4 | 2.0M | 0.9815 | 0.971 | 1.000 | 0.871 | 0.743 |
| 8 | 4.0M | 0.9833 | 0.974 | 1.000 | 0.875 | 0.761 |
| 16 | 8.0M | 0.9848 | 0.977 | 1.000 | 0.864 | 0.780 |
| **32** (selected) | 15.9M | **0.9857** | **0.978** | 1.000 | 0.872 | **0.793** |

Accuracy rises slowly with rank, and rank 4 already gets most of the gain. Rank 32 was not exported:
its 1-epoch score on CNFOOD (0.978) is below the served 2-epoch rank-16 model `all-vertex-v3-lora`
(0.981), so `latest.json` still points to that model.

```bash
bash src/ml-workflow/run.sh --smoke     # quick end-to-end run
bash src/ml-workflow/run.sh             # full run with the rank sweep
```

## API

Base URL: the Cloud Run service URL, or `http://localhost:8000` locally. Interactive docs are at `/docs`.

| Method | Path | Input | Output |
|---|---|---|---|
| POST | `/api/match` | `dish_image`, `menu_images` (1–5), `top_k`, `explain` | menus, ranking, decision, timings |
| POST | `/api/menu/parse` | `menu_images` | parsed menu items |
| POST | `/api/match/text` | `dish_image`, `dish_names` (comma-separated) | ranking |
| GET | `/api/version` | – | model ids, versions, thresholds |
| GET | `/health` | – | status of the gate, read and match stages |

```bash
curl -s $URL/health
curl -s -F dish_image=@reports/ms2/sample/dish_photo.jpg -F menu_images=@reports/ms2/sample/menu_photo.png $URL/api/match
curl -s -F dish_image=@reports/ms2/sample/dish_photo.jpg -F "dish_names=kung pao chicken, mapo tofu" $URL/api/match/text
```

Errors are returned as `{"error", "detail"}` with one of these statuses:
- **400:** bad input.
- **422:** an image failed the input check, or no menu items were found.
- **503:** a model is unavailable.
- **504:** a model timed out.

**Tests:** 49 tests, all using fake models, so they need no network and no weights.

```bash
make test             # api-service + dishmatch-core (33)
make finetune-test    # finetune-data + model-finetune (16)
```

## Monitoring

The API writes one JSON line per request (`event=request`: path, status, latency_ms) and one per
match (`event=match`: stage timings, confidence). With `LOG_FORMAT=json` on Cloud Run, Cloud Logging
stores these lines as `jsonPayload` fields you can query.

```bash
make cloudrun-logs                                     # latest requests in a table
gcloud logging read 'resource.type="cloud_run_revision" AND jsonPayload.status>=500' --project ac215-513523
```

Cloud Run's metrics page shows the request count, latency percentiles, error rate and instance
count. Vertex training logs are under Vertex AI → Training → Custom jobs → Logs.

## Evidence

- **Training runs and rank sweep tracked in W&B:** [docs/ms3/wandb_experiment_tracking.md](docs/ms3/wandb_experiment_tracking.md),
  with screenshots in `docs/ms3/img/`.
- **Pipeline run:** `gs://ac215-513523-dishmatch/finetune-runs/full-20261111-023432/sweep_summary.json`,
  and the Vertex AI → Pipelines console.
- **Work log, Vertex timeline and results:** [reports/ms3/finetune_worklog_2026-11-07.md](reports/ms3/finetune_worklog_2026-11-07.md).
- **Deployed service answering curl:** the screenshot is still to be added in `docs/ms3/`, after the
  first Cloud Run deploy.

## Local development

```bash
make vm-start && make tunnel     # GPU VM + SSH tunnel to the model ports
make up                          # frontend :3000, backend :8000
make vm-stop
```
