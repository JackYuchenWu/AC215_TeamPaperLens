# Dish-to-Menu Matcher

Upload a dish photo and one or more menu photos; the API returns which menu item the dish is, with a
ranked list and a confidence level. Qwen3.5-9B reads the menus; SigLIP 2 So400m, fine-tuned with LoRA,
matches the photo against the items.

## Changes since MS2

| Area | MS2 | MS3 |
|---|---|---|
| Menu reading | PaddleOCR + rules | Qwen3.5-9B (vLLM) as a Cloud Run GPU service |
| Matching | zero-shot CLIP B/32 | SigLIP 2 So400m + LoRA fine-tuned on Chinese and Bangladeshi dishes, merged and served from the bucket |
| Training | local CPU containers | serverless Vertex AI custom job (1× L4), tracked in W&B; a Vertex AI pipeline runs data → baseline → LoRA rank sweep → select → export |
| Deployment | local Docker Compose | everything on Cloud Run: the public app (web + api) and two private model services, all scaling to zero |
| Monitoring | – | structured JSON logs in Cloud Logging, request ids, alert policies, an uptime check |
| New code | – | `src/finetune-data`, `src/model-finetune`, `src/ml-workflow`, `src/deployment/cloudrun`, the scorer serving an exported model |

## Architecture

```
 browser / curl ──HTTPS──► Cloud Run "dishmatch" (public): web (nginx) + api (FastAPI, no weights)
                                         │ identity token + MODEL_API_KEY
                                         ├──► Cloud Run "dishmatch-scorer"  SigLIP 2 + LoRA (private)
                                         └──► Cloud Run "dishmatch-reader"  vLLM Qwen3.5-9B, 1× L4 (private)
                                                   both read their weights from gs://ac215-513523-dishmatch/models/ (mounted)
 Vertex AI pipeline: raw/ ──► finetune/ shards ──► baseline + LoRA rank sweep (1× L4, W&B) ──► select-best
                                                                                   export-scorer (merge) ──► models/scorer/<model_id>/ ──► the scorer
```

The bucket is the contract between training and serving: [STORAGE.md](STORAGE.md).

## Repository

```
src/api-service/      backend API (FastAPI)              src/model-server/   the two model containers (scorer, vLLM)
src/frontend-app/     React frontend, nginx image        src/deployment/     Cloud Run deploy scripts, monitoring, smoke test
src/finetune-data/    dataset build (dedupe, splits)     src/model-finetune/ LoRA trainer, Vertex job scripts
src/dishmatch-core/   shared schemas, prompts, logging   src/ml-workflow/    Vertex AI pipeline (KFP)
docs/ms3/             MS3 evidence (screenshots)         reports/ms3/        work log, results
STORAGE.md            bucket layout and JSON formats     API.md              API specification (v0.3.0)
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

Three Cloud Run services and nothing else: the app in us-central1 next to the bucket, the two
GPU model services in us-east4, where the project holds Cloud Run L4 quota.

```bash
make cloudrun-setup          # once, project owner: APIs, service accounts, secret, Docker Hub mirror
make cloudrun-stage-reader   # once: Cloud Build copies the Qwen weights into the bucket
make cloudrun-scorer         # build + deploy the SigLIP scorer with the model in models/scorer/latest.json
make cloudrun-reader         # deploy vLLM on an L4 (needs the Cloud Run GPU quota, see below)
make cloudrun-app            # build + deploy the public app (web + api); prints the URL
make cloudrun-smoke          # end-to-end match against the public URL
```

| Service | What | Access |
|---|---|---|
| `dishmatch` | nginx with the frontend + the FastAPI api in one instance, 0–3 instances | public |
| `dishmatch-scorer` | SigLIP 2 + LoRA, the exported model folder read from the bucket, 0–1 instances | the api's service account only |
| `dishmatch-reader` | vLLM serving Qwen3.5-9B FP8 on one L4, weights read from the bucket, 0–1 instances | the api's service account only |

**Redeploy:** rerun the `make` target; every run builds an image tagged with the git commit and
rolls out a new revision (`SKIP_BUILD=1` for a configuration-only change). A newly promoted model
is served with `SKIP_BUILD=1 make cloudrun-scorer`. **Roll back:**
`gcloud run services update-traffic <service> --region us-central1 --to-revisions <revision>=100`.

**GPU quota:** Cloud Run GPUs need the *NVIDIA L4 without zonal redundancy* quota per region. The
project was refused in us-central1 and granted 2 GPUs in us-east4 (and europe-west1), so the
model services live there. Without the quota the scorer can run on CPU (`SCORER_ACCEL=cpu`) and
the reader stays undeployed: `/api/match` answers 503 while `/api/match/text`, `/health` and
`/api/version` keep working.

Configuration, costs, cold starts and the monitoring setup: [src/deployment/README.md](src/deployment/README.md).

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
| GET | `/api/version` | – | api version, model ids (including the fine-tuned model actually loaded), thresholds |
| GET | `/health` | – | `ok` / `starting` / `degraded`, per stage and per model |

```bash
curl -s $URL/health
curl -s -F dish_image=@reports/ms2/sample/dish_photo.jpg -F menu_images=@reports/ms2/sample/menu_photo.png $URL/api/match
curl -s -F dish_image=@reports/ms2/sample/dish_photo.jpg -F "dish_names=kung pao chicken, mapo tofu" $URL/api/match/text
```

Every response carries `X-Request-Id` (and `request_id` in the body), which is also in the log
lines for that request. Errors are returned as `{"error", "detail", "request_id"}` with one of:
- **400:** bad input (missing field, unreadable image).
- **422:** an image failed the input check, or no menu items were found.
- **503:** a model is unavailable.
- **504:** a model timed out.

Specification with every JSON format: [API.md](API.md). Module guide: [src/api-service/README.md](src/api-service/README.md).

**Tests:** 58 unit tests with fake models (no network, no weights), plus the smoke test against a deployment.

```bash
make test             # api-service + dishmatch-core (39)
make finetune-test    # finetune-data + model-finetune (19)
make cloudrun-smoke   # integration: health, version, one full match on the public URL
```

## Monitoring

The API writes one JSON line per request (`event=request`: path, status, latency_ms, request_id)
and one per match (`event=match`: stage timings, confidence); Cloud Logging stores them as
`jsonPayload` fields. Three alert policies (server errors, slow matches, app unreachable) and an
uptime check on `/api/version` are created with `ALERT_EMAIL=... make cloudrun-alerts`.

```bash
make cloudrun-logs                                     # latest request / match lines in a table
gcloud logging read 'resource.type="cloud_run_revision" AND jsonPayload.status>=500' --project ac215-513523
```

Cloud Run's metrics page shows the request count, latency percentiles, error rate, instance
count and GPU use per service. Vertex training logs are under Vertex AI → Training → Custom jobs
→ Logs. What is monitored and where to look, in full: [src/deployment/README.md](src/deployment/README.md#monitoring).

## Evidence

- **Training runs and rank sweep tracked in W&B:** [docs/ms3/wandb_experiment_tracking.md](docs/ms3/wandb_experiment_tracking.md),
  with screenshots in `docs/ms3/img/`.
- **Pipeline run:** `gs://ac215-513523-dishmatch/finetune-runs/full-20261111-023432/sweep_summary.json`,
  and the Vertex AI → Pipelines console.
- **Work log, Vertex timeline and results:** [reports/ms3/finetune_worklog_2026-11-07.md](reports/ms3/finetune_worklog_2026-11-07.md).
- **Deployed app:** https://dishmatch-155769169649.us-central1.run.app (interactive API docs at
  `/docs`); the verification transcript is in [docs/ms3/cloudrun_deployment.md](docs/ms3/cloudrun_deployment.md).

## Local development

```bash
make up                          # frontend :3000, backend :8000 (Docker Compose)
```

The backend needs the two model services. On a machine with an NVIDIA GPU, run them with
`src/model-server/docker-compose.yml` ([src/model-server/README.md](src/model-server/README.md));
otherwise point `VLLM_URL` and `SCORER_URL` in `.env` at reachable services.
