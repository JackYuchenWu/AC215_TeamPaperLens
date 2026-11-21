# Dish-to-Menu Matcher

[![CI](https://github.com/JackYuchenWu/AC215_TeamPaperLens/actions/workflows/ci.yml/badge.svg?branch=milestone4)](https://github.com/JackYuchenWu/AC215_TeamPaperLens/actions/workflows/ci.yml)

Upload a dish photo and one or more menu photos. The API returns which menu item the dish is, with a
ranked list and a confidence level. Qwen3.5-9B reads the menus, and SigLIP 2 So400m, fine-tuned with
LoRA, matches the photo against the items.

- **Live app:** https://dishmatch-155769169649.us-central1.run.app
- **Interactive API docs:** the same URL, at `/docs`

## Changes since MS2

| Area | MS2 | MS3 |
|---|---|---|
| Menu reading | PaddleOCR + rules | Qwen3.5-9B (vLLM) as a Cloud Run GPU service |
| Matching | zero-shot CLIP B/32 | SigLIP 2 So400m + LoRA, fine-tuned on Chinese and Bangladeshi dishes |
| Training | local CPU containers | serverless Vertex AI custom jobs (1× L4), tracked in W&B |
| ML workflow | – | Vertex AI pipeline: data → baseline → LoRA rank sweep → select → export |
| Deployment | local Docker Compose | Cloud Run: public app (web + api), two private model services, all scaling to zero |
| Monitoring | – | structured JSON logs in Cloud Logging, request ids, alert policies, uptime check, dashboard |
| New code | – | `src/finetune-data`, `src/model-finetune`, `src/ml-workflow`, `src/deployment/cloudrun` |

## Architecture

```
 browser / curl ──HTTPS──► Cloud Run "dishmatch" (public): web (nginx) + api (FastAPI, no weights)
                                         │ identity token + MODEL_API_KEY
                                         ├──► Cloud Run "dishmatch-scorer"  SigLIP 2 + LoRA (private)
                                         └──► Cloud Run "dishmatch-reader"  vLLM Qwen3.5-9B, 1× L4 (private)
                                                   both read their weights from gs://ac215-513523-dishmatch/models/
 Vertex AI pipeline: raw/ ──► finetune/ shards ──► baseline + LoRA rank sweep (1× L4, W&B) ──► select-best
                                                   ──► export-scorer (merge) ──► models/scorer/<model_id>/ ──► the scorer
```

The bucket is the contract between training and serving. Its layout is in [STORAGE.md](STORAGE.md).

## Repository

```
src/api-service/      backend API (FastAPI)              src/model-server/   the two model containers (scorer, vLLM)
src/frontend-app/     React frontend, nginx image        src/deployment/     Cloud Run deploy scripts, monitoring, smoke test
src/finetune-data/    dataset build (dedupe, splits)     src/model-finetune/ LoRA trainer, export, Vertex job scripts
src/dishmatch-core/   shared schemas, prompts, logging   src/ml-workflow/    Vertex AI pipeline (KFP)
docs/ms3/             MS3 evidence and screenshots       docs/samples/       sample dish and menu photos
STORAGE.md            bucket layout and JSON formats     API.md              API specification (v0.3.0)
```

## 1. Training on Vertex AI

**Data.**
- **Sources:** BD-Food33 (33 dishes) and CNFOOD-241 (241 dishes). The raw files are in
  `gs://ac215-513523-dishmatch/raw/v1`.
- **Splits:** 68,231 train, 3,753 validation and 9,408 test images, after deduplication.
- **Data fingerprint:** `431d037a2704`.

**Reproduce a training run:**

```bash
cp .env.example .env                                    # set GCP_PROJECT, WANDB_API_KEY
docker compose -f docker-compose.pipeline.yml --profile finetune run --rm finetune-data   # build the shards
gcloud storage rsync -r data/finetune/v1 gs://ac215-513523-dishmatch/finetune/v1
make vertex-image                                       # build and push the training image to Artifact Registry
VERTEX_SA=none bash src/model-finetune/vertex/submit.sh all   # baseline, LoRA, text-only LoRA in one job
make vertex-jobs                                        # status
```

**Job configuration.**
- **Machine:** `g2-standard-8` with 1× NVIDIA L4, in us-central1.
- **Image:** `us-central1-docker.pkg.dev/ac215-513523/dishmatch/model-finetune`.
- **Data in:** read from GCS.
- **Outputs:** `gs://ac215-513523-dishmatch/finetune-runs/<run>/model/<variant>/`, holding the adapter,
  metrics, model card and W&B log.
- **Job specs:** every submitted spec is kept in [src/model-finetune/vertex/jobs/](src/model-finetune/vertex/jobs/).
- **Multi-GPU training:** not used. The project's quota is one L4, and one GPU is enough for this
  model.

**Model.**
- **Adapter:** LoRA with rank 16 and alpha 32 on the q/k/v/out projections of both towers. It trains 7.96M of 1.14B
  parameters.
- **Training:** sigmoid loss with several positives per text, 2 epochs, bf16.
- **Batches:** 64 photos, 32 dishes × 2 photos each, all from one cuisine.

Details: [src/model-finetune/README.md](src/model-finetune/README.md).

**Experiment tracking (W&B).**
- **Project:** `wuzongmian-harvard-university/dishmatch-siglip`.
- **What is logged:** configuration, training curves, validation and test metrics, and the adapter
  as an artifact.
- **Upload:** Vertex jobs log offline, and you upload with
  `bash src/model-finetune/sync_wandb.sh <folder with the run outputs>`.
- **Docs and screenshots:** [docs/ms3/wandb_experiment_tracking.md](docs/ms3/wandb_experiment_tracking.md).

**Results** (test set, top-1 on a 10-item menu):

| | Zero-shot | LoRA, text tower | **LoRA, both towers (served)** |
|---|---|---|---|
| CNFOOD-241 (8,514 photos) | 0.891 | 0.977 | **0.981** |
| BD-Food33 (174 photos) | 0.937 | 1.000 | **1.000** |
| MS2 photos (720, never trained on) | 0.871 | 0.882 | 0.872 |

## 2. ML pipeline (Vertex AI Pipelines)

One KFP pipeline built from the project's own containers:

```
prepare-data ─► baseline-zeroshot ─► LoRA rank sweep r = 4, 8, 16, 32 (one L4 at a time) ─► select-best ─► export-scorer
```

- **`prepare-data`:** builds or reuses the dataset shards.
- **`baseline-zeroshot`:** evaluates SigLIP 2 without fine-tuning.
- **LoRA rank sweep:** trains and evaluates each rank on an L4. A step retries when no L4 is free.
- **`select-best`:** picks the best rank on the validation score and writes `sweep_summary.json`.
- **`export-scorer`:** merges the selected rank into a float16 model in `models/scorer/<model_id>/`. It updates
  `latest.json` only if the model beats zero-shot and the model already served.

```bash
make pipeline-smoke     # small subset, ranks 4 and 8, 60 steps each
make pipeline-full      # whole dataset, ranks 4, 8, 16, 32, 1 epoch each (about 8 h)
bash src/ml-workflow/run.sh --ranks 8,16 --epochs 2      # another sweep
```

**Last full run:** `dishmatch-siglip-finetune-20261111023433`, succeeded in 8 h 05 min.

| Rank (alpha = 2r) | Trainable params | Val score | CNFOOD menu top-1 | BD menu top-1 | MS2 photos | CNFOOD top-1 |
|---|---|---|---|---|---|---|
| zero-shot | 0 | 0.914 | 0.891 | 0.937 | 0.871 | 0.524 |
| 4 | 2.0M | 0.9815 | 0.971 | 1.000 | 0.871 | 0.743 |
| 8 | 4.0M | 0.9833 | 0.974 | 1.000 | 0.875 | 0.761 |
| 16 | 8.0M | 0.9848 | 0.977 | 1.000 | 0.864 | 0.780 |
| **32** (selected) | 15.9M | **0.9857** | **0.978** | 1.000 | 0.872 | **0.793** |

- **Effect of rank:** accuracy rises slowly with rank, and rank 4 already gets most of the gain.
- **Export:** the 1-epoch rank-32 model is below the served 2-epoch rank-16 model on CNFOOD (0.978
  against 0.981). So the export step kept `latest.json` on the served model.

Details: [src/ml-workflow/README.md](src/ml-workflow/README.md).

## 3. Deployment (Cloud Run)

```bash
make cloudrun-setup          # once, project owner: APIs, service accounts, secret, Docker Hub mirror
make cloudrun-stage-reader   # once: Cloud Build copies the Qwen weights into the bucket
make cloudrun-scorer         # build + deploy the scorer with the model named in models/scorer/latest.json
make cloudrun-reader         # deploy vLLM on an L4
make cloudrun-app            # build + deploy the public app (web + api); prints the URL
make cloudrun-smoke          # end-to-end check against the public URL
```

| Service | Region | What | Access |
|---|---|---|---|
| `dishmatch` | us-central1 | nginx + frontend and the FastAPI api in one instance, 0–3 instances | public |
| `dishmatch-scorer` | us-east4, 1× L4 | SigLIP 2 + LoRA, merged model read from the bucket, 0–1 instances | the api's service account only |
| `dishmatch-reader` | us-east4, 1× L4 | vLLM serving Qwen3.5-9B FP8, weights read from the bucket, 0–1 instances | the api's service account only |

**Redeploy and roll back.**
- **Redeploy:** rerun the `make` target. Each run builds an image tagged with the git commit and
  rolls out a new revision.
- **Configuration-only changes:** add `SKIP_BUILD=1`.
- **Serve a newly exported model:** `SKIP_BUILD=1 make cloudrun-scorer`.
- **Roll back:**
  `gcloud run services update-traffic <service> --region <region> --to-revisions <revision>=100`.
- **Stop and restart public access:** `make cloudrun-stop` and `make cloudrun-start`.

The GPU services run in us-east4 because Cloud Run L4 quota was refused in us-central1.
Configuration, costs and cold starts are in [src/deployment/README.md](src/deployment/README.md).

## 4. API

The base URL is the Cloud Run URL above, or `http://localhost:8000` locally.

| Method | Path | Input | Output |
|---|---|---|---|
| POST | `/api/match` | `dish_image`, `menu_images` (1–5), `top_k`, `explain` | menus, ranking, decision, timings |
| POST | `/api/menu/parse` | `menu_images` | parsed menu items |
| POST | `/api/match/text` | `dish_image`, `dish_names` (comma-separated) | ranking |
| GET | `/api/version` | – | api version, model ids (including the fine-tuned model loaded), thresholds |
| GET | `/health` | – | `ok` / `starting` / `degraded`, per stage and per model |

```bash
URL=https://dishmatch-155769169649.us-central1.run.app
curl -s $URL/health
curl -s -F dish_image=@docs/samples/dish_photo.jpg -F menu_images=@docs/samples/menu_photo.png $URL/api/match
curl -s -F dish_image=@docs/samples/dish_photo.jpg -F "dish_names=Ginger Chicken and Broccoli, Mapo Tofu" $URL/api/match/text
```

**Request ids:** every response carries `X-Request-Id`, and `request_id` in the body. The same id
appears in that request's log lines.

**Errors** come back as `{"error", "detail", "request_id"}`:
- **400:** bad input.
- **422:** an image failed the input check, or no menu items were found.
- **503:** a model is unavailable.
- **504:** a model timed out.

Every JSON format is in [API.md](API.md). The module guide is
[src/api-service/README.md](src/api-service/README.md).

**Tests:** 83 backend tests (56 unit, 20 integration, 7 system, all with fake models: no network,
no weights), 52 frontend tests, 19 fine-tuning tests, and a smoke test against a deployment. See
[TESTING.md](TESTING.md) for what each layer covers.

```bash
make test             # api-service + dishmatch-core (83) and the frontend (52)
make finetune-test    # finetune-data + model-finetune (19)
make cloudrun-smoke   # health, version, one full match on the public URL
```

## 5. Monitoring

**What is logged.** The api writes structured JSON lines, which Cloud Logging stores as
`jsonPayload` fields:
- **One per request (`event=request`):** path, status, latency_ms and request_id.
- **One per match (`event=match`):** stage timings and confidence.

**Alerts and dashboard.** `ALERT_EMAIL=... make cloudrun-alerts` creates:
- 3 alert policies: server errors, slow matches, app unreachable.
- An uptime check on `/api/version`.
- A dashboard.

**Where to look:**

```bash
make cloudrun-logs                                      # latest request / match lines as a table
gcloud logging read 'resource.type="cloud_run_revision" AND jsonPayload.status>=500' --project ac215-513523
```

- **Cloud Run metrics page:** request count, latency percentiles, error rate, instance count and GPU
  use for each service.
- **Training logs:** Vertex AI → Training → Custom jobs → Logs.
- **Pipeline runs:** Vertex AI → Pipelines.

The full description is in [src/deployment/README.md](src/deployment/README.md#monitoring).

## 6. Evidence

| MS3 item | Where |
|---|---|
| Training runs and rank sweep tracked in W&B | [docs/ms3/wandb_experiment_tracking.md](docs/ms3/wandb_experiment_tracking.md), screenshots in [docs/ms3/img/](docs/ms3/img/) |
| Serverless training on Vertex AI | job `all-vertex-v3` (id `4074732445486809088`); specs in [src/model-finetune/vertex/jobs/](src/model-finetune/vertex/jobs/) |
| Vertex AI pipeline run | `dishmatch-siglip-finetune-20261111023433`; `gs://ac215-513523-dishmatch/finetune-runs/full-20261111-023432/sweep_summary.json` |
| Deployed service answering requests | [docs/ms3/cloudrun_deployment.md](docs/ms3/cloudrun_deployment.md): `curl` calls and responses against the live URL |

## Continuous integration and testing

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs on every push and pull
request:

| Job | What it checks |
|---|---|
| `lint` | flake8 over `src/`; ESLint, Prettier and tsc over the frontend |
| `test-backend` | pytest by layer (unit, integration, system), with coverage; fails below 50% |
| `test-frontend` | Vitest component, API-client and user-journey tests, with coverage thresholds |
| `build` | `docker compose build`, then the stack boots and `/health` answers through the frontend proxy |

Each run's summary page shows the test counts per layer and the coverage tables. Current local
figures: backend 80%, frontend 96% of lines.

```bash
make lint             # the CI lint checks, locally
make test-unit        # or test-integration / test-system
make coverage         # backend (gate: 50%) + frontend coverage
make ci-local         # lint + coverage + image build
```

The testing strategy, the tools, and how to run every check by hand are in
[TESTING.md](TESTING.md).

## Local development

```bash
make up         # frontend :3000, backend :8000 (Docker Compose)
```

The backend needs the two model services:
- **On a machine with an NVIDIA GPU:** run them with `src/model-server/docker-compose.yml`. See
  [src/model-server/README.md](src/model-server/README.md).
- **Otherwise:** point `VLLM_URL` and `SCORER_URL` in `.env` at services you can reach.
