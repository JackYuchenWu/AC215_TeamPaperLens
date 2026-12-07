# Deployment: serverless on Cloud Run

> **MS5:** the public app (web + api) now runs on **Kubernetes (GKE Autopilot)**, deployed by CD on every
> merge to `main`. See [`k8s/README.md`](k8s/README.md). The GPU model services (scorer and reader) stay
> on Cloud Run as described below, and the `dishmatch` Cloud Run service from MS4 remains a fallback.

Everything runs as Cloud Run services. The app runs in `us-central1`, next to the bucket, Cloud
Build and Artifact Registry; the two GPU model services run in `us-east4`, the nearest region
where the project was granted Cloud Run L4 quota (`us-central1` refused it). There is no VM.
The scripts live in `cloudrun/`; the Makefile wraps them (`make help`).

```
 browser / curl ──HTTPS──► Cloud Run service "dishmatch" (public, scales 0-3)
                            ├── web  nginx: the built frontend; /api/*, /health, /docs -> api
                            └── api  FastAPI backend, no weights
                                  │ identity token + MODEL_API_KEY
                                  ├──► "dishmatch-scorer"  SigLIP 2 + fine-tuned LoRA   (private, 0-1 instances)
                                  └──► "dishmatch-reader"  vLLM, Qwen3.5-9B FP8, 1x L4  (private, 0-1 instances)
                                            both read their weights from the bucket, mounted at /gcs
 gs://ac215-513523-dishmatch/models/      Secret Manager: model-api-key      Cloud Logging + Monitoring
```

Public URL: **https://dishmatch-155769169649.us-central1.run.app** (`/`, `/api/...`, `/health`, `/docs`).
The model services have URLs of the same form but refuse anonymous calls.

| Service | Image | Resources | Who can call it | Model |
|---|---|---|---|---|
| `dishmatch` | `dishmatch/web`, `dishmatch/api` (Artifact Registry, built by Cloud Build) | web 1 vCPU / 256 MiB, api 1 vCPU / 1 GiB; 0–3 instances; 600 s timeout | everyone (`--allow-unauthenticated`) | none |
| `dishmatch-scorer` | `dishmatch/scorer` | 1 L4 + 4 vCPU / 16 GiB (`SCORER_ACCEL=cpu`: 8 vCPU / 16 GiB, no GPU); 0–1 instances | the `dishmatch-api` service account | `/gcs/models/scorer/<model_id>/`, the model named in `models/scorer/latest.json` |
| `dishmatch-reader` | `vllm/vllm-openai:v0.33.0` through the Docker Hub mirror | 1 L4 + 8 vCPU / 32 GiB; 0–1 instances; startup probe up to 25 min | the `dishmatch-api` service account | `/gcs/models/reader/qwen3.5-9b/<revision>/` |

Both model services scale to zero. The first request after a quiet period waits for a cold start,
measured on 2026-11-11: the scorer about a minute (38 s to copy the 2.3 GB folder from the bucket
in the other region, 5 s to load it on the GPU); the reader about 10 minutes (5 min 42 s for
vLLM to stream the 19 GB of weights from the bucket, then CUDA graph capture and compilation).
The app's `/health` reports `"status": "starting"` meanwhile and the frontend badge shows
*warming*; the api retries a scorer that answers 429 or 503 while its instance starts. Warm, a
match takes about 16 s for a menu the api has not read before (the reader), 0.3 s for the scorer
stages, 1.6 s for the optional explanation.

The reader's cold start is bounded by vLLM's streamer, not by the network: streaming from a copy
of the weights in a `us-east4` bucket (`make cloudrun-mirror-reader`) took 5 min 39 s against
5 min 42 s cross-region, and the progress log shows the shard with hundreds of small
vision-tower tensors taking five minutes and the three others 35 s. Reading through the bucket
mount with Cloud Run's in-memory file cache (`READER_LOAD=mount`) does not start: with the
`cache-dir=cr-volume:...` mount option the volume fails to mount and the container never execs.
(A later deploy inherits a revision's volumes unless they are cleared, which is why the streamer
deploy passes `--clear-volumes`.) What works today is `MIN_INSTANCES=1 make cloudrun-reader`
before a demo or grading window; candidates not tried: a higher streamer concurrency
(`--model-loader-extra-config`), and a pre-quantized FP8 checkpoint (half the bytes).
Polling `/health` is what wakes them, so the models start loading as soon as someone opens the page.
For a demo or grading window, `MIN_INSTANCES=1 make cloudrun-scorer` (and `cloudrun-reader`) keeps
one instance warm; that bills like a running machine (an L4 instance is about $0.70 per hour).

## One-time setup (project owner)

```bash
make cloudrun-setup            # APIs, the two service accounts, bucket read access, the secret, the Docker Hub mirror
make cloudrun-stage-reader     # Cloud Build copies Qwen3.5-9B (19 GB) from Hugging Face into models/reader/ (about 5 min)
```

Deployers need `roles/run.admin`, `roles/iam.serviceAccountUser` on the two service accounts
(`dishmatch-models`, `dishmatch-api`), `roles/cloudbuild.builds.editor` and Artifact Registry push.
Team members already have these.

**GPU quota.** Cloud Run GPUs need the quota *NVIDIA L4 GPU allocation, without zonal redundancy,
per project per region* (`NvidiaL4GpuAllocNoZonalRedundancyPerProjectRegion`, service *Cloud Run
Admin API*). Requests for `us-central1` were refused automatically; `us-east4` and `europe-west1`
were granted 2 GPUs each within seconds (the Cloud Quotas API, `gcloud beta quotas preferences
create ... --billing-project ac215-513523`, or the console under IAM & Admin → Quotas and system
limits). The two model services therefore run in `us-east4` (`CLOUDRUN_GPU_REGION`). Without GPU
quota the scorer can still run on CPU (`SCORER_ACCEL=cpu`, about 5 s per match) and the reader
cannot be deployed: `/api/match` then answers 503 while `/api/match/text`, `/health` and
`/api/version` keep working.

## Deploy and redeploy

```bash
make cloudrun-scorer           # build scorer image (Cloud Build, ~10 min first time) + deploy; model from latest.json
make cloudrun-reader           # deploy vLLM with the staged weights (no build)
make cloudrun-app              # build api + web images (~1 min) + deploy the public service, then curl /health
make cloudrun-status           # URLs and ready revisions
make cloudrun-smoke            # end-to-end match against the public URL (src/deployment/smoke.sh)
```

Every run of a deploy script builds an image tagged with the git commit (`-dirty` when the
relevant folders have uncommitted changes), pushes it as that tag and `latest`, and rolls out a
new revision. Options, as environment variables:

| Variable | Scripts | Meaning |
|---|---|---|
| `SKIP_BUILD=1` | scorer, app | redeploy the `latest` image (configuration change only) |
| `MODEL_ID=<id>` | scorer | serve `models/scorer/<id>/` instead of the one in `latest.json` |
| `SCORER_ACCEL=cpu` | scorer | no GPU (while the project has no Cloud Run L4 quota) |
| `MIN_INSTANCES=1` | scorer, reader, app | keep one instance warm (demo, grading) |
| `GPU_ZONAL_REDUNDANCY=on` | scorer, reader | use the zonal-redundant GPU quota instead |
| `CLOUDRUN_GPU_REGION=<region>` | scorer, reader, app | another region with L4 quota (`europe-west1` was granted too) |
| `READER_LOAD=mount` | reader | read the weights through the bucket mount with an in-memory file cache instead of streaming them from `gs://` with vLLM's Run:ai loader (the default) |
| `READER_NAME`, `READER_REV` | reader | another staged reader folder |

**New fine-tuned model.** When the pipeline's export writes `models/scorer/<new id>/` and updates
`latest.json` (STORAGE.md), `SKIP_BUILD=1 make cloudrun-scorer` switches the scorer to it: no
image build, the folder is read from the bucket mount. `/health` and `/api/version` then name it.

**Roll back.** Cloud Run keeps every revision:

```bash
gcloud run revisions list --service dishmatch --region us-central1 --project ac215-513523
gcloud run services update-traffic dishmatch --region us-central1 --project ac215-513523 --to-revisions <revision>=100
```

The same works for `dishmatch-scorer` and `dishmatch-reader`.

## Configuration

Set by the deploy scripts, never in the console, so a deployment is reproducible from the repo.

| Service | Setting | Value |
|---|---|---|
| api | `MODEL_BACKEND`, `DECISION_MODEL`, `SCORER_TEXT` | `remote`, `siglip`, `name+desc` |
| api | `SCORER_URL`, `VLLM_URL`, `VLLM_MODEL` | the two private service URLs (looked up at deploy time), `qwen3.5-9b` |
| api | `MODEL_AUTH=id-token` | send a Google identity token for the `dishmatch-api` account in `X-Serverless-Authorization` (api/clients/auth.py) |
| api | `MODEL_API_KEY` | from Secret Manager `model-api-key`; the model services check it in `Authorization` |
| api | `READ_TIMEOUT_S=600`, `DECIDE_TIMEOUT_S=300` | long enough to survive a model's cold start |
| api | `LOG_FORMAT=json`, `ALLOWED_ORIGINS=*` | structured logs; the web container is same-origin anyway |
| web | `API_UPSTREAM=http://127.0.0.1:8000` | the api container in the same instance (`nginx.conf.template`) |
| scorer | `SCORER_MODEL_DIR=/gcs/models/scorer/<model_id>` | the bucket volume |
| reader | vLLM args | `--model /gcs/models/reader/...`, FP8, 16k context, xgrammar structured output, n-gram speculative decoding (`deploy_reader.sh`) |
| scorer, reader | `MODEL_API_KEY` / `VLLM_API_KEY` | the same secret |

## Monitoring

What is monitored and where to look.

| What | Where |
|---|---|
| **Every request** of the api: method, path, status, latency, `request_id` | Cloud Logging, one JSON line per request (`jsonPayload.event="request"`) |
| **Every match**: stage timings (`gate`, `read`, `decide`, `explain`), menu count, candidates, confidence | Cloud Logging (`jsonPayload.event="match"`) |
| **Errors**: any 5xx and the exception behind it | Cloud Logging, severity `WARNING`/`ERROR`, same `request_id` as the failed response's `X-Request-Id` |
| **Model services**: startup, load time, model id, each `/v1/score` call | Cloud Logging, `resource.labels.service_name="dishmatch-scorer"` / `"dishmatch-reader"` |
| **Traffic, latency percentiles, instance count, CPU/memory/GPU** | Cloud Run console → service → Metrics (built in) |
| **Alerts** (e-mail): more than 5 server errors in 5 min; p95 latency over 60 s for 10 min; the public app unreachable for 10 min | Cloud Monitoring → Alerting (`make cloudrun-alerts`, policies in `cloudrun/monitoring/`) |
| **Uptime**: `GET /api/version` every 5 min from several regions | Cloud Monitoring → Uptime checks |
| **Dashboard** "dishmatch (Cloud Run)": requests and 5xx per minute, p95 latency and running instances per service, the uptime check | Cloud Monitoring → Dashboards (created by `make cloudrun-alerts` from `cloudrun/monitoring/dashboard.json`) |

Reading the logs:

```bash
make cloudrun-logs                                        # last 30 request / match lines of the app
make cloudrun-logs CLOUDRUN_SERVICE=dishmatch-scorer      # the scorer
```

Logs Explorer queries (console → Logging → Logs Explorer):

```
resource.type="cloud_run_revision" AND jsonPayload.event="request" AND jsonPayload.status>=500
resource.type="cloud_run_revision" AND jsonPayload.event="match"
resource.type="cloud_run_revision" AND jsonPayload.request_id="r_8f3a2c"
```

The alerts go to the address given to `ALERT_EMAIL=... make cloudrun-alerts`. The uptime check
calls `/api/version`, not `/health`, so it does not wake the model services from zero every five
minutes.

## Costs, stopping and starting

Idle: nothing runs, so only storage (37.5 GB in the bucket, about 29 GB of images in Artifact
Registry: about $3.70 a month in all). Serving: the app instance while requests arrive; the
scorer and reader instances from their first request until about 15 minutes after the last one
(an L4 instance is about $0.70 per hour). Opening the web page wakes both models, because the page
polls `/health`.

```bash
make cloudrun-stop     # close public access: every request gets 403 before an instance starts; pauses the "unreachable" alert
make cloudrun-start    # reopen it (the first visit then cold-starts the models: scorer ~1 min, reader ~11 min)
```

Nothing is deleted or redeployed by these; they only toggle the app's `allUsers` invoker binding
(`cloudrun/public_access.sh`). For a demo, `make cloudrun-start` well ahead of time, or pin one
instance with `MIN_INSTANCES=1 make cloudrun-reader` and set it back to 0 afterwards: two pinned
L4 instances cost about $1,000 a month.

## Files

| Path | Purpose |
|---|---|
| `cloudrun/env.sh` | shared names, flags and helpers (`build_image`, `service_url`, `allow_invoker`) |
| `cloudrun/setup.sh` | one-time project setup |
| `cloudrun/cloudbuild-image.yaml` | Cloud Build config used for every image (amd64, BuildKit) |
| `cloudrun/cloudbuild-stage-reader.yaml` | copies the reader's weights from Hugging Face into the bucket |
| `cloudrun/deploy_scorer.sh`, `deploy_reader.sh`, `deploy_app.sh` | one script per service |
| `cloudrun/mirror_reader.sh` | copies `models/reader/` into a bucket in the GPU region; the reader streams from it when present |
| `cloudrun/monitoring/` | alert policies, the dashboard, and the script that creates them with the uptime check |
| `smoke.sh <url>` | end-to-end check: health, version, one full match with the sample photos |
| `walkthrough.py` | runs the pipeline stage by stage against reachable model services and prints every prompt and raw output |
