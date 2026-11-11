# Deployment: GPU VM and model server

The full runbook with costs is PLAN_V2.md section 7. This folder holds the scripts.

| Script | Runs where | Does |
|---|---|---|
| `create_vm.sh` | laptop | one-time: static IP, firewall rule for port 80, the L4 VM (tries us-east1 zones in order) |
| `startup.sh` | VM, every boot | installs Docker and the NVIDIA container toolkit if missing, creates the `dishmatch` Docker network |
| `tunnel.sh` | laptop | forwards the model server ports to `localhost:8001` (vLLM) and `localhost:8003` (scorer) |
| `demo_up.sh` | VM | starts the model server and the app on port 80 for grading |

## First deployment of the model server

```bash
# laptop: copy the model server to the VM (the repo is private, so no git clone on the VM); GCP_ZONE from .env
gcloud compute scp --recurse src/model-server dishmatch-gpu:~/ --zone "$GCP_ZONE"
gcloud compute ssh dishmatch-gpu --zone "$GCP_ZONE"
# on the VM
sudo mkdir -p /opt/dishmatch/src && sudo mv ~/model-server /opt/dishmatch/src/ && cd /opt/dishmatch
sudo cp src/model-server/.env.example src/model-server/.env     # then set MODEL_API_KEY
sudo docker network inspect dishmatch >/dev/null 2>&1 || sudo docker network create dishmatch
sudo docker compose -f src/model-server/docker-compose.yml up -d --build
# first start downloads about 12 GB of weights; watch with:
sudo docker compose -f src/model-server/docker-compose.yml logs -f
curl -s localhost:8001/health; curl -s localhost:8003/health
```

Later deployments: `make vm-start`, then the containers come back on their own.

## Daily

```bash
make vm-start
make tunnel        # separate terminal, keep open
make up
make vm-stop
```

## Cost guard

A nightly instance schedule stops the VM at 02:00 America/New_York (PLAN_V2.md 7.2 step 4).
Check `make vm-status` before leaving for the day.

## Serverless backend on Cloud Run (MS3)

```
 browser / curl ──HTTPS──► Cloud Run "dishmatch-api" (us-west1)      GPU VM "dishmatch-gpu" (us-west1-c)
                           FastAPI orchestrator, no weights, 0-3      vLLM  Qwen3.5-9B      :8001
                           instances, structured JSON logs  ──VPC──►  scorer SigLIP 2+LoRA  :8003
                           MODEL_API_KEY from Secret Manager           (internal IP only)
```

The API container (`src/api-service`) runs on Cloud Run; the two GPU models stay on the VM. Cloud Run
reaches the VM's **internal** IP through Direct VPC egress on the default network, so the model ports
are never exposed to the internet, and each call still carries the shared `MODEL_API_KEY`.

**One-time access (project owner).** The Cloud Run API must be enabled, and the deploying account
needs these roles on `ac215-513523`:
- Cloud Run Admin
- Service Account User (to act as the runtime service account, the default compute service account)
- Compute Network User (for the VPC subnet)
- Compute Viewer (to look up the VM's internal IP)
- Secret Manager Admin

Run this in Cloud Shell:

```bash
P=ac215-513523; U=user:<account>
gcloud services enable run.googleapis.com --project $P
for r in run.admin iam.serviceAccountUser compute.networkUser compute.viewer secretmanager.admin; do
  gcloud projects add-iam-policy-binding $P --member $U --role roles/$r --condition None >/dev/null; done
```

**First deployment.**

```bash
bash src/deployment/vm_bind_internal.sh     # once: model server also listens on the VM's internal IP
bash src/deployment/deploy_cloudrun.sh      # build + push the API image, deploy, curl /health and /api/version
```

The first deploy creates the secret `model-api-key` from `MODEL_API_KEY` in `.env`. Ask the team
for the value; it is never committed.

**Redeploy.** Rerun `deploy_cloudrun.sh`. Each run builds an image tagged with the git commit and
rolls out a new revision; `SKIP_BUILD=1` redeploys the last image after a configuration change.
Roll back with `gcloud run services update-traffic dishmatch-api --region us-west1 --to-revisions <rev>=100`.

**Configuration.** Set in the script, not in the console, so the service is reproducible:
- **Runtime:** `MODEL_BACKEND=remote`, `DECISION_MODEL=siglip`, `VLLM_URL` and `SCORER_URL` pointing at the VM's internal IP.
- **Logging and CORS:** `LOG_FORMAT=json`, `ALLOWED_ORIGINS`.
- **Resources:** 1 vCPU, 1 GiB memory, 300 s timeout, concurrency 8, 0 to 3 instances.
- **Access:** public (`--allow-unauthenticated`), so teaching staff can call it.

**Monitoring.** The API writes one JSON line per request and one per match, which Cloud Logging
stores as structured `jsonPayload` fields:
- **Per request:** method, path, status, latency.
- **Per match:** the timing of each stage (gate, read, match), menu size, decision and confidence.

To view them:
- **Logs Explorer:** filter on `resource.type="cloud_run_revision" AND jsonPayload.event="request" AND jsonPayload.status>=500`.
- **Command line:** `make cloudrun-logs`.
- **Metrics:** Cloud Run's built-in graphs show request count, latency percentiles, instance count and errors.

**Availability.** The GPU VM is stopped between work sessions and at night to save cost. While it is
off, `/health` answers `{"status": "degraded"}` and `/api/match` returns 503. Start the models with
`make vm-start` for demos and grading.
