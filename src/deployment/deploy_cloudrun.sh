#!/usr/bin/env bash
# Deploy the backend API (src/api-service) to Cloud Run. Run from the laptop; safe to re-run
# (every run builds a new image tagged with the git commit and rolls out a new revision).
#
#   bash src/deployment/deploy_cloudrun.sh              # build, push, deploy, smoke test
#   SKIP_BUILD=1 bash src/deployment/deploy_cloudrun.sh # redeploy the last image (config change only)
#
# Architecture
#   Cloud Run (us-west1) "dishmatch-api": the FastAPI orchestrator, no model weights, scales to zero.
#   GPU VM "dishmatch-gpu" (same region): vLLM (Qwen3.5-9B) :8001 and the SigLIP 2 scorer :8003.
#   Cloud Run reaches the VM's INTERNAL IP through Direct VPC egress (default network); the model
#   server must listen there (MODEL_BIND_ADDR=0.0.0.0 in the VM's src/model-server/.env). The ports
#   are never opened to the internet. MODEL_API_KEY comes from Secret Manager (secret
#   "model-api-key"), not from an environment variable in the service definition.
#
# Needs (one-time, project owner): Cloud Run API enabled; on the deploying account roles/run.admin,
# roles/iam.serviceAccountUser on the runtime service account, compute.instances.get (to look up the
# VM's internal IP) and compute.subnetworks.use; Artifact Registry push (already granted).
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a

PROJECT="${GCP_PROJECT:-ac215-513523}"
VM="${VM_NAME:-dishmatch-gpu}"; ZONE="${GCP_ZONE:-us-west1-c}"
REGION="${CLOUDRUN_REGION:-${ZONE%-*}}"               # same region as the VM: private, no egress fees
SERVICE="${CLOUDRUN_SERVICE:-dishmatch-api}"
AR_REGION="${VERTEX_REGION:-us-central1}"; REPO="${AR_REPO:-dishmatch}"
IMAGE="${AR_REGION}-docker.pkg.dev/${PROJECT}/${REPO}/api-service"
SECRET="${MODEL_KEY_SECRET:-model-api-key}"
NETWORK="${CLOUDRUN_NETWORK:-default}"; SUBNET="${CLOUDRUN_SUBNET:-default}"
SHA="$(git rev-parse --short=12 HEAD)"
[ -n "$(git status --porcelain -- src/api-service src/dishmatch-core)" ] && SHA="${SHA}-dirty"

# 1) image
if [ -z "${SKIP_BUILD:-}" ]; then
  echo "== building ${IMAGE}:${SHA}"
  gcloud auth configure-docker "${AR_REGION}-docker.pkg.dev" --quiet >/dev/null
  docker build -q --build-arg "GIT_SHA=${SHA}" -f src/api-service/Dockerfile -t "${IMAGE}:${SHA}" -t "${IMAGE}:latest" src
  docker push -q "${IMAGE}:${SHA}" >/dev/null && docker push -q "${IMAGE}:latest" >/dev/null
  TAG="$SHA"
else
  TAG="latest"
fi

# 2) model server address: the VM's internal IP (stable while the VM exists)
VM_IP="${MODEL_SERVER_IP:-$(gcloud compute instances describe "$VM" --project "$PROJECT" --zone "$ZONE" \
          --format='value(networkInterfaces[0].networkIP)')}"
[ -n "$VM_IP" ] || { echo "could not find the internal IP of $VM (set MODEL_SERVER_IP)" >&2; exit 1; }
echo "== model server at ${VM_IP} (internal)"

# 3) MODEL_API_KEY in Secret Manager (created from .env the first time)
if ! gcloud secrets describe "$SECRET" --project "$PROJECT" >/dev/null 2>&1; then
  [ -n "${MODEL_API_KEY:-}" ] && [ "${MODEL_API_KEY}" != "change-me" ] \
    || { echo "secret $SECRET does not exist and MODEL_API_KEY is not set in .env" >&2; exit 1; }
  gcloud secrets create "$SECRET" --project "$PROJECT" --replication-policy automatic >/dev/null
  printf '%s' "$MODEL_API_KEY" | gcloud secrets versions add "$SECRET" --project "$PROJECT" --data-file=- >/dev/null
  echo "== created secret $SECRET"
fi
RUNTIME_SA="${CLOUDRUN_SA:-$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')-compute@developer.gserviceaccount.com}"
gcloud secrets add-iam-policy-binding "$SECRET" --project "$PROJECT" --member "serviceAccount:${RUNTIME_SA}" \
  --role roles/secretmanager.secretAccessor >/dev/null

# 4) deploy
gcloud run deploy "$SERVICE" --project "$PROJECT" --region "$REGION" --image "${IMAGE}:${TAG}" \
  --service-account "$RUNTIME_SA" --port 8000 --cpu 1 --memory 1Gi --timeout 300 --concurrency 8 \
  --min-instances 0 --max-instances 3 \
  --network "$NETWORK" --subnet "$SUBNET" --vpc-egress private-ranges-only \
  --set-secrets "MODEL_API_KEY=${SECRET}:latest" \
  --set-env-vars "^@^MODEL_BACKEND=remote@DECISION_MODEL=siglip@SCORER_TEXT=name+desc@VLLM_URL=http://${VM_IP}:8001/v1@VLLM_MODEL=${VLLM_MODEL:-qwen3.5-9b}@SCORER_URL=http://${VM_IP}:8003@ALLOWED_ORIGINS=${CLOUDRUN_ALLOWED_ORIGINS:-*}@LOG_FORMAT=json" \
  --labels "app=dishmatch,component=api" --allow-unauthenticated --quiet

# 5) smoke test
URL="$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format='value(status.url)')"
echo "== ${URL}"
curl -s -m 30 "${URL}/health"; echo
curl -s -m 30 "${URL}/api/version" | head -c 600; echo
echo "Models are only reachable while the VM runs (make vm-start); /health reports \"degraded\" otherwise."
