#!/usr/bin/env bash
# Fallback when Vertex AI has no L4 quota yet: run the SAME training image on the project's GPU VM.
# This is not serverless (say so in the report); results, W&B logging and outputs are identical.
#
#   bash src/model-finetune/vertex/run_on_vm.sh lora [train args...]      (presets as in submit.sh)
#
# What it does on the VM: stops the model server (frees the L4; the demo is down meanwhile), pulls
# the image, copies the shards from GCS to local disk, trains, uploads the outputs to
# gs://<bucket>/finetune-runs/<run>/model/, then restarts the model server.
#
# One-time: the VM's service account needs read/write on the bucket and access to the W&B secret,
# and the VM needs the cloud-platform scope (stop the VM, then):
#   gcloud compute instances set-service-account $VM_NAME --zone $GCP_ZONE --scopes cloud-platform
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../../.."
[ -f .env ] && set -a && . ./.env && set +a

PRESET="${1:?usage: run_on_vm.sh baseline|lora|lora-text|custom [train args...]}"
shift || true
PROJECT="${GCP_PROJECT:-ac215-513523}"
ZONE="${GCP_ZONE:-us-west1-c}"
VM="${VM_NAME:-dishmatch-gpu}"
REGION="${VERTEX_REGION:-us-central1}"
BUCKET="${GCS_BUCKET:-${PROJECT}-dishmatch}"
DATA_VERSION="${FT_DATA_VERSION:-v1}"
IMAGE="${IMAGE:-$(cat "$HERE/.last_image" 2>/dev/null || echo "${REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO:-dishmatch}/model-finetune:latest")}"
SECRET="projects/${PROJECT}/secrets/${WANDB_SECRET_NAME:-wandb-api-key}/versions/latest"
case "$PRESET" in
  baseline)  ARGS="--lora-target none" ;;
  lora)      ARGS="--lora-target both --lora-r 16 --lora-alpha 32" ;;
  lora-text) ARGS="--lora-target text --lora-r 16 --lora-alpha 32" ;;
  custom)    ARGS="" ;;
  *) echo "unknown preset $PRESET" >&2; exit 2 ;;
esac
RUN="${RUN_NAME:-${PRESET}-vm-$(date -u +%Y%m%d-%H%M%S)}"
ARGS="$ARGS --run-name $RUN --data-dir /work/data --output-dir /work/out --wandb-mode online --tags vm,data-${DATA_VERSION},${PRESET} $*"

REMOTE=$(cat <<EOF
set -euo pipefail
sudo docker compose -f /opt/dishmatch/src/model-server/docker-compose.yml stop vllm scorer || true
trap 'sudo docker compose -f /opt/dishmatch/src/model-server/docker-compose.yml start vllm scorer || true' EXIT
gcloud auth configure-docker ${REGION}-docker.pkg.dev --quiet
sudo gcloud auth configure-docker ${REGION}-docker.pkg.dev --quiet
sudo docker pull ${IMAGE}
mkdir -p /tmp/ft/data /tmp/ft/out
gcloud storage rsync -r gs://${BUCKET}/finetune/${DATA_VERSION} /tmp/ft/data
sudo docker run --rm --gpus all --shm-size 8g -v /tmp/ft:/work -v hf_cache:/cache/huggingface \
  -e WANDB_API_KEY_SECRET=${SECRET} -e WANDB_PROJECT=${WANDB_PROJECT:-dishmatch-siglip} -e WANDB_ENTITY=${WANDB_ENTITY:-} \
  ${IMAGE} ${ARGS}
gcloud storage rsync -r /tmp/ft/out gs://${BUCKET}/finetune-runs/${RUN}/model
sudo rm -rf /tmp/ft/out
EOF
)
echo "running ${RUN} on ${VM} (${ZONE}) with ${IMAGE}"
gcloud compute ssh "$VM" --project "$PROJECT" --zone "$ZONE" --command "$REMOTE"
echo "outputs: gs://${BUCKET}/finetune-runs/${RUN}/model/"
