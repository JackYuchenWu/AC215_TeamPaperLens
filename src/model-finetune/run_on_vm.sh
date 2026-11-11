#!/usr/bin/env bash
# Train on the project's GPU VM (one NVIDIA L4) without Vertex AI, Artifact Registry or a bucket:
# only `gcloud compute ssh/scp`. The training container is built on the VM from this repo.
#
#   bash src/model-finetune/run_on_vm.sh push                 # copy code + data/finetune/<v> to the VM (once per change)
#   bash src/model-finetune/run_on_vm.sh start lora [flags]   # stop the model server, train detached (baseline|lora|lora-text|custom)
#   bash src/model-finetune/run_on_vm.sh logs [run]           # follow the training log (Ctrl-C leaves it running)
#   bash src/model-finetune/run_on_vm.sh fetch <run>          # copy the outputs to data/finetune-runs/<run>
#   bash src/model-finetune/run_on_vm.sh models-up            # restart vLLM + scorer when training is over
#
# The model server shares the L4, so `start` stops it (the demo is down while training) and
# `models-up` brings it back. W&B: WANDB_API_KEY from the laptop .env is copied to a 0600 file on
# the VM for the run (online logging); without it W&B logs offline into the run folder.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a
PROJECT="${GCP_PROJECT:-ac215-513523}"; ZONE="${GCP_ZONE:-us-west1-c}"; VM="${VM_NAME:-dishmatch-gpu}"
REMOTE_USER="${VM_SSH_USER:-$(whoami | sed 's/.*\\\\//')}"
DATA_VERSION="${FT_DATA_VERSION:-v1}"
BASE=/opt/dishmatch/finetune
CMD="${1:?usage: run_on_vm.sh push|start|logs|fetch|models-up ...}"
shift || true

ssh_vm() { gcloud compute ssh "$VM" --project "$PROJECT" --zone "$ZONE" --quiet --command "$1" 2>&1 \
             | grep -viE 'plink|Store key|trust this host|carry on|press Return' || true; }
scp_to() { gcloud compute scp --recurse --quiet --project "$PROJECT" --zone "$ZONE" "$@" >/dev/null; }

case "$CMD" in
push)
  echo "== copying code (src/model-finetune, src/dishmatch-core) and data/finetune/$DATA_VERSION to $VM"
  ssh_vm "rm -rf /home/$REMOTE_USER/ftpush && mkdir -p /home/$REMOTE_USER/ftpush/src /home/$REMOTE_USER/ftpush/data"
  scp_to src/model-finetune src/dishmatch-core "$VM:/home/$REMOTE_USER/ftpush/src/"
  scp_to "data/finetune/$DATA_VERSION" "$VM:/home/$REMOTE_USER/ftpush/data/"
  ssh_vm "set -e
sudo mkdir -p $BASE/runs
sudo rm -rf $BASE/src $BASE/data/$DATA_VERSION
sudo mkdir -p $BASE/data
sudo mv /home/$REMOTE_USER/ftpush/src $BASE/src
sudo mv /home/$REMOTE_USER/ftpush/data/$DATA_VERSION $BASE/data/$DATA_VERSION
rm -rf /home/$REMOTE_USER/ftpush
find $BASE/src -name __pycache__ -prune -exec sudo rm -rf {} +
cd $BASE/src && sudo docker build -q --build-arg GIT_SHA=$(git rev-parse --short=12 HEAD) -f model-finetune/Dockerfile -t dishmatch-model-finetune . | tail -1
du -sh $BASE/data/$DATA_VERSION"
  ;;
start)
  PRESET="${1:?usage: run_on_vm.sh start baseline|lora|lora-text|custom [flags]}"; shift || true
  case "$PRESET" in
    baseline)  ARGS="--lora-target none" ;;
    lora)      ARGS="--lora-target both --lora-r 16 --lora-alpha 32" ;;
    lora-text) ARGS="--lora-target text --lora-r 16 --lora-alpha 32" ;;
    custom)    ARGS="" ;;
    *) echo "unknown preset $PRESET" >&2; exit 2 ;;
  esac
  RUN="${RUN_NAME:-${PRESET}-vm}"
  MODE=offline
  if [ -n "${WANDB_API_KEY:-}" ]; then
    MODE=online
    tmp="$(mktemp)"; printf 'WANDB_API_KEY=%s\n' "$WANDB_API_KEY" > "$tmp"
    scp_to "$tmp" "$VM:/home/$REMOTE_USER/ft-wandb.env"; rm -f "$tmp"
  fi
  ssh_vm "set -e
sudo docker compose -f /opt/dishmatch/src/model-server/docker-compose.yml stop vllm scorer >/dev/null 2>&1 || true
envf=/dev/null
if [ -f /home/$REMOTE_USER/ft-wandb.env ]; then sudo install -m 600 /home/$REMOTE_USER/ft-wandb.env $BASE/wandb.env; rm -f /home/$REMOTE_USER/ft-wandb.env; envf=$BASE/wandb.env; fi
sudo docker rm -f ft-$RUN >/dev/null 2>&1 || true
sudo docker run -d --name ft-$RUN --gpus all --shm-size 8g --env-file \$envf \
  -e WANDB_PROJECT=${WANDB_PROJECT:-dishmatch-siglip} -e WANDB_ENTITY=${WANDB_ENTITY:-} -e WANDB_DIR=/runs \
  -v $BASE/data:/data:ro -v $BASE/runs:/runs -v dishmatch_ft_hf:/cache/huggingface \
  dishmatch-model-finetune $ARGS --run-name $RUN --data-dir /data/$DATA_VERSION --output-dir /runs/$RUN \
  --wandb-mode $MODE --tags vm,data-$DATA_VERSION,$PRESET $*
echo started ft-$RUN"
  echo "follow: bash src/model-finetune/run_on_vm.sh logs $RUN"
  ;;
logs)
  RUN="${1:-}"
  ssh_vm "c=\$(sudo docker ps -a --filter name=ft-$RUN --format '{{.Names}}' | head -1); echo \"== \$c\"; sudo docker logs --tail 40 \$c 2>&1 | grep -E 'finetune \||Error|Traceback'"
  ;;
fetch)
  RUN="${1:?usage: run_on_vm.sh fetch <run>}"
  ssh_vm "sudo rm -rf /home/$REMOTE_USER/ft-$RUN && sudo cp -r $BASE/runs/$RUN /home/$REMOTE_USER/ft-$RUN && sudo chown -R $REMOTE_USER /home/$REMOTE_USER/ft-$RUN"
  mkdir -p data/finetune-runs
  gcloud compute scp --recurse --quiet --project "$PROJECT" --zone "$ZONE" "$VM:/home/$REMOTE_USER/ft-$RUN" data/finetune-runs/ >/dev/null
  rm -rf "data/finetune-runs/$RUN" && mv "data/finetune-runs/ft-$RUN" "data/finetune-runs/$RUN"
  ssh_vm "rm -rf /home/$REMOTE_USER/ft-$RUN"
  echo "outputs in data/finetune-runs/$RUN"
  ;;
models-up)
  ssh_vm "sudo docker compose -f /opt/dishmatch/src/model-server/docker-compose.yml start vllm scorer && sudo docker ps --format '{{.Names}} {{.Status}}' | grep dishmatch"
  ;;
*) echo "unknown command $CMD" >&2; exit 2 ;;
esac
