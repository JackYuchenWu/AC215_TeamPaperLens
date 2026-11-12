#!/usr/bin/env bash
# Put a fine-tuned SigLIP adapter behind the scorer on the GPU VM. Run from the laptop.
#
#   src/deployment/pull_adapter.sh gs://ac215-513523-dishmatch/models/siglip-lora/<run>   # from the bucket
#   src/deployment/pull_adapter.sh data/finetune-runs/lora-local   # a run folder on this machine
#   src/deployment/pull_adapter.sh lora-vm                         # a run trained on the VM (run_on_vm.sh)
#   src/deployment/pull_adapter.sh --off                           # back to the zero-shot base model
#
# Installs the run as /opt/dishmatch/adapters/<run> on the VM, sets SCORER_ADAPTER=/adapters/<run>
# in the VM's src/model-server/.env and recreates the scorer. Check with `curl -s localhost:8003/health`
# through the tunnel: "adapter" names the run.
# deploy_model_server.sh copies the laptop's src/model-server/.env to the VM: add the same
# SCORER_ADAPTER line there too, or the next deploy switches the scorer back to the base model.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a
PROJECT="${GCP_PROJECT:-ac215-513523}"; ZONE="${GCP_ZONE:-us-west1-c}"; VM="${VM_NAME:-dishmatch-gpu}"
REMOTE_USER="${VM_SSH_USER:-$(whoami | sed 's/.*\\\\//')}"
ARG="${1:?usage: pull_adapter.sh gs://<bucket>/<run dir> | <local run dir> | <vm run name> | --off}"
ENVF=/opt/dishmatch/src/model-server/.env

if [ "$ARG" = "--off" ]; then
  COPY="true"
  SET="sudo sed -i '/^SCORER_ADAPTER=/d' $ENVF"
else
  if [[ "$ARG" == gs://* ]]; then
    # straight from the bucket: the VM's own service account reads it (no copy through the laptop)
    SRC="${ARG%/}"
    RUN="${ADAPTER_NAME:-$(basename "$(dirname "$SRC")")-$(basename "$SRC")}"   # e.g. model-lora, siglip-lora-<run>
    gcloud storage ls "$SRC/adapter/adapter_model.safetensors" >/dev/null 2>&1 \
      || { echo "$SRC has no adapter/adapter_model.safetensors" >&2; exit 1; }
    COPY="sudo mkdir -p /opt/dishmatch/adapters/$RUN && sudo gcloud storage rsync -r -x 'wandb/.*|checkpoint/.*' $SRC /opt/dishmatch/adapters/$RUN"
  elif [ -d "$ARG" ]; then
    RUN="$(basename "$ARG")"
    [ -f "$ARG/adapter/adapter_model.safetensors" ] || { echo "$ARG has no adapter/ (eval-only run?)" >&2; exit 1; }
    echo "== copying $ARG to $VM"
    gcloud compute ssh "$VM" --project "$PROJECT" --zone "$ZONE" --quiet --command "rm -rf /home/$REMOTE_USER/$RUN" >/dev/null 2>&1 || true
    gcloud compute scp --recurse --quiet --project "$PROJECT" --zone "$ZONE" "$ARG" "$VM:/home/$REMOTE_USER/" >/dev/null
    COPY="sudo mkdir -p /opt/dishmatch/adapters && sudo rm -rf /opt/dishmatch/adapters/$RUN && sudo mv /home/$REMOTE_USER/$RUN /opt/dishmatch/adapters/$RUN"
  else
    RUN="$ARG"     # trained on the VM by src/model-finetune/run_on_vm.sh
    COPY="sudo mkdir -p /opt/dishmatch/adapters && sudo rm -rf /opt/dishmatch/adapters/$RUN && sudo cp -r /opt/dishmatch/finetune/runs/$RUN /opt/dishmatch/adapters/$RUN"
  fi
  SET="sudo sed -i '/^SCORER_ADAPTER=/d' $ENVF && echo 'SCORER_ADAPTER=/adapters/$RUN' | sudo tee -a $ENVF >/dev/null"
fi
gcloud compute ssh "$VM" --project "$PROJECT" --zone "$ZONE" --quiet --command "
set -e
$COPY
$SET
cd /opt/dishmatch && sudo docker compose -f src/model-server/docker-compose.yml up -d --force-recreate scorer 2>&1 | tail -2
for i in \$(seq 1 30); do sleep 10; curl -s -m 3 localhost:8003/health | grep -q '\"ready\":true' && { curl -s localhost:8003/health; echo; exit 0; }; done
echo SCORER_TIMEOUT; exit 1
" 2>&1 | grep -viE 'plink|Store key|trust this host|carry on|press Return'
