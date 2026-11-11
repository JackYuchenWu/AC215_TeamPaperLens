#!/usr/bin/env bash
# Put a fine-tuned SigLIP adapter behind the scorer on the GPU VM. Run from the laptop.
#
#   src/deployment/pull_adapter.sh <run>            e.g. lora-20261108-120000
#   src/deployment/pull_adapter.sh <run>/<variant>  e.g. all-vertex-v3/lora (a run that trained
#                                                   several variants keeps each in model/<variant>/)
#   src/deployment/pull_adapter.sh --off            back to the zero-shot base model
#
# Copies gs://<bucket>/finetune-runs/<run>/model/[<variant>/] to /opt/dishmatch/adapters/<run>[/<variant>] on the VM, sets
# SCORER_ADAPTER=/adapters/<run> in the VM's src/model-server/.env and restarts the scorer. Check
# the result with `curl -s localhost:8003/health` through the tunnel: "adapter" names the run.
# deploy_model_server.sh copies the laptop's src/model-server/.env to the VM: add the same
# SCORER_ADAPTER line there too, or the next deploy switches the scorer back to the base model.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a
PROJECT="${GCP_PROJECT:-ac215-513523}"; ZONE="${GCP_ZONE:-us-west1-c}"; VM="${VM_NAME:-dishmatch-gpu}"
BUCKET="${GCS_BUCKET:-${PROJECT}-dishmatch}"
RUN="${1:?usage: pull_adapter.sh <run>[/<variant>] | --off}"
ENVF=/opt/dishmatch/src/model-server/.env
SRC="gs://$BUCKET/finetune-runs/${RUN%%/*}/model"
[ "$RUN" = "${RUN%%/*}" ] || SRC="$SRC/${RUN#*/}"

if [ "$RUN" = "--off" ]; then
  SET="sudo sed -i '/^SCORER_ADAPTER=/d' $ENVF"
  COPY="true"
else
  SET="sudo sed -i '/^SCORER_ADAPTER=/d' $ENVF && echo 'SCORER_ADAPTER=/adapters/$RUN' | sudo tee -a $ENVF >/dev/null"
  COPY="sudo mkdir -p /opt/dishmatch/adapters/$RUN && sudo gcloud storage rsync -r $SRC /opt/dishmatch/adapters/$RUN"
fi
gcloud compute ssh "$VM" --project "$PROJECT" --zone "$ZONE" --quiet --command "
set -e
$COPY
$SET
cd /opt/dishmatch && sudo docker compose -f src/model-server/docker-compose.yml up -d --force-recreate scorer 2>&1 | tail -2
for i in \$(seq 1 30); do sleep 10; curl -s -m 3 localhost:8003/health | grep -q '\"ready\":true' && { curl -s localhost:8003/health; echo; exit 0; }; done
echo SCORER_TIMEOUT; exit 1
" 2>&1 | grep -viE 'plink|Store key|trust this host|carry on|press Return'
