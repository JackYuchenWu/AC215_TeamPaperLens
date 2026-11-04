#!/usr/bin/env bash
# Push src/model-server to the GPU VM and (re)start the model containers. Run from the laptop.
#   src/deployment/deploy_model_server.sh            # vllm + scorer
# Copies to the VM home directory first because the Windows scp client does not expand ~/.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a
PROJECT="${GCP_PROJECT:-ac215-513523}"; ZONE="${GCP_ZONE:-us-west1-c}"; VM="${VM_NAME:-dishmatch-gpu}"
REMOTE_USER="${VM_SSH_USER:-$(whoami | sed 's/.*\\\\//')}"

[ -f src/model-server/.env ] || { echo "src/model-server/.env is missing (copy .env.example and set MODEL_API_KEY)" >&2; exit 1; }
echo "== copying src/model-server to $VM ($ZONE)"
# pscp needs an existing destination directory: copy into the home dir (creates model-server there)
gcloud compute ssh "$VM" --project "$PROJECT" --zone "$ZONE" --quiet --command "rm -rf /home/$REMOTE_USER/model-server" >/dev/null 2>&1 || true
gcloud compute scp --recurse --quiet --project "$PROJECT" --zone "$ZONE" src/model-server "$VM:/home/$REMOTE_USER/" >/dev/null
echo "== installing and starting"
gcloud compute ssh "$VM" --project "$PROJECT" --zone "$ZONE" --quiet --command "
set -e
sudo mkdir -p /opt/dishmatch/src
sudo rm -rf /opt/dishmatch/src/model-server
sudo mv /home/$REMOTE_USER/model-server /opt/dishmatch/src/model-server
cd /opt/dishmatch
sudo docker network inspect dishmatch >/dev/null 2>&1 || sudo docker network create dishmatch
sudo docker compose -f src/model-server/docker-compose.yml up -d --build --remove-orphans 2>&1 | tail -5
for i in \$(seq 1 60); do
  sleep 10
  v=\$(curl -s -m 3 localhost:8001/health >/dev/null && echo up || echo down)
  s=\$(curl -s -m 3 localhost:8003/health | grep -q '\"ready\":true' && echo up || echo down)
  echo \"\$((i*10))s  vllm=\$v  scorer=\$s\"
  [ \"\$v\" = up ] && [ \"\$s\" = up ] && { echo MODELS_READY; exit 0; }
done
echo MODELS_TIMEOUT; sudo docker ps --format '{{.Names}} {{.Status}}' | grep dishmatch; exit 1
" 2>&1 | grep -viE 'plink|Store key|trust this host|carry on|press Return'
