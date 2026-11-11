#!/usr/bin/env bash
# One-time: let the Cloud Run backend reach the model server on the GPU VM over the VPC.
#
#   bash src/deployment/vm_bind_internal.sh
#
# Copies the current src/model-server/docker-compose.yml to the VM, sets MODEL_BIND_ADDR=0.0.0.0 in
# the VM's src/model-server/.env and recreates vllm + scorer. The ports then listen on the VM's
# internal address as well as loopback (the SSH tunnel keeps working). Nothing is opened to the
# internet: the default network only admits 8001/8003 from inside the VPC (rule default-allow-internal),
# and both services still require MODEL_API_KEY. Prints the internal IP and the firewall rules
# that apply, so the deploy can be checked.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a
PROJECT="${GCP_PROJECT:-ac215-513523}"; ZONE="${GCP_ZONE:-us-west1-c}"; VM="${VM_NAME:-dishmatch-gpu}"
REMOTE_USER="${VM_SSH_USER:-$(whoami | sed 's/.*\\\\//')}"

gcloud compute scp --quiet --project "$PROJECT" --zone "$ZONE" src/model-server/docker-compose.yml \
  "$VM:/home/$REMOTE_USER/model-server-compose.yml" >/dev/null
gcloud compute ssh "$VM" --project "$PROJECT" --zone "$ZONE" --quiet --command "
set -e
cd /opt/dishmatch
sudo install -m 644 /home/$REMOTE_USER/model-server-compose.yml src/model-server/docker-compose.yml
rm -f /home/$REMOTE_USER/model-server-compose.yml
sudo sed -i '/^MODEL_BIND_ADDR=/d' src/model-server/.env
echo 'MODEL_BIND_ADDR=0.0.0.0' | sudo tee -a src/model-server/.env >/dev/null
sudo docker compose -f src/model-server/docker-compose.yml up -d vllm scorer 2>&1 | tail -3
sudo docker ps --format '{{.Names}} {{.Ports}}' | grep -E 'vllm|scorer'
" 2>&1 | grep -viE 'plink|Store key|trust this host|carry on|press Return'
echo "internal IP: $(gcloud compute instances describe "$VM" --project "$PROJECT" --zone "$ZONE" --format='value(networkInterfaces[0].networkIP)')"
gcloud compute firewall-rules list --project "$PROJECT" \
  --format="table(name,network,sourceRanges.list(),allowed[].map().firewall_rule().list(),targetTags.list())"
