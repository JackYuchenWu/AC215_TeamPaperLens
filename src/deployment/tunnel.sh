#!/usr/bin/env bash
# Forward the model server ports from the GPU VM to this laptop (keep this terminal open).
#   localhost:8001 -> vLLM (Qwen3.5-4B)    localhost:8003 -> scorer (SigLIP 2)    localhost:8002 -> d1 (experiments)
# Uses plain OpenSSH with the key gcloud created (~/.ssh/google_compute_engine), because
# `gcloud compute ssh` on Windows hands port forwarding to PuTTY. Works on macOS/Linux too.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a
PROJECT="${GCP_PROJECT:-ac215-513523}"; ZONE="${GCP_ZONE:-us-west1-c}"; VM="${VM_NAME:-dishmatch-gpu}"
USER_NAME="${VM_SSH_USER:-$(whoami | sed 's/.*\\\\//')}"
KEY="${VM_SSH_KEY:-$HOME/.ssh/google_compute_engine}"
if [ ! -f "$KEY" ]; then
  echo "no SSH key at $KEY: run 'gcloud compute ssh $VM --zone $ZONE --command true' once to create it" >&2; exit 1
fi
IP=$(gcloud compute instances describe "$VM" --project "$PROJECT" --zone "$ZONE" \
     --format="value(networkInterfaces[0].accessConfigs[0].natIP)")
[ -n "$IP" ] || { echo "VM $VM has no external IP (is it running? make vm-start)" >&2; exit 1; }
echo "tunnel: localhost:8001 -> vllm, localhost:8003 -> scorer, localhost:8002 -> d1 (if running)  (via $USER_NAME@$IP). Ctrl-C to stop."
exec ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
  -N -L 8001:localhost:8001 -L 8003:localhost:8003 -L 8002:localhost:8002 "$USER_NAME@$IP"
