#!/usr/bin/env bash
# Forward the model server ports from the GPU VM to this laptop (keep this terminal open).
#   localhost:8001 -> vLLM (Qwen3.5-4B)      localhost:8002 -> d1-server (d1-2B)
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a
exec gcloud compute ssh "${VM_NAME:-dishmatch-gpu}" --project "${GCP_PROJECT:-ac215-513523}" \
  --zone "${GCP_ZONE:-us-east1-b}" -- -N -L 8001:localhost:8001 -L 8002:localhost:8002
