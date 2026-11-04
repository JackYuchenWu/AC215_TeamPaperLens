#!/usr/bin/env bash
# Create a boot disk from a snapshot in several zones at once (for claim_vm.sh).
#   src/deployment/stage_disks.sh <snapshot> <zone> [zone ...]
# Each staged disk costs about $0.02 per hour; claim_vm.sh deletes the unused ones on success.
set -uo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a
PROJECT="${GCP_PROJECT:-ac215-513523}"; VM="${VM_NAME:-dishmatch-gpu}"
SNAP="${1:?snapshot}"; shift
for zone in "$@"; do
  if gcloud compute disks describe "$VM-boot" --project "$PROJECT" --zone "$zone" >/dev/null 2>&1; then
    echo "$zone: disk exists"; continue
  fi
  ( gcloud compute disks create "$VM-boot" --project "$PROJECT" --zone "$zone" --source-snapshot "$SNAP" --type pd-balanced --quiet >/dev/null 2>&1 \
      && echo "$zone: disk ready" || echo "$zone: disk create FAILED" ) &
done
wait
