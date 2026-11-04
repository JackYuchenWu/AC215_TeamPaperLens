#!/usr/bin/env bash
# Recreate the GPU VM in another zone from a boot-disk snapshot when the current zone has no L4
# stock (a stopped GPU VM cannot start without capacity). Everything on the disk comes along:
# Docker images, model weights, caches, /opt/dishmatch.
#
#   src/deployment/move_vm.sh <snapshot-name> [zone ...]
#   e.g. src/deployment/move_vm.sh dishmatch-gpu-20261103 us-west1-a us-west1-b us-central1-a
#
# Afterwards: set GCP_ZONE in .env to the new zone, delete the old VM and its static IP
# (printed at the end), and re-run make tunnel.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a
PROJECT="${GCP_PROJECT:-ac215-513523}"; VM="${VM_NAME:-dishmatch-gpu}"; MACHINE="${VM_MACHINE_TYPE:-g2-standard-4}"
SNAP="${1:?snapshot name}"; shift
ZONES="${*:-us-west1-a us-west1-b us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-east1-b us-east1-c us-east1-d us-west4-a us-west4-c}"
OLD_ZONE="${GCP_ZONE:-}"

gcloud compute snapshots describe "$SNAP" --project "$PROJECT" --format="value(status)" | grep -q READY \
  || { echo "snapshot $SNAP is not READY" >&2; exit 1; }

for zone in $ZONES; do
  [ "$zone" = "$OLD_ZONE" ] && continue
  region="${zone%-*}"
  echo "== trying $zone"
  # 1. disk from the snapshot (fast, same region copies are incremental)
  gcloud compute disks create "$VM-boot" --project "$PROJECT" --zone "$zone" --source-snapshot "$SNAP" \
    --type pd-balanced --quiet >/dev/null 2>&1 || { echo "   disk create failed in $zone"; continue; }
  # 2. the VM on that disk
  if gcloud compute instances create "$VM" --project "$PROJECT" --zone "$zone" --machine-type "$MACHINE" \
       --accelerator type=nvidia-l4,count=1 --maintenance-policy TERMINATE --disk "name=$VM-boot,boot=yes,auto-delete=yes" \
       --tags dishmatch --metadata-from-file startup-script=src/deployment/startup.sh --quiet 2>/tmp/move_vm_err.txt; then
    ip=$(gcloud compute instances describe "$VM" --project "$PROJECT" --zone "$zone" --format="value(networkInterfaces[0].accessConfigs[0].natIP)")
    gcloud compute addresses create "dishmatch-ip-$region" --project "$PROJECT" --region "$region" --addresses "$ip" --quiet >/dev/null 2>&1 || true
    gcloud compute resource-policies describe dishmatch-nightly-stop --project "$PROJECT" --region "$region" >/dev/null 2>&1 \
      || gcloud compute resource-policies create instance-schedule dishmatch-nightly-stop --project "$PROJECT" --region "$region" \
           --vm-stop-schedule "0 2 * * *" --timezone America/New_York --quiet >/dev/null
    gcloud compute instances add-resource-policies "$VM" --project "$PROJECT" --zone "$zone" --resource-policies dishmatch-nightly-stop --quiet >/dev/null || true
    echo "MOVED: $VM now runs in $zone with IP $ip"
    echo "next: sed -i 's/^GCP_ZONE=.*/GCP_ZONE=$zone/' .env"
    [ -n "$OLD_ZONE" ] && echo "      gcloud compute instances delete $VM --zone $OLD_ZONE --quiet   # old VM (its disk is in the snapshot)" \
                       && echo "      gcloud compute addresses delete dishmatch-ip-${OLD_ZONE%-*} --region ${OLD_ZONE%-*} --quiet"
    exit 0
  fi
  echo "   $(grep -oE 'ZONE_RESOURCE_POOL_EXHAUSTED[A-Z_]*|QUOTA_EXCEEDED|[A-Z_]{8,}' /tmp/move_vm_err.txt | head -1 || tail -1 /tmp/move_vm_err.txt)"
  gcloud compute disks delete "$VM-boot" --project "$PROJECT" --zone "$zone" --quiet >/dev/null 2>&1 || true
done
echo "no zone had L4 capacity; try again later" >&2
exit 1
