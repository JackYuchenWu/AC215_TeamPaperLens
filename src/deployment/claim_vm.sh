#!/usr/bin/env bash
# Claim L4 capacity: try to create the VM in every zone that already holds a staged boot disk
# (named <VM>-boot, made from the snapshot with stage_disks.sh). One pass over the zones; exit 0
# as soon as a VM exists. Loop it from the caller. Leftover staged disks are deleted on success.
#
#   src/deployment/stage_disks.sh dishmatch-gpu-20261103 us-west4-c us-east4-a us-east4-c us-east1-b
#   until src/deployment/claim_vm.sh us-west4-c us-east4-a us-east4-c us-east1-b; do sleep 60; done
set -uo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a
PROJECT="${GCP_PROJECT:-ac215-513523}"; VM="${VM_NAME:-dishmatch-gpu}"; MACHINE="${VM_MACHINE_TYPE:-g2-standard-4}"
ZONES="${*:?zones with a staged disk}"

for zone in $ZONES; do
  region="${zone%-*}"
  gcloud compute disks describe "$VM-boot" --project "$PROJECT" --zone "$zone" --format="value(status)" 2>/dev/null | grep -q READY || { echo "$zone: no staged disk"; continue; }
  if gcloud compute instances create "$VM" --project "$PROJECT" --zone "$zone" --machine-type "$MACHINE" \
       --accelerator type=nvidia-l4,count=1 --maintenance-policy TERMINATE \
       --disk "name=$VM-boot,boot=yes,auto-delete=yes" --tags dishmatch \
       --metadata-from-file startup-script=src/deployment/startup.sh --quiet >/tmp/claim_vm_out.txt 2>&1; then
    ip=$(gcloud compute instances describe "$VM" --project "$PROJECT" --zone "$zone" --format="value(networkInterfaces[0].accessConfigs[0].natIP)")
    gcloud compute addresses create "dishmatch-ip-$region" --project "$PROJECT" --region "$region" --addresses "$ip" --quiet >/dev/null 2>&1 || true
    gcloud compute resource-policies describe dishmatch-nightly-stop --project "$PROJECT" --region "$region" >/dev/null 2>&1 \
      || gcloud compute resource-policies create instance-schedule dishmatch-nightly-stop --project "$PROJECT" --region "$region" \
           --vm-stop-schedule "0 2 * * *" --timezone America/New_York --quiet >/dev/null
    gcloud compute instances add-resource-policies "$VM" --project "$PROJECT" --zone "$zone" --resource-policies dishmatch-nightly-stop --quiet >/dev/null 2>&1 || true
    for other in $ZONES; do
      [ "$other" = "$zone" ] || gcloud compute disks delete "$VM-boot" --project "$PROJECT" --zone "$other" --quiet >/dev/null 2>&1 || true
    done
    echo "CLAIMED zone=$zone ip=$ip"
    exit 0
  fi
  echo "$zone: $(grep -oE 'ZONE_RESOURCE_POOL_EXHAUSTED|QUOTA_EXCEEDED|alreadyExists|[A-Z_]{8,}' /tmp/claim_vm_out.txt | head -1 || tail -1 /tmp/claim_vm_out.txt)"
done
exit 1
