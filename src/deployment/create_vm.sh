#!/usr/bin/env bash
# Create the GPU VM for the model server (one-time). Safe to re-run: existing resources are kept.
# Usage: src/deployment/create_vm.sh   (reads GCP_PROJECT, VM_NAME, GCP_ZONE from the environment or .env)
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a

PROJECT="${GCP_PROJECT:-ac215-513523}"
VM="${VM_NAME:-dishmatch-gpu}"
REGION="${GCP_REGION:-us-east1}"
# L4 stock varies by the hour: east coast first, then every other US zone that offers an L4
ZONES="${GCP_ZONE:-us-east1-b} us-east1-b us-east1-c us-east1-d us-east4-a us-east4-c us-central1-a us-central1-b us-central1-c us-west1-a us-west1-b us-west1-c us-west4-a us-west4-c"
MACHINE="${VM_MACHINE_TYPE:-g2-standard-4}"
DISK_GB="${VM_DISK_GB:-150}"
IMAGE_FAMILY="common-cu129-ubuntu-2404-nvidia-580"
IMAGE_PROJECT="deeplearning-platform-release"

echo "project=$PROJECT vm=$VM machine=$MACHINE"

# Firewall: port 80 for the demo frontend (SSH uses the default rule + gcloud compute ssh)
if ! gcloud compute firewall-rules describe dishmatch-web --project "$PROJECT" >/dev/null 2>&1; then
  gcloud compute firewall-rules create dishmatch-web --project "$PROJECT" --allow tcp:80 \
    --target-tags dishmatch --source-ranges 0.0.0.0/0 --description "dishmatch demo frontend"
fi

# VM: try zones in order until one has L4 capacity
if gcloud compute instances list --project "$PROJECT" --filter="name=$VM" --format="value(name)" | grep -q "^$VM$"; then
  echo "VM $VM already exists"; exit 0
fi
for zone in $ZONES; do
  echo "creating $VM in $zone ..."
  if gcloud compute instances create "$VM" --project "$PROJECT" --zone "$zone" \
      --machine-type "$MACHINE" --accelerator type=nvidia-l4,count=1 --maintenance-policy TERMINATE \
      --image-family "$IMAGE_FAMILY" --image-project "$IMAGE_PROJECT" \
      --boot-disk-size "${DISK_GB}GB" --boot-disk-type pd-balanced --tags dishmatch \
      --metadata-from-file startup-script=src/deployment/startup.sh; then
    region="${zone%-*}"
    ip=$(gcloud compute instances describe "$VM" --project "$PROJECT" --zone "$zone" \
         --format="value(networkInterfaces[0].accessConfigs[0].natIP)")
    # Promote the ephemeral IP to a static one in the VM's region (keeps the demo URL stable)
    gcloud compute addresses create "dishmatch-ip-${region}" --project "$PROJECT" --region "$region" --addresses "$ip" || true
    # Nightly auto-stop at 02:00 America/New_York (cost guard)
    gcloud compute resource-policies describe dishmatch-nightly-stop --project "$PROJECT" --region "$region" >/dev/null 2>&1 \
      || gcloud compute resource-policies create instance-schedule dishmatch-nightly-stop --project "$PROJECT" \
           --region "$region" --vm-stop-schedule "0 2 * * *" --timezone America/New_York
    gcloud compute instances add-resource-policies "$VM" --project "$PROJECT" --zone "$zone" --resource-policies dishmatch-nightly-stop || true
    echo "created in $zone with IP $ip. Set GCP_ZONE=$zone in .env"
    exit 0
  fi
done
echo "no zone had capacity; retry in an hour (or run again in a loop)" >&2
exit 1
