#!/usr/bin/env bash
# One-time GCP setup for serverless fine-tuning on Vertex AI. Safe to re-run.
#
#   bash src/model-finetune/vertex/setup.sh        (or: make vertex-setup)
#
# Creates: APIs, the data bucket, the Artifact Registry repository, a service account for the
# training jobs with the roles it needs, and the Secret Manager secret for the W&B API key.
# Reads GCP_PROJECT, VERTEX_REGION, GCS_BUCKET, AR_REPO, VERTEX_SA from the environment or .env.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -f .env ] && set -a && . ./.env && set +a

PROJECT="${VERTEX_PROJECT:-${GCP_PROJECT:-ac215-513523}}"   # Vertex may live in another project than the VM
REGION="${VERTEX_REGION:-us-central1}"
BUCKET="${GCS_BUCKET:-${PROJECT}-dishmatch}"
REPO="${AR_REPO:-dishmatch}"
SA_NAME="${VERTEX_SA_NAME:-dishmatch-trainer}"
SA="${SA_NAME}@${PROJECT}.iam.gserviceaccount.com"
SECRET="${WANDB_SECRET_NAME:-wandb-api-key}"

echo "project=$PROJECT region=$REGION bucket=gs://$BUCKET repo=$REPO sa=$SA"

gcloud services enable aiplatform.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com \
  secretmanager.googleapis.com storage.googleapis.com --project "$PROJECT"

# Bucket in the same region as the jobs (no cross-region egress while training)
if ! gcloud storage buckets describe "gs://$BUCKET" --project "$PROJECT" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://$BUCKET" --project "$PROJECT" --location "$REGION" --uniform-bucket-level-access
fi

# Docker repository for the training image
if ! gcloud artifacts repositories describe "$REPO" --location "$REGION" --project "$PROJECT" >/dev/null 2>&1; then
  gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION" --project "$PROJECT" \
    --description "dishmatch images"
fi

# Service account the Vertex AI jobs run as
if ! gcloud iam service-accounts describe "$SA" --project "$PROJECT" >/dev/null 2>&1; then
  gcloud iam service-accounts create "$SA_NAME" --project "$PROJECT" --display-name "dishmatch Vertex AI trainer"
fi
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member "serviceAccount:$SA" \
  --role roles/storage.objectAdmin >/dev/null
for role in roles/aiplatform.user roles/logging.logWriter roles/artifactregistry.reader; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$SA" --role "$role" \
    --condition None >/dev/null
done

# W&B API key: create the secret once, then add the key as a version (never commit it)
if ! gcloud secrets describe "$SECRET" --project "$PROJECT" >/dev/null 2>&1; then
  gcloud secrets create "$SECRET" --project "$PROJECT" --replication-policy automatic
  echo
  echo "Add your W&B API key (https://wandb.ai/authorize) as the first version:"
  echo "  printf '%s' \"\$WANDB_API_KEY\" | gcloud secrets versions add $SECRET --project $PROJECT --data-file=-"
fi
gcloud secrets add-iam-policy-binding "$SECRET" --project "$PROJECT" --member "serviceAccount:$SA" \
  --role roles/secretmanager.secretAccessor >/dev/null

cat <<EOF

Done. Next:
  1. GPU quota for Vertex AI training is separate from the VM quota. Check it:
       Console > IAM & Admin > Quotas, filter "Custom model training Nvidia L4 GPUs per region",
       region $REGION; request 1 if the limit is 0 (justification: Harvard AC215 course project).
  2. make finetune-data && make finetune-data-upload     # shards -> gs://$BUCKET/finetune/<version>
  3. make vertex-image                                   # Cloud Build -> $REGION-docker.pkg.dev/$PROJECT/$REPO/model-finetune
  4. make vertex-baseline | vertex-lora | vertex-lora-text
EOF
