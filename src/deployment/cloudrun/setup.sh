#!/usr/bin/env bash
# One-time project setup for the Cloud Run deployment (project owner). Safe to re-run.
#
#   bash src/deployment/cloudrun/setup.sh
#
# Creates: the APIs, two service accounts (models: scorer + reader; api: the app), read access to
# the bucket for the models account, the MODEL_API_KEY secret (a random key; the model services and
# the API read it), and an Artifact Registry mirror of Docker Hub for the vLLM image. The deploy
# scripts need only roles/run.admin, roles/iam.serviceAccountUser on both accounts and Artifact
# Registry push.
set -euo pipefail
cd "$(dirname "$0")/../../.."
. src/deployment/cloudrun/env.sh

echo "== APIs"
gcloud services enable run.googleapis.com secretmanager.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com monitoring.googleapis.com --project "$PROJECT"

echo "== service accounts"
for pair in "dishmatch-models:Cloud Run: SigLIP scorer and Qwen reader" "dishmatch-api:Cloud Run: the app (web + FastAPI backend)"; do
  name="${pair%%:*}"; display="${pair#*:}"
  gcloud iam service-accounts describe "$name@$PROJECT.iam.gserviceaccount.com" --project "$PROJECT" >/dev/null 2>&1 \
    || gcloud iam service-accounts create "$name" --project "$PROJECT" --display-name "$display"
done
# objectViewer reads the files; legacyBucketReader adds storage.buckets.get, which vLLM's GCS loader needs
for role in roles/storage.objectViewer roles/storage.legacyBucketReader; do
  gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member "serviceAccount:$SA_MODELS" --role "$role" >/dev/null
done
for sa in "$SA_MODELS" "$SA_API"; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$sa" --role roles/logging.logWriter --condition=None --quiet >/dev/null
done

echo "== secret $SECRET (random key, never printed; pinned to $REGION because of the org's location policy)"
if ! gcloud secrets describe "$SECRET" --project "$PROJECT" >/dev/null 2>&1; then
  openssl rand -hex 32 | tr -d '\n' | gcloud secrets create "$SECRET" --project "$PROJECT" \
    --replication-policy user-managed --locations "$REGION" --data-file=-
fi
for sa in "$SA_MODELS" "$SA_API"; do
  gcloud secrets add-iam-policy-binding "$SECRET" --project "$PROJECT" --member "serviceAccount:$sa" --role roles/secretmanager.secretAccessor >/dev/null
done

echo "== Docker Hub mirror ($DOCKERHUB)"
gcloud artifacts repositories describe dockerhub --location "$REGION" --project "$PROJECT" >/dev/null 2>&1 \
  || gcloud artifacts repositories create dockerhub --location "$REGION" --project "$PROJECT" --repository-format docker \
       --mode remote-repository --remote-docker-repo DOCKER-HUB --description "Docker Hub mirror (vLLM image)"
echo "done"
