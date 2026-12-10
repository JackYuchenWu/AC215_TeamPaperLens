#!/usr/bin/env bash
# One-time setup of the GKE deployment and of GitHub Actions' access to GCP. Run once by a
# project owner (it creates IAM bindings), from the repo root, after the Cloud Run setup
# (src/deployment/cloudrun/setup.sh: bucket, registry, service accounts, the model-api-key secret).
#
#   bash src/deployment/k8s/setup_gke.sh
#
# It is idempotent: every step checks whether its resource exists first.
#   1. APIs: Kubernetes Engine, IAM credentials, STS (for GitHub's OIDC tokens)
#   2. an Autopilot cluster "dishmatch" in us-central1 (Google manages nodes, pay per pod request)
#   3. a global static IP "dishmatch-ip" for the Ingress (stable public URL / QR code)
#   4. Workload Identity: the api pods act as dishmatch-api@ (which may call the private model services)
#   5. the namespace and the model-api-key Secret, copied from Secret Manager
#   6. GitHub Actions: a "github-deployer" service account, reached through Workload Identity
#      Federation (no JSON keys); prints the two values to store as GitHub repository variables.
set -euo pipefail
cd "$(dirname "$0")/../../.."
. src/deployment/cloudrun/env.sh

CLUSTER="${GKE_CLUSTER:-dishmatch}"
GKE_REGION="${GKE_REGION:-$REGION}"
GITHUB_REPO="${GITHUB_REPO:-JackYuchenWu/AC215_TeamPaperLens}"
SA_DEPLOY="github-deployer@${PROJECT}.iam.gserviceaccount.com"
POOL=github
PROVIDER=github-oidc
NUMBER="$(gcloud projects describe "$PROJECT" --format 'value(projectNumber)')"

echo "== 1. APIs"
gcloud services enable container.googleapis.com iamcredentials.googleapis.com sts.googleapis.com \
  secretmanager.googleapis.com --project "$PROJECT"

echo "== 2. Autopilot cluster $CLUSTER ($GKE_REGION)"
if ! gcloud container clusters describe "$CLUSTER" --region "$GKE_REGION" --project "$PROJECT" >/dev/null 2>&1; then
  gcloud container clusters create-auto "$CLUSTER" --region "$GKE_REGION" --project "$PROJECT" \
    --release-channel regular --labels app=dishmatch
fi
gcloud container clusters get-credentials "$CLUSTER" --region "$GKE_REGION" --project "$PROJECT"

echo "== 3. static IP dishmatch-ip"
gcloud compute addresses describe dishmatch-ip --global --project "$PROJECT" >/dev/null 2>&1 \
  || gcloud compute addresses create dishmatch-ip --global --project "$PROJECT"

echo "== 4. Workload Identity for the api pods"
gcloud iam service-accounts add-iam-policy-binding "$SA_API" --project "$PROJECT" --quiet >/dev/null \
  --role roles/iam.workloadIdentityUser --member "serviceAccount:${PROJECT}.svc.id.goog[dishmatch/dishmatch-api]"

echo "== 5. namespace + model-api-key secret"
kubectl apply -f src/deployment/k8s/base/namespace.yaml
# --from-literal, not --from-file=/dev/stdin: kubectl.exe on Windows (Git Bash) cannot read /dev/stdin
MODEL_API_KEY="$(gcloud secrets versions access latest --secret "$SECRET" --project "$PROJECT")"
kubectl create secret generic model-api-key -n dishmatch --from-literal=MODEL_API_KEY="$MODEL_API_KEY" \
  --dry-run=client -o yaml | kubectl apply -f -
unset MODEL_API_KEY

echo "== 6. GitHub Actions -> $SA_DEPLOY (Workload Identity Federation, repo $GITHUB_REPO)"
gcloud iam service-accounts describe "$SA_DEPLOY" --project "$PROJECT" >/dev/null 2>&1 \
  || gcloud iam service-accounts create github-deployer --project "$PROJECT" --display-name "GitHub Actions deployer"
# CD (cd.yml): push images, deploy to GKE, read the Cloud Run model URLs, smoke test via the static IP.
# ML (ml-pipeline.yml): build training images with Cloud Build, submit Vertex pipelines, read/write
# the bucket, redeploy the scorer on Cloud Run after a model was promoted.
for role in roles/container.developer roles/artifactregistry.writer roles/run.developer \
            roles/compute.viewer roles/cloudbuild.builds.editor roles/aiplatform.user \
            roles/storage.objectAdmin roles/serviceusage.serviceUsageConsumer roles/logging.viewer; do
  gcloud projects add-iam-policy-binding "$PROJECT" --quiet >/dev/null --condition=None \
    --member "serviceAccount:$SA_DEPLOY" --role "$role"
done
# `gcloud builds submit` stages the source in gs://<bucket>/cloudbuild-source (env.sh build_image) and first
# reads that bucket's metadata (storage.buckets.get), which roles/storage.objectAdmin does not include
gcloud storage buckets add-iam-policy-binding "gs://${GCS_BUCKET:-${PROJECT}-dishmatch}" --quiet >/dev/null \
  --member "serviceAccount:$SA_DEPLOY" --role roles/storage.legacyBucketReader
# the deployer runs Cloud Build, Vertex steps and Cloud Run revisions as these accounts
for sa in "${NUMBER}-compute@developer.gserviceaccount.com" "$SA_MODELS"; do
  gcloud iam service-accounts add-iam-policy-binding "$sa" --project "$PROJECT" --quiet >/dev/null \
    --member "serviceAccount:$SA_DEPLOY" --role roles/iam.serviceAccountUser
done
gcloud secrets add-iam-policy-binding "$SECRET" --project "$PROJECT" --quiet >/dev/null \
  --member "serviceAccount:$SA_DEPLOY" --role roles/secretmanager.secretAccessor

gcloud iam workload-identity-pools describe "$POOL" --location global --project "$PROJECT" >/dev/null 2>&1 \
  || gcloud iam workload-identity-pools create "$POOL" --location global --project "$PROJECT" \
       --display-name "GitHub Actions"
gcloud iam workload-identity-pools providers describe "$PROVIDER" --workload-identity-pool "$POOL" \
    --location global --project "$PROJECT" >/dev/null 2>&1 \
  || gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" --workload-identity-pool "$POOL" \
       --location global --project "$PROJECT" --issuer-uri https://token.actions.githubusercontent.com \
       --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
       --attribute-condition "assertion.repository == '${GITHUB_REPO}'"
gcloud iam service-accounts add-iam-policy-binding "$SA_DEPLOY" --project "$PROJECT" --quiet >/dev/null \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/${NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/${GITHUB_REPO}"

cat <<EOF

Done. Store these as GitHub repository variables (Settings -> Secrets and variables -> Actions -> Variables):
  GCP_WIF_PROVIDER = projects/${NUMBER}/locations/global/workloadIdentityPools/${POOL}/providers/${PROVIDER}
  GCP_DEPLOY_SA    = ${SA_DEPLOY}
or with the GitHub CLI:
  gh variable set GCP_WIF_PROVIDER --repo ${GITHUB_REPO} --body projects/${NUMBER}/locations/global/workloadIdentityPools/${POOL}/providers/${PROVIDER}
  gh variable set GCP_DEPLOY_SA --repo ${GITHUB_REPO} --body ${SA_DEPLOY}
Then deploy once by hand (bash src/deployment/k8s/deploy.sh) or push to main.
Public URL: http://$(gcloud compute addresses describe dishmatch-ip --global --project "$PROJECT" --format 'value(address)')
EOF
