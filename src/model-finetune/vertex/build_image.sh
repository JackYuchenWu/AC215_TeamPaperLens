#!/usr/bin/env bash
# Build and push the fine-tuning image, tagged with the git commit (plus "-dirty" when the tree has
# uncommitted changes, so a model card never claims a commit it was not built from).
#
#   bash src/model-finetune/vertex/build_image.sh           # Cloud Build (default)
#   BUILD=local bash src/model-finetune/vertex/build_image.sh   # docker build + push from this machine
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -f .env ] && set -a && . ./.env && set +a

PROJECT="${VERTEX_PROJECT:-${GCP_PROJECT:-ac215-513523}}"   # Vertex may live in another project than the VM
REGION="${VERTEX_REGION:-us-central1}"
REPO="${AR_REPO:-dishmatch}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/model-finetune"
SHA="$(git rev-parse --short=12 HEAD)"
[ -n "$(git status --porcelain -- src/model-finetune src/dishmatch-core)" ] && SHA="${SHA}-dirty"

echo "building ${IMAGE}:${SHA}"
if [ "${BUILD:-cloud}" = "local" ]; then
  gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
  docker build --build-arg "GIT_SHA=${SHA}" -f src/model-finetune/Dockerfile -t "${IMAGE}:${SHA}" -t "${IMAGE}:latest" src
  docker push "${IMAGE}:${SHA}"
  docker push "${IMAGE}:latest"
else
  gcloud builds submit src --project "$PROJECT" --region "$REGION" \
    --config src/model-finetune/vertex/cloudbuild.yaml \
    --substitutions "_IMAGE=${IMAGE},_GIT_SHA=${SHA}"
fi
echo "${IMAGE}:${SHA}" > "$(dirname "$0")/.last_image"
echo "pushed ${IMAGE}:${SHA}"
