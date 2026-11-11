#!/usr/bin/env bash
# Compile and submit the Vertex AI pipeline from a container (nothing to install locally).
#
#   bash src/ml-workflow/run.sh --smoke           # quick end-to-end run on a small subset
#   bash src/ml-workflow/run.sh                   # full run
#   bash src/ml-workflow/run.sh --compile-only    # just regenerate pipeline.json
#
# Image tags: DATA_IMAGE / TRAIN_IMAGE (default: the :latest tags in Artifact Registry). The compiled
# spec is written to src/ml-workflow/pipeline.json, so every submitted pipeline is in git.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a
REG="${VERTEX_REGION:-us-central1}-docker.pkg.dev/${VERTEX_PROJECT:-${GCP_PROJECT:-ac215-513523}}/${AR_REPO:-dishmatch}"
docker build -q -t dishmatch-ml-workflow src/ml-workflow >/dev/null
TOKEN=""; command -v gcloud >/dev/null && TOKEN="$(gcloud auth print-access-token 2>/dev/null || true)"
DIR="$(cd src/ml-workflow && pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm -v "$DIR:/app/ml-workflow" \
  -e GCP_TOKEN="$TOKEN" -e VERTEX_PROJECT="${VERTEX_PROJECT:-}" -e GCP_PROJECT="${GCP_PROJECT:-ac215-513523}" \
  -e VERTEX_REGION="${VERTEX_REGION:-us-central1}" -e GCS_BUCKET="${GCS_BUCKET:-}" -e PIPELINE_SA="${PIPELINE_SA:-}" \
  -e DATA_IMAGE="${DATA_IMAGE:-$REG/finetune-data:latest}" -e TRAIN_IMAGE="${TRAIN_IMAGE:-$REG/model-finetune:latest}" \
  dishmatch-ml-workflow "$@"
