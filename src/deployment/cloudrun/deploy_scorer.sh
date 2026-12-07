#!/usr/bin/env bash
# Deploy the SigLIP scorer (src/model-server/scorer) to Cloud Run on one L4. Run from the laptop.
#
#   bash src/deployment/cloudrun/deploy_scorer.sh                      # model named by models/scorer/latest.json
#   MODEL_ID=all-vertex-v3-lora bash src/deployment/cloudrun/deploy_scorer.sh
#   SKIP_BUILD=1 bash src/deployment/cloudrun/deploy_scorer.sh         # reuse the last image (model or config change)
#   SCORER_ACCEL=cpu bash src/deployment/cloudrun/deploy_scorer.sh     # no GPU: 8 vCPU, a few seconds per image
#                                                                      # (while the project has no Cloud Run GPU quota)
#
# The model is read from the bucket, mounted at /gcs: /gcs/models/scorer/<MODEL_ID>/ (STORAGE.md).
# The service is private: only the dishmatch-api service account can call it.
set -euo pipefail
cd "$(dirname "$0")/../../.."
. src/deployment/cloudrun/env.sh

if [ -z "${MODEL_ID:-}" ]; then
  MODEL_ID="$(gcloud storage cat "gs://$BUCKET/models/scorer/latest.json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["model_id"])')"
fi
gcloud storage ls "gs://$BUCKET/models/scorer/$MODEL_ID/model_card.json" >/dev/null \
  || { echo "gs://$BUCKET/models/scorer/$MODEL_ID/ is not a finished model folder (no model_card.json)" >&2; exit 1; }

if [ -z "${SKIP_BUILD:-}" ]; then
  TAG="$(git_tag src/model-server/scorer)"
  echo "== building scorer:$TAG"
  build_image src/model-server/scorer Dockerfile scorer "$TAG"
else
  TAG=latest
fi

case "${SCORER_ACCEL:-gpu}" in
  cpu) ACCEL=(--cpu 8 --memory 16Gi --no-cpu-throttling --concurrency 2) ;;
  *)   ACCEL=("${GPU_FLAGS[@]}" --cpu 4 --memory 16Gi --concurrency 8) ;;
esac

echo "== deploying $SVC_SCORER in $GPU_REGION with $MODEL_ID (${SCORER_ACCEL:-gpu})"
gcloud run deploy "$SVC_SCORER" --project "$PROJECT" --region "$GPU_REGION" --image "$REPO/scorer:$TAG" \
  --service-account "$SA_MODELS" --no-allow-unauthenticated \
  "${ACCEL[@]}" \
  --min-instances "${MIN_INSTANCES:-0}" --max-instances 1 --timeout 120 --port 8000 \
  "${MODELS_VOLUME[@]}" \
  --set-env-vars "SCORER_MODEL_DIR=/gcs/models/scorer/$MODEL_ID" \
  --set-secrets "MODEL_API_KEY=$SECRET:latest" \
  --startup-probe "tcpSocket.port=8000,periodSeconds=10,failureThreshold=60,timeoutSeconds=10" \
  --labels "app=dishmatch,component=scorer" --quiet
allow_invoker "$SVC_SCORER" "$SA_API" "$GPU_REGION"

URL="$(service_url "$SVC_SCORER" "$GPU_REGION")"
echo "== $URL"
curl -s -m 600 -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$URL/health"; echo
