#!/usr/bin/env bash
# Deploy the app to Cloud Run: one public service, "dishmatch", with two containers.
#   web  nginx serving the built frontend; /api/*, /health, /docs and /openapi.json go to the api container
#   api  the FastAPI backend (src/api-service), which calls the private scorer and reader services
# Run from the laptop, after deploy_scorer.sh and deploy_reader.sh.
#
#   bash src/deployment/cloudrun/deploy_app.sh                 # build both images, deploy, smoke test
#   SKIP_BUILD=1 bash src/deployment/cloudrun/deploy_app.sh    # redeploy the last images (config change)
set -euo pipefail
cd "$(dirname "$0")/../../.."
. src/deployment/cloudrun/env.sh

SCORER_URL="$(service_url "$SVC_SCORER" "$GPU_REGION")"; READER_URL="${READER_URL:-$(service_url "$SVC_READER" "$GPU_REGION")}"
[ -n "$SCORER_URL" ] || { echo "deploy the scorer first (deploy_scorer.sh)" >&2; exit 1; }
if [ -z "$READER_URL" ]; then
  # no reader service yet (e.g. waiting for Cloud Run GPU quota): the app serves /api/match/text and
  # reports the reader as down in /health; /api/match answers 503 until the reader is deployed
  echo "!! no $SVC_READER service: deploying without a menu reader" >&2
  READER_URL="http://127.0.0.1:9"
fi

if [ -z "${SKIP_BUILD:-}" ]; then
  TAG="$(git_tag src/api-service src/dishmatch-core src/frontend-app)"
  echo "== building api:$TAG (src, api-service/Dockerfile)"
  build_image src api-service/Dockerfile api "$TAG"
  echo "== building web:$TAG (src/frontend-app)"
  build_image src/frontend-app Dockerfile web "$TAG"
else
  TAG=latest
fi

echo "== deploying $SVC_APP"
# service-level flags first; everything after a --container applies to that container
gcloud run deploy "$SVC_APP" --project "$PROJECT" --region "$REGION" --quiet \
  --service-account "$SA_API" --allow-unauthenticated \
  --min-instances "${MIN_INSTANCES:-0}" --max-instances 3 --concurrency 8 --timeout 600 \
  --labels "app=dishmatch,component=app" \
  --container web --image "$REPO/web:$TAG" --port 80 --cpu 1 --memory 256Mi \
    --set-env-vars "API_UPSTREAM=http://127.0.0.1:8000,DNS_RESOLVER=127.0.0.1" --depends-on api \
  --container api --image "$REPO/api:$TAG" --cpu 1 --memory 1Gi \
    --set-env-vars "^@^MODEL_BACKEND=remote@DECISION_MODEL=siglip@SCORER_TEXT=name+desc@MODEL_AUTH=id-token@VLLM_URL=${READER_URL}/v1@VLLM_MODEL=qwen3.5-9b@SCORER_URL=${SCORER_URL}@READ_TIMEOUT_S=600@DECIDE_TIMEOUT_S=300@ALLOWED_ORIGINS=*@LOG_FORMAT=json" \
    --set-secrets "MODEL_API_KEY=$SECRET:latest" \
    --startup-probe "tcpSocket.port=8000,periodSeconds=5,failureThreshold=24,timeoutSeconds=5"

URL="$(service_url "$SVC_APP")"
echo "== $URL"
curl -s -m 30 "$URL/health"; echo
curl -s -m 30 "$URL/api/version" | head -c 400; echo
