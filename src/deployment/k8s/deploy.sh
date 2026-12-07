#!/usr/bin/env bash
# Deploy the app (web + api) to the GKE cluster. CD runs this on every merge to main
# (.github/workflows/cd.yml); it also works from a laptop after `setup_gke.sh`.
#
#   bash src/deployment/k8s/deploy.sh                    # build + push both images, apply, wait, smoke test
#   SKIP_BUILD=1 TAG=<sha> bash src/deployment/k8s/deploy.sh   # redeploy images that are already pushed
#   BUILDER=docker bash src/deployment/k8s/deploy.sh     # build with local Docker instead of Cloud Build (CI)
#   DRY_RUN=1 bash src/deployment/k8s/deploy.sh          # only render the manifests (no cluster, no build)
#
# The GPU model services (scorer, reader) stay on Cloud Run (deploy_scorer.sh / deploy_reader.sh): they
# scale to zero, which a GKE GPU node pool cannot match on this budget. The api pods call them with an
# identity token for the dishmatch-api service account, obtained through Workload Identity.
set -euo pipefail
cd "$(dirname "$0")/../../.."
. src/deployment/cloudrun/env.sh

CLUSTER="${GKE_CLUSTER:-dishmatch}"
GKE_REGION="${GKE_REGION:-$REGION}"
NS=dishmatch
K8S=src/deployment/k8s
OVERLAY="$K8S/.overlay"                                    # generated per deploy, git-ignored
TAG="${TAG:-$(git_tag src/api-service src/dishmatch-core src/frontend-app)}"

# --- 1. images --------------------------------------------------------------------------------------
if [ -z "${SKIP_BUILD:-}" ] && [ -z "${DRY_RUN:-}" ]; then
  if [ "${BUILDER:-cloudbuild}" = docker ]; then
    gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet >/dev/null
    echo "== docker build api:$TAG and web:$TAG"
    docker build -t "$REPO/api:$TAG" -f src/api-service/Dockerfile src
    docker build -t "$REPO/web:$TAG" src/frontend-app
    docker push -q "$REPO/api:$TAG"
    docker push -q "$REPO/web:$TAG"
  else
    echo "== Cloud Build api:$TAG and web:$TAG"
    build_image src api-service/Dockerfile api "$TAG"
    build_image src/frontend-app Dockerfile web "$TAG"
  fi
fi

# --- 2. per-deploy values: model service URLs, image tags, service account ---------------------------
if [ -z "${DRY_RUN:-}" ]; then
  SCORER_URL="${SCORER_URL:-$(service_url "$SVC_SCORER" "$GPU_REGION")}"
  READER_URL="${READER_URL:-$(service_url "$SVC_READER" "$GPU_REGION")}"
fi
# Without a reader the API still serves /api/match/text and reports the reader as down in /health.
SCORER_URL="${SCORER_URL:-http://127.0.0.1:9}"
READER_URL="${READER_URL:-http://127.0.0.1:9}"

rm -rf "$OVERLAY" && mkdir -p "$OVERLAY"
cat > "$OVERLAY/api.env" <<EOF
MODEL_BACKEND=remote
DECISION_MODEL=siglip
SCORER_TEXT=name+desc
MODEL_AUTH=id-token
VLLM_URL=${READER_URL}/v1
VLLM_MODEL=qwen3.5-9b
SCORER_URL=${SCORER_URL}
READ_TIMEOUT_S=600
DECIDE_TIMEOUT_S=300
ALLOWED_ORIGINS=*
LOG_FORMAT=json
EOF
cat > "$OVERLAY/kustomization.yaml" <<EOF
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
resources: [../base]
images:
  - {name: api, newName: ${REPO}/api, newTag: "${TAG}"}
  - {name: web, newName: ${REPO}/web, newTag: "${TAG}"}
configMapGenerator:
  - name: api-config
    namespace: ${NS}
    envs: [api.env]
commonAnnotations:
  dishmatch/git-sha: "${TAG}"
patches:
  - target: {kind: ServiceAccount, name: dishmatch-api}
    patch: |-
      - op: replace
        path: /metadata/annotations/iam.gke.io~1gcp-service-account
        value: ${SA_API}
EOF

if [ -n "${DRY_RUN:-}" ]; then
  kubectl kustomize "$OVERLAY"
  exit 0
fi

# --- 3. apply and wait --------------------------------------------------------------------------------
if [ -z "${SKIP_CREDENTIALS:-}" ]; then
  gcloud container clusters get-credentials "$CLUSTER" --region "$GKE_REGION" --project "$PROJECT" --quiet
fi
kubectl get secret model-api-key -n "$NS" >/dev/null 2>&1 \
  || { echo "secret $NS/model-api-key is missing: run src/deployment/k8s/setup_gke.sh first" >&2; exit 1; }

echo "== applying $TAG to $CLUSTER/$NS"
kubectl apply -k "$OVERLAY"
kubectl -n "$NS" rollout status deploy/api --timeout=10m
kubectl -n "$NS" rollout status deploy/web --timeout=5m
kubectl -n "$NS" get deploy,hpa,pods -o wide

# --- 4. smoke test through the public load balancer -----------------------------------------------------
IP="$(gcloud compute addresses describe dishmatch-ip --global --project "$PROJECT" --format 'value(address)' 2>/dev/null || true)"
if [ -z "$IP" ]; then
  echo "!! no static IP dishmatch-ip: skipping the public smoke test" >&2
  exit 0
fi
echo "== public URL: http://$IP"
# A new load balancer needs several minutes: while its configuration spreads over Google's edge, some
# requests still get Google's own 404 page. Wait until both the frontend and the API answer 5 times in a row.
ok=0
for i in $(seq 1 90); do
  if curl -fsS -m 10 "http://$IP/" >/dev/null 2>&1 && curl -fsS -m 10 "http://$IP/api/version" >/dev/null 2>&1; then
    ok=$((ok + 1)); [ "$ok" -ge 5 ] && break
  else
    ok=0
  fi
  [ "$i" = 90 ] && { echo "load balancer at $IP did not answer steadily within 15 minutes" >&2; exit 1; }
  sleep 10
done
curl -fsS -m 10 "http://$IP/api/version"; echo
curl -fsS -m 10 "http://$IP/" | grep -qi '<div id="root"' && echo "frontend OK"
echo "PUBLIC_URL=http://$IP" >> "${GITHUB_OUTPUT:-/dev/null}"
