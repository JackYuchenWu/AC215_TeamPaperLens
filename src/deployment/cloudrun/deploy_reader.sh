#!/usr/bin/env bash
# Deploy the menu reader (vLLM serving Qwen3.5-9B, FP8) to Cloud Run on one L4. Run from the laptop.
#
#   bash src/deployment/cloudrun/deploy_reader.sh
#
# No image is built: Cloud Run pulls vllm/vllm-openai through the Docker Hub mirror in Artifact
# Registry. The weights are read from the bucket, mounted at /gcs:
# /gcs/models/reader/<READER_NAME>/<READER_REV>/ (STORAGE.md; staged by cloudbuild-stage-reader.yaml).
# The service is private: only the dishmatch-api service account can call it. Loading 19 GB from
# the bucket takes minutes, so the startup probe allows up to 25.
set -euo pipefail
cd "$(dirname "$0")/../../.."
. src/deployment/cloudrun/env.sh

VLLM_IMAGE="${VLLM_IMAGE:-$DOCKERHUB/vllm/vllm-openai:v0.33.0}"
READER_NAME="${READER_NAME:-qwen3.5-9b}"
READER_REV="${READER_REV:-c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
MODEL_DIR="/gcs/models/reader/$READER_NAME/$READER_REV"
gcloud storage ls "gs://$BUCKET/models/reader/$READER_NAME/$READER_REV/model_card.json" >/dev/null \
  || { echo "gs://$BUCKET/models/reader/$READER_NAME/$READER_REV/ is not staged yet (no model_card.json)" >&2; exit 1; }
# the same folder in the GPU region's mirror bucket (mirror_reader.sh), when it exists: same-region streaming is much faster
SRC_BUCKET="$BUCKET"
if gcloud storage ls "gs://$READER_BUCKET/models/reader/$READER_NAME/$READER_REV/model_card.json" >/dev/null 2>&1; then
  SRC_BUCKET="$READER_BUCKET"; echo "== weights from the $GPU_REGION mirror gs://$READER_BUCKET"
fi

# How vLLM gets the 19 GB of weights (READER_LOAD):
#   streamer (default)  --load-format runai_streamer straight from gs://: parallel chunks into the GPU, no mount
#   mount               the bucket mounted at /gcs with an in-memory file cache, so gcsfuse prefetches each
#                       file with parallel downloads (plain page reads through the mount take far too long);
#                       the cache counts toward the 32 GiB memory limit, hence --swap-space 0 for vLLM
case "${READER_LOAD:-streamer}" in
  streamer)
    MODEL_SRC="gs://$SRC_BUCKET/models/reader/$READER_NAME/$READER_REV"
    LOAD="--load-format|runai_streamer|--model-loader-extra-config|{\"concurrency\": 16}|"
    # a deploy keeps the previous revision's volumes unless told otherwise: drop a mount-mode leftover
    VOLUME_FLAGS=(--clear-volumes --clear-volume-mounts)
    SWAP="" ;;
  mount)
    MODEL_SRC="$MODEL_DIR"
    LOAD=""
    VOLUME_FLAGS=(--add-volume "name=gcs-cache,type=in-memory,size-limit=22Gi"
                  --add-volume "name=models,type=cloud-storage,bucket=${SRC_BUCKET},readonly=true,mount-options=cache-dir=cr-volume:gcs-cache;file-cache-enable-parallel-downloads=true;file-cache-cache-file-for-range-read=true"
                  --add-volume-mount "volume=models,mount-path=/gcs")
    SWAP="--swap-space|0|" ;;
  *) echo "READER_LOAD must be streamer or mount" >&2; exit 1 ;;
esac

# Same vLLM settings as the former VM, with the whole L4 for this model (no GPU sharing).
ARGS="^|^--model|$MODEL_SRC|${LOAD}--served-model-name|$READER_NAME|--dtype|bfloat16|--quantization|fp8"
ARGS+="|--structured-outputs-config|{\"backend\": \"xgrammar\", \"disable_any_whitespace\": true}"
ARGS+="|--speculative-config|{\"method\": \"ngram\", \"num_speculative_tokens\": 5, \"prompt_lookup_max\": 4, \"prompt_lookup_min\": 2}"
ARGS+="|--max-model-len|16384|--max-num-seqs|4|--gpu-memory-utilization|0.90|${SWAP}--limit-mm-per-prompt|{\"image\": 1}"

echo "== deploying $SVC_READER in $GPU_REGION ($VLLM_IMAGE, $MODEL_DIR)"
gcloud run deploy "$SVC_READER" --project "$PROJECT" --region "$GPU_REGION" --image "$VLLM_IMAGE" \
  --service-account "$SA_MODELS" --no-allow-unauthenticated \
  "${GPU_FLAGS[@]}" --cpu 8 --memory 32Gi \
  --min-instances "${MIN_INSTANCES:-0}" --max-instances 1 --concurrency 4 --timeout 600 --port 8000 \
  "${VOLUME_FLAGS[@]}" \
  --set-env-vars "HF_HUB_OFFLINE=1" \
  --set-secrets "VLLM_API_KEY=$SECRET:latest" \
  --args "$ARGS" \
  --startup-probe "httpGet.path=/health,httpGet.port=8000,periodSeconds=10,failureThreshold=150,timeoutSeconds=10" \
  --labels "app=dishmatch,component=reader" --quiet
allow_invoker "$SVC_READER" "$SA_API" "$GPU_REGION"

URL="$(service_url "$SVC_READER" "$GPU_REGION")"
echo "== $URL"
curl -s -m 1500 -o /dev/null -w "health HTTP %{http_code} in %{time_total}s\n" \
  -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$URL/health"
