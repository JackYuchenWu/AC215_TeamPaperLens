#!/usr/bin/env bash
# Submit a fine-tuning run as a Vertex AI custom job (serverless: one L4, billed per second, no VM).
#
#   bash src/model-finetune/vertex/submit.sh baseline     # zero-shot SigLIP 2 evaluation (reference row)
#   bash src/model-finetune/vertex/submit.sh lora         # LoRA on both towers, r=16 (main run)
#   bash src/model-finetune/vertex/submit.sh lora-text    # LoRA on the text tower only (ablation)
#   bash src/model-finetune/vertex/submit.sh custom --lora-target vision --lora-r 32 ...
#
# Extra arguments after the preset are passed to `python -m finetune.train` and override the preset.
# The job spec is written to vertex/jobs/<run>.yaml (kept for reproducibility) and printed.
# Environment: GCP_PROJECT, VERTEX_REGION, GCS_BUCKET, FT_DATA_VERSION, VERTEX_MACHINE_TYPE,
# VERTEX_ACCELERATOR, VERTEX_SPOT=true (Spot capacity, ~60% cheaper, may be preempted; the trainer
# resumes from its checkpoint), WANDB_PROJECT, WANDB_ENTITY, IMAGE (default: last build).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../../.."
[ -f .env ] && set -a && . ./.env && set +a

PRESET="${1:?usage: submit.sh baseline|lora|lora-text|custom [train args...]}"
shift || true
PROJECT="${GCP_PROJECT:-ac215-513523}"
REGION="${VERTEX_REGION:-us-central1}"
BUCKET="${GCS_BUCKET:-${PROJECT}-dishmatch}"
REPO="${AR_REPO:-dishmatch}"
DATA_VERSION="${FT_DATA_VERSION:-v1}"
MACHINE="${VERTEX_MACHINE_TYPE:-g2-standard-8}"
ACCEL="${VERTEX_ACCELERATOR:-NVIDIA_L4}"
SA="${VERTEX_SA:-${VERTEX_SA_NAME:-dishmatch-trainer}@${PROJECT}.iam.gserviceaccount.com}"
SECRET="projects/${PROJECT}/secrets/${WANDB_SECRET_NAME:-wandb-api-key}/versions/latest"
IMAGE="${IMAGE:-$(cat "$HERE/.last_image" 2>/dev/null || echo "${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/model-finetune:latest")}"

case "$PRESET" in
  baseline)  ARGS=(--lora-target none) ;;
  lora)      ARGS=(--lora-target both --lora-r 16 --lora-alpha 32) ;;
  lora-text) ARGS=(--lora-target text --lora-r 16 --lora-alpha 32) ;;
  custom)    ARGS=() ;;
  *) echo "unknown preset $PRESET" >&2; exit 2 ;;
esac
STAMP="$(date -u +%Y%m%d-%H%M%S)"
RUN="${RUN_NAME:-${PRESET}-${STAMP}}"
ARGS+=(--run-name "$RUN" --data-dir "gs://${BUCKET}/finetune/${DATA_VERSION}" --wandb-mode online
       --tags "vertex,data-${DATA_VERSION},${PRESET}" "$@")

mkdir -p "$HERE/jobs"
SPEC="$HERE/jobs/${RUN}.yaml"
{
  echo "# Vertex AI CustomJobSpec for run ${RUN} (submitted $(date -u +%FT%TZ) by vertex/submit.sh)"
  echo "workerPoolSpecs:"
  echo "  - machineSpec:"
  echo "      machineType: ${MACHINE}"
  echo "      acceleratorType: ${ACCEL}"
  echo "      acceleratorCount: 1"
  echo "    replicaCount: 1"
  echo "    diskSpec:"
  echo "      bootDiskType: pd-ssd"
  echo "      bootDiskSizeGb: 100"
  echo "    containerSpec:"
  echo "      imageUri: ${IMAGE}"
  echo "      args:"
  for a in "${ARGS[@]}"; do printf '        - "%s"\n' "${a//\"/\\\"}"; done
  echo "      env:"
  echo "        - {name: WANDB_PROJECT, value: \"${WANDB_PROJECT:-dishmatch-siglip}\"}"
  echo "        - {name: WANDB_ENTITY, value: \"${WANDB_ENTITY:-}\"}"
  echo "        - {name: WANDB_API_KEY_SECRET, value: \"${SECRET}\"}"
  echo "        - {name: HF_HOME, value: /tmp/huggingface}"
  echo "serviceAccount: ${SA}"
  echo "baseOutputDirectory:"
  echo "  outputUriPrefix: gs://${BUCKET}/finetune-runs/${RUN}"
  if [ "${VERTEX_SPOT:-false}" = "true" ]; then
    echo "scheduling:"
    echo "  strategy: SPOT"
  fi
} > "$SPEC"
cat "$SPEC"

gcloud ai custom-jobs create --project "$PROJECT" --region "$REGION" --display-name "dishmatch-${RUN}" \
  --labels "app=dishmatch,run=${RUN//[^a-z0-9-]/-}" --config "$SPEC"
cat <<EOF

Submitted ${RUN}. Outputs: gs://${BUCKET}/finetune-runs/${RUN}/model/ (adapter/, metrics.json, model_card.json)
  logs:  gcloud ai custom-jobs stream-logs <JOB_ID> --project ${PROJECT} --region ${REGION}
  list:  make vertex-jobs
EOF
