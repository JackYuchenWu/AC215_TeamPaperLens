#!/usr/bin/env bash
# Export one trained variant to gs://<bucket>/models/scorer/<model_id>/ as a Vertex AI custom job (CPU).
# The pipeline does this automatically (export-scorer step); use this for runs trained outside it.
#
#   bash src/model-finetune/vertex/export_scorer.sh gs://ac215-513523-dishmatch/finetune-runs/all-vertex-v3/model/lora
#
# The baseline is taken from the sibling folder <run>/model/baseline. See finetune/export.py and STORAGE.md.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../../.."
[ -f .env ] && set -a && . ./.env && set +a
SRC="${1:?usage: export_scorer.sh gs://<bucket>/finetune-runs/<run>/model/<variant>}"; SRC="${SRC%/}"
PROJECT="${VERTEX_PROJECT:-${GCP_PROJECT:-ac215-513523}}"; REGION="${VERTEX_REGION:-us-central1}"
BUCKET="${GCS_BUCKET:-${PROJECT}-dishmatch}"
IMAGE="${IMAGE:-$(cat "$HERE/.last_image" 2>/dev/null || echo "${REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO:-dishmatch}/model-finetune:latest")}"
NAME="export-$(basename "$(dirname "$(dirname "$SRC")")")-$(basename "$SRC")-$(date -u +%H%M%S)"
SPEC="$(mktemp)"
cat > "$SPEC" <<EOF
workerPoolSpecs:
  - machineSpec:
      machineType: n1-standard-8
    replicaCount: 1
    containerSpec:
      imageUri: ${IMAGE}
      command: ["python", "-m", "finetune.export"]
      args: ["--source", "${SRC}", "--baseline", "$(dirname "$SRC")/baseline",
             "--models-root", "gs://${BUCKET}/models/scorer"]
      env:
        - {name: HF_HOME, value: /tmp/huggingface}
EOF
gcloud ai custom-jobs create --project "$PROJECT" --region "$REGION" --display-name "dishmatch-${NAME}" \
  --labels app=dishmatch,step=export --config "$SPEC"
rm -f "$SPEC"
