#!/usr/bin/env bash
# Train or evaluate on a local NVIDIA GPU with the same image and presets as the Vertex AI job.
#
#   bash src/model-finetune/run_local.sh baseline       # zero-shot SigLIP 2 So400m on the full test set
#   bash src/model-finetune/run_local.sh lora           # LoRA on both towers (main run)
#   bash src/model-finetune/run_local.sh lora-text      # LoRA on the text tower only (ablation)
#   bash src/model-finetune/run_local.sh lora --epochs 1 --run-name lora-1ep   # extra flags override
#
# Outputs: data/finetune-runs/<run>/ (adapter/, scale_bias.json, metrics.json, model_card.json) and
# W&B logs in data/finetune-runs/wandb/ (offline unless WANDB_API_KEY is set; upload later with
# `wandb sync data/finetune-runs/wandb/offline-run-*`). An interrupted run resumes from its
# checkpoint when started again with the same --run-name.
#
# Tested on an 8 GB RTX 5070 Laptop GPU: So400m at batch 32 uses 5.3 GB and runs at ~12 images/s
# (2 epochs: ~3.5 h). Keep --num-workers at 4 or less there: more loader processes exhausted the
# 16 GB Docker Desktop VM (OOM kill at an evaluation step with 4 workers + prefetch 4;
# now prefetch 2 and at most 2 evaluation workers).
set -euo pipefail
cd "$(dirname "$0")/../.."
PRESET="${1:?usage: run_local.sh baseline|lora|lora-text|custom [train args...]}"
shift || true
case "$PRESET" in
  baseline)  ARGS=(--lora-target none) ;;
  lora)      ARGS=(--lora-target both --lora-r 16 --lora-alpha 32) ;;
  lora-text) ARGS=(--lora-target text --lora-r 16 --lora-alpha 32) ;;
  custom)    ARGS=() ;;
  *) echo "unknown preset $PRESET" >&2; exit 2 ;;
esac
RUN="${RUN_NAME:-${PRESET}-local}"
GIT_SHA="$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
[ -n "$(git status --porcelain -- src/model-finetune src/dishmatch-core 2>/dev/null)" ] && GIT_SHA="${GIT_SHA}-dirty"
docker compose -f docker-compose.pipeline.yml --profile finetune build --build-arg "GIT_SHA=${GIT_SHA}" model-finetune
MSYS_NO_PATHCONV=1 docker compose -f docker-compose.pipeline.yml --profile finetune run --rm model-finetune \
  "${ARGS[@]}" --run-name "$RUN" --data-dir "/data/finetune/${FT_DATA_VERSION:-v1}" \
  --output-dir "/data/finetune-runs/$RUN" --num-workers "${NUM_WORKERS:-4}" \
  --wandb-mode "${WANDB_MODE:-offline}" --tags "local,data-${FT_DATA_VERSION:-v1},${PRESET}" "$@"
