#!/usr/bin/env bash
# Upload offline W&B runs (local runs, or Vertex runs downloaded from the bucket) to wandb.ai.
#
#   bash src/model-finetune/sync_wandb.sh data/finetune-runs/all-vertex-v3
#
# Needs WANDB_API_KEY in .env (https://wandb.ai/authorize). Uses the training image, which already
# has wandb installed, so nothing is installed on this machine. Project: $WANDB_PROJECT
# (default dishmatch-siglip); entity: $WANDB_ENTITY or the key's default.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] && set -a && . ./.env && set +a
ROOT="${1:?usage: sync_wandb.sh <folder with run outputs>}"
[ -n "${WANDB_API_KEY:-}" ] || { echo "WANDB_API_KEY is not set in .env" >&2; exit 1; }
mapfile -t RUNS < <(find "$ROOT" -type d -name 'offline-run-*' | sort)
[ "${#RUNS[@]}" -gt 0 ] || { echo "no offline-run-* folders under $ROOT" >&2; exit 1; }
IMAGE="${SYNC_IMAGE:-dishmatch-model-finetune}"
docker image inspect "$IMAGE" >/dev/null 2>&1 || IMAGE="$(cat src/model-finetune/vertex/.last_image)"
ABS="$(cd "$ROOT" && pwd -W 2>/dev/null || pwd)"
REL=(); for r in "${RUNS[@]}"; do REL+=("/runs/${r#"$ROOT"/}"); done
echo "syncing ${#RUNS[@]} runs to W&B project ${WANDB_PROJECT:-dishmatch-siglip}"
tmp="$(mktemp)"; trap 'rm -f "$tmp"' EXIT
printf 'WANDB_API_KEY=%s\n' "$WANDB_API_KEY" > "$tmp"
ENVF="$tmp"; command -v cygpath >/dev/null && ENVF="$(cygpath -w "$tmp")"
MSYS_NO_PATHCONV=1 docker run --rm --env-file "$ENVF" -v "$ABS:/runs" --entrypoint wandb "$IMAGE" \
  sync --project "${WANDB_PROJECT:-dishmatch-siglip}" ${WANDB_ENTITY:+--entity "$WANDB_ENTITY"} "${REL[@]}"
