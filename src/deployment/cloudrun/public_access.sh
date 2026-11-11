#!/usr/bin/env bash
# Stop and start the deployed app without touching the services.
#
#   bash src/deployment/cloudrun/public_access.sh off     # make cloudrun-stop
#   bash src/deployment/cloudrun/public_access.sh on      # make cloudrun-start
#
# Every service scales to zero on its own, so "stopping" means making sure nothing can wake the
# GPU models: `off` removes public access from the app (every request gets 403 before an instance
# starts; the model services are private already) and pauses the "app unreachable" alert so the
# uptime check does not e-mail about the closed door. `on` reverses both. Running instances drain
# by themselves within about 15 minutes of their last request.
set -euo pipefail
cd "$(dirname "$0")/../../.."
. src/deployment/cloudrun/env.sh
export CLOUDSDK_CORE_DISABLE_PROMPTS=1
MODE="${1:?usage: public_access.sh off|on}"

policy_id() {
  gcloud alpha monitoring policies list --project "$PROJECT" --format='value(name,displayName)' 2>/dev/null \
    | awk -F'\t' '$2 == "dishmatch: app unreachable" {print $1; exit}'
}

case "$MODE" in
  off)
    echo "== $SVC_APP: removing public access"
    gcloud run services remove-iam-policy-binding "$SVC_APP" --project "$PROJECT" --region "$REGION" \
      --member allUsers --role roles/run.invoker --quiet >/dev/null 2>&1 || echo "   (was not public)"
    P="$(policy_id)"; [ -z "$P" ] || { gcloud alpha monitoring policies update "$P" --project "$PROJECT" --no-enabled --quiet >/dev/null; echo "== alert 'app unreachable' paused"; }
    ;;
  on)
    echo "== $SVC_APP: restoring public access"
    gcloud run services add-iam-policy-binding "$SVC_APP" --project "$PROJECT" --region "$REGION" \
      --member allUsers --role roles/run.invoker --quiet >/dev/null
    P="$(policy_id)"; [ -z "$P" ] || { gcloud alpha monitoring policies update "$P" --project "$PROJECT" --enabled --quiet >/dev/null; echo "== alert 'app unreachable' enabled"; }
    ;;
  *) echo "usage: public_access.sh off|on" >&2; exit 1 ;;
esac

URL="$(service_url "$SVC_APP")"
echo "== $URL/health -> HTTP $(curl -s -m 30 -o /dev/null -w '%{http_code}' "$URL/health")   (403 = stopped, 200 = running)"
echo "== services (all scale to zero when idle; running instances drain within about 15 minutes):"
for pair in "$SVC_APP:$REGION" "$SVC_SCORER:$GPU_REGION" "$SVC_READER:$GPU_REGION"; do
  s="${pair%%:*}"; r="${pair#*:}"
  printf "   %-18s %-12s %s\n" "$s" "$r" "$(gcloud run services describe "$s" --project "$PROJECT" --region "$r" --format='value(status.latestReadyRevisionName)' 2>/dev/null)"
done
