#!/usr/bin/env bash
# Monitoring for the Cloud Run deployment: an e-mail notification channel, two alert policies
# (server errors, slow matches), an uptime check on the public app and an alert when it fails.
# Safe to re-run: existing channels, policies and checks are reused.
#
#   ALERT_EMAIL=someone@example.com bash src/deployment/cloudrun/monitoring/create.sh
#
# The uptime check calls /api/version, not /health: /health asks the model services and would wake
# them from zero every few minutes. /api/version proves the web and api containers are serving.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
. src/deployment/cloudrun/env.sh
export CLOUDSDK_CORE_DISABLE_PROMPTS=1
EMAIL="${ALERT_EMAIL:?set ALERT_EMAIL to the address that receives the alerts}"
DIR=src/deployment/cloudrun/monitoring

echo "== notification channel ($EMAIL)"
CHANNEL="$(gcloud beta monitoring channels list --project "$PROJECT" --format='value(name,labels.email_address)' 2>/dev/null \
           | awk -F'\t' -v e="$EMAIL" '$2 == e {print $1; exit}')"
[ -n "$CHANNEL" ] || CHANNEL="$(gcloud beta monitoring channels create --project "$PROJECT" --display-name "dishmatch alerts" \
                                 --type email --channel-labels "email_address=$EMAIL" --format='value(name)')"
echo "   $CHANNEL"

echo "== uptime check on $SVC_APP"
HOST="$(service_url "$SVC_APP" | sed 's|https://||')"
[ -n "$HOST" ] || { echo "deploy the app first (deploy_app.sh)" >&2; exit 1; }
CHECK="$(gcloud monitoring uptime list-configs --project "$PROJECT" --format='value(name,displayName)' 2>/dev/null \
         | awk -F'\t' '$2 == "dishmatch app" {print $1; exit}')"
[ -n "$CHECK" ] || CHECK="$(gcloud monitoring uptime create "dishmatch app" --project "$PROJECT" --resource-type uptime-url \
                            --resource-labels "host=$HOST,project_id=$PROJECT" --protocol https --port 443 --path /api/version \
                            --period 5 --timeout 30 --status-codes 200 --format='value(name)')"
CHECK_ID="${CHECK##*/}"
echo "   $CHECK ($HOST/api/version every 5 min)"

policy() {   # policy <file> : create or update the alert policy in <file>, attached to the channel
  local file="$1" name existing
  name="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["displayName"])' "$file")"
  existing="$(gcloud alpha monitoring policies list --project "$PROJECT" --format='value(name,displayName)' 2>/dev/null \
              | awk -F'\t' -v n="$name" '$2 == n {print $1; exit}')"
  if [ -n "$existing" ]; then
    gcloud alpha monitoring policies update "$existing" --project "$PROJECT" --policy-from-file "$file" --quiet >/dev/null
    gcloud alpha monitoring policies update "$existing" --project "$PROJECT" --set-notification-channels "$CHANNEL" --quiet >/dev/null
    echo "   updated: $name"
  else
    gcloud alpha monitoring policies create --project "$PROJECT" --policy-from-file "$file" --notification-channels "$CHANNEL" --quiet >/dev/null
    echo "   created: $name"
  fi
}

echo "== alert policies"
policy "$DIR/alert-5xx.json"
policy "$DIR/alert-latency.json"
sed "s/CHECK_ID/$CHECK_ID/g" "$DIR/alert-uptime.json" > /tmp/dishmatch-alert-uptime.json
policy /tmp/dishmatch-alert-uptime.json
rm -f /tmp/dishmatch-alert-uptime.json

echo "== dashboard"
DASH="$(gcloud monitoring dashboards list --project "$PROJECT" --format='value(name,displayName)' 2>/dev/null \
        | awk -F'\t' '$2 == "dishmatch (Cloud Run)" {print $1; exit}')"
if [ -n "$DASH" ]; then
  echo "   exists: $DASH (delete it in the console to recreate from dashboard.json)"
else
  DASH="$(gcloud monitoring dashboards create --project "$PROJECT" --config-from-file "$DIR/dashboard.json" --format='value(name)')"
  echo "   created: $DASH"
fi
echo "done:"
echo "   alerts    https://console.cloud.google.com/monitoring/alerting?project=$PROJECT"
echo "   dashboard https://console.cloud.google.com/monitoring/dashboards/builder/${DASH##*/}?project=$PROJECT"
