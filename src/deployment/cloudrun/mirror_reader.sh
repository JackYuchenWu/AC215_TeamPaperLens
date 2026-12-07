#!/usr/bin/env bash
# Keep a copy of the reader's weights in a bucket in the GPU region. vLLM streams them several times
# faster from the same region than across regions, which cuts the reader's cold start. The main
# bucket (STORAGE.md) stays the source of truth; rerun this after staging a new reader revision.
#
#   bash src/deployment/cloudrun/mirror_reader.sh     # creates gs://<bucket>-<gpu region> if missing, then rsyncs models/reader/
set -euo pipefail
cd "$(dirname "$0")/../../.."
. src/deployment/cloudrun/env.sh

echo "== bucket gs://$READER_BUCKET ($GPU_REGION)"
gcloud storage buckets describe "gs://$READER_BUCKET" --project "$PROJECT" >/dev/null 2>&1 \
  || gcloud storage buckets create "gs://$READER_BUCKET" --project "$PROJECT" --location "$GPU_REGION" \
       --uniform-bucket-level-access --public-access-prevention
for role in roles/storage.objectViewer roles/storage.legacyBucketReader; do
  gcloud storage buckets add-iam-policy-binding "gs://$READER_BUCKET" --member "serviceAccount:$SA_MODELS" --role "$role" >/dev/null
done
echo "== copying models/reader/ (server side, a few minutes for 19 GB)"
gcloud storage rsync -r "gs://$BUCKET/models/reader" "gs://$READER_BUCKET/models/reader" 2>&1 | grep -v -E '^\s*$|^\.+$' | tail -3
gcloud storage du -s "gs://$READER_BUCKET/models/reader"
