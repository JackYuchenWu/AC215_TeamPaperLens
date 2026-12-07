# Shared settings for the Cloud Run deploy scripts. Sourced, not run: `. src/deployment/cloudrun/env.sh`
# Everything lives in one project and one region, next to the bucket (STORAGE.md).
[ -f .env ] && set -a && . ./.env && set +a
PROJECT="${GCP_PROJECT:-ac215-513523}"
REGION="${CLOUDRUN_REGION:-us-central1}"          # the app, Cloud Build and Artifact Registry: next to the bucket
GPU_REGION="${CLOUDRUN_GPU_REGION:-us-east4}"     # scorer and reader: where Cloud Run L4 quota was granted (us-central1 refused it)
BUCKET="${GCS_BUCKET:-ac215-513523-dishmatch}"
READER_BUCKET="${READER_BUCKET:-${BUCKET}-${GPU_REGION}}"   # copy of models/reader/ next to the GPU (mirror_reader.sh); optional
REPO="${REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO:-dishmatch}"       # our images
DOCKERHUB="${REGION}-docker.pkg.dev/${PROJECT}/dockerhub"               # Docker Hub mirror (vLLM image)
SA_MODELS="dishmatch-models@${PROJECT}.iam.gserviceaccount.com"        # scorer + reader: reads the bucket
SA_API="dishmatch-api@${PROJECT}.iam.gserviceaccount.com"              # app (web + api): calls the model services
SECRET="model-api-key"                                                 # Secret Manager: MODEL_API_KEY
SVC_SCORER="dishmatch-scorer"; SVC_READER="dishmatch-reader"; SVC_APP="dishmatch"

# One L4 per instance. GPU services bill per instance (no CPU throttling) and scale to zero.
# GPU_ZONAL_REDUNDANCY=off needs the "GPUs without zonal redundancy" quota, which is cheaper but
# granted separately; "on" uses the default GPU quota (g.co/cloudrun/gpu-quota).
case "${GPU_ZONAL_REDUNDANCY:-off}" in
  off) GPU_FLAGS=(--gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy --no-cpu-throttling) ;;
  *)   GPU_FLAGS=(--gpu 1 --gpu-type nvidia-l4 --gpu-zonal-redundancy --no-cpu-throttling) ;;
esac
# The bucket mounted read-only at /gcs: models are read from /gcs/models/... (STORAGE.md)
MODELS_VOLUME=(--add-volume "name=models,type=cloud-storage,bucket=${BUCKET},readonly=true"
               --add-volume-mount "volume=models,mount-path=/gcs")

# git_tag <paths...>: the commit, with -dirty when those paths have uncommitted changes
git_tag() { local sha; sha="$(git rev-parse --short=12 HEAD)"; [ -z "$(git status --porcelain -- "$@")" ] || sha="${sha}-dirty"; echo "$sha"; }

# build_image <context dir> <dockerfile, relative to the context> <image name> <tag>
# Cloud Build (amd64, BuildKit); pushes <REPO>/<name>:<tag> and :latest. Takes 3-12 minutes.
# The source goes to our own bucket: with the default gs://<project>_cloudbuild, gcloud first lists the
# project's buckets to prove it owns that one, which the CI deployer account is not allowed to do.
build_image() {
  gcloud builds submit "$1" --project "$PROJECT" --region "$REGION" --quiet \
    --gcs-source-staging-dir "gs://${BUCKET}/cloudbuild-source" \
    --config src/deployment/cloudrun/cloudbuild-image.yaml \
    --substitutions "_IMAGE=${REPO}/$3,_DOCKERFILE=$2,_TAG=$4" 2>&1 | grep -E 'ERROR|FAILURE|SUCCESS|STATUS|^Step' | tail -5
}

# service_url <service> [region]: its https URL, or nothing when it does not exist (never a failing status: callers run with set -e)
service_url() { gcloud run services describe "$1" --project "$PROJECT" --region "${2:-$REGION}" --format 'value(status.url)' 2>/dev/null || true; }

# allow_invoker <service> <service account> [region]: only that account may call the (private) service
allow_invoker() {
  gcloud run services add-iam-policy-binding "$1" --project "$PROJECT" --region "${3:-$REGION}" \
    --member "serviceAccount:$2" --role roles/run.invoker --quiet >/dev/null
}
