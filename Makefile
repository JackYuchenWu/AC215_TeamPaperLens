# Dish-to-Menu Matcher — developer entry points. Everything runs through docker compose or gcloud.
COMPOSE ?= docker compose
-include .env
GCP_PROJECT ?= ac215-513523
CLOUDRUN_REGION ?= us-central1

.PHONY: help env up down logs test test-backend test-frontend pipeline
.PHONY: lint lint-python lint-frontend test-unit test-integration test-system test-e2e coverage ci-local
.PHONY: finetune-data finetune-data-upload finetune-test finetune-smoke finetune-local vertex-setup vertex-image vertex-baseline vertex-lora vertex-lora-text vertex-jobs
.PHONY: cloudrun-setup cloudrun-stage-reader cloudrun-scorer cloudrun-reader cloudrun-mirror-reader cloudrun-app cloudrun-status cloudrun-smoke cloudrun-logs cloudrun-alerts cloudrun-stop cloudrun-start
.PHONY: pipeline-smoke pipeline-full pipeline-compile
.PHONY: test-services test-http k8s-setup k8s-deploy k8s-render k8s-status k8s-scale-demo

help:
	@echo "make env          copy .env.example to .env (if missing)"
	@echo "make up | down    start / stop frontend (:3000) + backend (:8000) with Docker Compose"
	@echo "make test         backend tests (in the api image) + frontend tests"
	@echo "--- CI checks, runnable locally (same commands as .github/workflows/ci.yml; see TESTING.md) ---"
	@echo "make lint         flake8 over src/ + ESLint, Prettier and tsc over the frontend"
	@echo "make test-unit | test-integration | test-system   one backend test layer"
	@echo "make test-e2e     browser tests (Playwright) against both containers, API on fake models"
	@echo "make test-services  tests of every other Python container (each fails under 70% coverage); needs uv"
	@echo "make test-http    HTTP tests against the running containers (API on fake models)"
	@echo "make coverage     backend coverage (fails under 70%) + frontend coverage"
	@echo "make ci-local     lint + coverage + docker compose build: what CI runs on every push"
	@echo "make pipeline     offline data pipeline (docker-compose.pipeline.yml)"
	@echo "--- Serverless deployment on Cloud Run (src/deployment/cloudrun, src/deployment/README.md) ---"
	@echo "make cloudrun-setup         one-time: APIs, service accounts, secret, Docker Hub mirror (project owner)"
	@echo "make cloudrun-stage-reader  copy the menu reader's weights from Hugging Face into the bucket (Cloud Build)"
	@echo "make cloudrun-scorer        build + deploy the SigLIP scorer on an L4 (model from models/scorer/latest.json)"
	@echo "make cloudrun-reader        deploy the vLLM menu reader on an L4 (weights streamed from the bucket)"
	@echo "make cloudrun-mirror-reader copy models/reader/ into a bucket in the GPU region (faster reader cold starts)"
	@echo "make cloudrun-app           build + deploy the public app (web + api), then smoke test"
	@echo "make cloudrun-status        services, URLs and revisions"
	@echo "make cloudrun-smoke         end-to-end match against the public URL"
	@echo "make cloudrun-logs          recent structured request / match log lines (Cloud Logging)"
	@echo "make cloudrun-alerts        create the alert policies, the uptime check and the dashboard (once)"
	@echo "make cloudrun-stop | cloudrun-start   close / reopen public access so nothing wakes the GPU models"
	@echo "--- Kubernetes on GKE (src/deployment/k8s/README.md) ---"
	@echo "make k8s-setup     one-time: Autopilot cluster, static IP, Workload Identity, GitHub OIDC (project owner)"
	@echo "make k8s-deploy    build + push web and api, roll out to GKE, smoke test (CD does this on every merge)"
	@echo "make k8s-render    print the manifests deploy.sh would apply"
	@echo "make k8s-status | k8s-scale-demo"
	@echo "--- Fine-tuning (SigLIP 2 + LoRA, src/model-finetune) ---"
	@echo "make finetune-data         build shards from ./Datasets -> data/finetune/\$$FT_DATA_VERSION"
	@echo "make finetune-data-upload  copy the shards to gs://\$$GCS_BUCKET/finetune/\$$FT_DATA_VERSION"
	@echo "make finetune-test         unit tests of both fine-tuning containers (CPU, no downloads)"
	@echo "make finetune-smoke        60 steps of SigLIP 2 base on the local GPU"
	@echo "make finetune-local PRESET=lora  train on this machine's GPU (baseline | lora | lora-text)"
	@echo "make vertex-setup          one-time GCP setup (bucket, registry, service account, W&B secret)"
	@echo "make vertex-image          build + push the training image (Cloud Build)"
	@echo "make vertex-baseline | vertex-lora | vertex-lora-text   submit a Vertex AI custom job"
	@echo "make vertex-jobs           list recent Vertex AI jobs"
	@echo "--- Vertex AI pipeline (src/ml-workflow) ---"
	@echo "make pipeline-smoke | pipeline-full | pipeline-compile"

env:
	@test -f .env || cp .env.example .env

up: env
	$(COMPOSE) up --build -d
	@echo "frontend: http://localhost:$${FRONTEND_PORT:-3000}   backend: http://localhost:$${API_PORT:-8000}/docs"

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f

test: test-backend test-frontend

# Backend tests run inside the api-service image (Python 3.12 + the dev dependency group), so the
# only local requirement is Docker. CI runs the same pytest commands with uv on the runner.
PYTEST_IN_IMAGE = MSYS_NO_PATHCONV=1 $(COMPOSE) run --rm --no-deps --entrypoint "" api-service 	python -m pytest /app/dishmatch-core/tests /app/api-service/tests

test-backend: env
	$(COMPOSE) build api-service
	$(PYTEST_IN_IMAGE) -q

test-unit test-integration test-system: env
	$(COMPOSE) build api-service
	$(PYTEST_IN_IMAGE) -q -m $(@:test-%=%)

test-frontend:
	cd src/frontend-app && npm ci --silent && npm test

# Browser end-to-end tests: both containers, with the API on fake models (docker-compose.e2e.yml),
# driven by Playwright. PW_CHANNEL=chrome uses the installed Google Chrome instead of downloading
# Playwright's own Chromium. The stack is stopped afterwards, whatever the result.
E2E_COMPOSE = $(COMPOSE) -f docker-compose.yml -f docker-compose.e2e.yml

test-e2e:
	$(E2E_COMPOSE) up -d --build
	cd src/frontend-app && npm ci --silent && { [ -n "$$PW_CHANNEL" ] || npx playwright install chromium; } && npx playwright test; \
	  status=$$?; cd ../.. && $(E2E_COMPOSE) down; exit $$status

# Every Python container except api-service, in its own uv environment, as the CI test-services job.
# The GPU containers pin torch to a CUDA index; UV_INDEX points that index at the CPU wheels.
SERVICES = src/model-server/scorer src/model-server/d1-server src/data-collector src/data-processor \
           src/model-training src/finetune-data src/model-finetune src/ml-workflow
CPU_TORCH = UV_INDEX=pytorch-cu128=https://download.pytorch.org/whl/cpu

test-services:
	@set -e; for d in $(SERVICES); do echo "== $$d"; (cd $$d && $(CPU_TORCH) uv sync -q && $(CPU_TORCH) uv run pytest -q --cov); done

test-http:
	$(E2E_COMPOSE) up -d --build
	cd src/api-service && API_BASE_URL=http://localhost:3000 API_FAKE_MODELS=1 uv run pytest tests/http -m http; \
	  status=$$?; cd ../.. && $(E2E_COMPOSE) down; exit $$status

coverage: env
	$(COMPOSE) build api-service
	$(PYTEST_IN_IMAGE) -q --cov --cov-report=term-missing --cov-fail-under=70
	cd src/frontend-app && npm ci --silent && npm run test:coverage

lint: lint-python lint-frontend

lint-python:
	MSYS_NO_PATHCONV=1 docker run --rm -v "$(CURDIR):/repo" -w /repo python:3.12-slim 		sh -c "pip install -q --root-user-action=ignore 'flake8>=7.0' && flake8 src"

lint-frontend:
	cd src/frontend-app && npm ci --silent && npm run lint && npm run typecheck

ci-local: lint coverage
	$(COMPOSE) build

# --- offline pipeline ----------------------------------------------------------------------
pipeline: env
	$(COMPOSE) -f docker-compose.pipeline.yml up --build --abort-on-container-exit --exit-code-from model-training

# --- Serverless deployment on Cloud Run ----------------------------------------------------------
CLOUDRUN_SERVICE ?= dishmatch

cloudrun-setup:
	bash src/deployment/cloudrun/setup.sh

cloudrun-stage-reader:
	gcloud builds submit --no-source --project $(GCP_PROJECT) --region $(CLOUDRUN_REGION) --config src/deployment/cloudrun/cloudbuild-stage-reader.yaml

cloudrun-scorer:
	bash src/deployment/cloudrun/deploy_scorer.sh

cloudrun-reader:
	bash src/deployment/cloudrun/deploy_reader.sh

cloudrun-mirror-reader:
	bash src/deployment/cloudrun/mirror_reader.sh

cloudrun-app:
	bash src/deployment/cloudrun/deploy_app.sh

CLOUDRUN_GPU_REGION ?= us-east4

cloudrun-status:
	@for r in $(CLOUDRUN_REGION) $(CLOUDRUN_GPU_REGION); do echo "== $$r"; gcloud run services list --project $(GCP_PROJECT) --region $$r \
	  --filter="metadata.labels.app=dishmatch" --format="table(metadata.name,status.url,status.latestReadyRevisionName,status.conditions[0].status)"; done

cloudrun-smoke:
	bash src/deployment/smoke.sh "$$(gcloud run services describe $(CLOUDRUN_SERVICE) --project $(GCP_PROJECT) --region $(CLOUDRUN_REGION) --format='value(status.url)')"

cloudrun-logs:
	gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="$(CLOUDRUN_SERVICE)" AND jsonPayload.event:*' \
	  --project $(GCP_PROJECT) --limit 30 --format="table(timestamp,jsonPayload.event,jsonPayload.request_id,jsonPayload.method,jsonPayload.path,jsonPayload.status,jsonPayload.latency_ms)"

cloudrun-alerts:
	bash src/deployment/cloudrun/monitoring/create.sh

cloudrun-stop:
	bash src/deployment/cloudrun/public_access.sh off

cloudrun-start:
	bash src/deployment/cloudrun/public_access.sh on

# --- Fine-tuning: SigLIP 2 LoRA (src/finetune-data, src/model-finetune) -------------------------
PIPE := $(COMPOSE) -f docker-compose.pipeline.yml --profile finetune
FT_DATA_VERSION ?= v1
VERTEX_REGION ?= us-central1
VERTEX_PROJECT := $(or $(strip $(VERTEX_PROJECT)),$(GCP_PROJECT))
GCS_BUCKET := $(or $(strip $(GCS_BUCKET)),$(VERTEX_PROJECT)-dishmatch)

finetune-data:
	$(PIPE) run --rm --build finetune-data

finetune-data-upload:
	gcloud storage rsync -r data/finetune/$(FT_DATA_VERSION) gs://$(GCS_BUCKET)/finetune/$(FT_DATA_VERSION) --project $(VERTEX_PROJECT)

finetune-test:
	$(PIPE) build finetune-data model-finetune
	MSYS_NO_PATHCONV=1 $(PIPE) run --rm --no-deps finetune-data python -m pytest -q tests
	MSYS_NO_PATHCONV=1 $(PIPE) run --rm --no-deps --entrypoint python model-finetune -m pytest -q tests

finetune-smoke:
	MSYS_NO_PATHCONV=1 $(PIPE) run --rm --build model-finetune --data-dir /data/finetune/$(FT_DATA_VERSION) \
	  --model-id google/siglip2-base-patch16-224 --run-name smoke-base --output-dir /data/finetune-runs/smoke-base \
	  --max-steps 60 --eval-every 30 --log-every 10 --eval-max-per-source 300 --classes-per-batch 16 --wandb-mode offline

finetune-local:
	bash src/model-finetune/run_local.sh $(or $(PRESET),lora)

vertex-setup:
	bash src/model-finetune/vertex/setup.sh

vertex-image:
	bash src/model-finetune/vertex/build_image.sh

vertex-baseline:
	bash src/model-finetune/vertex/submit.sh baseline

vertex-lora:
	bash src/model-finetune/vertex/submit.sh lora

vertex-lora-text:
	bash src/model-finetune/vertex/submit.sh lora-text

vertex-jobs:
	gcloud ai custom-jobs list --project $(VERTEX_PROJECT) --region $(VERTEX_REGION) --limit 10 \
	  --format="table(displayName,state,createTime.date(),endTime.date())"

# --- Vertex AI pipeline (src/ml-workflow) ----------------------------------------------------
pipeline-smoke:
	bash src/ml-workflow/run.sh --smoke

pipeline-full:
	bash src/ml-workflow/run.sh

pipeline-compile:
	bash src/ml-workflow/run.sh --compile-only

# --- Kubernetes on GKE (src/deployment/k8s) ---------------------------------------------------
k8s-setup:
	bash src/deployment/k8s/setup_gke.sh

k8s-deploy:
	bash src/deployment/k8s/deploy.sh

k8s-render:
	DRY_RUN=1 bash src/deployment/k8s/deploy.sh

k8s-status:
	kubectl -n dishmatch get deploy,hpa,pods,ingress -o wide

k8s-scale-demo:
	bash src/deployment/k8s/scale_demo.sh
