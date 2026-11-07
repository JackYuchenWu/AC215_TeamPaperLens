# Dish-to-Menu Matcher — developer entry points. Everything runs through docker compose or gcloud.
COMPOSE ?= docker compose
-include .env
GCP_PROJECT ?= ac215-513523
GCP_ZONE ?= us-east1-b
VM_NAME ?= dishmatch-gpu

.PHONY: help env up down logs test test-backend test-frontend tunnel vm-start vm-stop vm-status models-up models-down demo pipeline \n	finetune-data finetune-data-upload finetune-test finetune-smoke vertex-setup vertex-image vertex-baseline vertex-lora vertex-lora-text vertex-jobs finetune-vm adapter

help:
	@echo "make env          copy .env.example to .env (if missing)"
	@echo "make up | down    start / stop frontend (:3000) + backend (:8000)"
	@echo "make test         backend tests (in the api image) + frontend tests"
	@echo "make tunnel       forward the GPU VM model ports to localhost:8001 (vllm) / :8003 (scorer) (keep open)"
	@echo "make vm-start | vm-stop | vm-status   control the GPU VM"
	@echo "make models-up | models-down          on the VM: start / stop vLLM + scorer"
	@echo "make demo         on the VM: model server + app on port 80"
	@echo "make pipeline     offline data pipeline (docker-compose.pipeline.yml)"
	@echo "--- MS3 fine-tuning (SigLIP 2 + LoRA, src/model-finetune) ---"
	@echo "make finetune-data         build shards from ./Datasets -> data/finetune/\$$FT_DATA_VERSION"
	@echo "make finetune-data-upload  copy the shards to gs://\$$GCS_BUCKET/finetune/\$$FT_DATA_VERSION"
	@echo "make finetune-test         unit tests of both fine-tuning containers (CPU, no downloads)"
	@echo "make finetune-smoke        60 steps of SigLIP 2 base on the local GPU"
	@echo "make vertex-setup          one-time GCP setup (bucket, registry, service account, W&B secret)"
	@echo "make vertex-image          build + push the training image (Cloud Build)"
	@echo "make vertex-baseline | vertex-lora | vertex-lora-text   submit a Vertex AI custom job"
	@echo "make vertex-jobs           list recent Vertex AI jobs"
	@echo "make finetune-vm PRESET=lora   fallback: same image on the GPU VM"
	@echo "make adapter RUN=<run>     serve a fine-tuned adapter from the scorer on the VM"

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

test-backend: env
	$(COMPOSE) build api-service
	MSYS_NO_PATHCONV=1 $(COMPOSE) run --rm --no-deps --entrypoint "" api-service python -m pytest -q /app/dishmatch-core/tests /app/api-service/tests

test-frontend:
	cd src/frontend-app && npm ci --silent && npm test -- --run

tunnel:
	bash src/deployment/tunnel.sh

vm-start:
	gcloud compute instances start $(VM_NAME) --project $(GCP_PROJECT) --zone $(GCP_ZONE)

vm-stop:
	gcloud compute instances stop $(VM_NAME) --project $(GCP_PROJECT) --zone $(GCP_ZONE)

vm-status:
	gcloud compute instances describe $(VM_NAME) --project $(GCP_PROJECT) --zone $(GCP_ZONE) --format="value(status,networkInterfaces[0].accessConfigs[0].natIP)"

# --- run these ON THE VM -------------------------------------------------------------------
models-up:
	sudo docker network inspect dishmatch >/dev/null 2>&1 || sudo docker network create dishmatch
	sudo docker compose -f src/model-server/docker-compose.yml up -d --build

models-down:
	sudo docker compose -f src/model-server/docker-compose.yml down

demo:
	bash src/deployment/demo_up.sh

# --- offline pipeline ----------------------------------------------------------------------
pipeline: env
	$(COMPOSE) -f docker-compose.pipeline.yml up --build --abort-on-container-exit --exit-code-from model-training

# --- MS3: SigLIP 2 LoRA fine-tuning (src/finetune-data, src/model-finetune) ---------------------
PIPE := $(COMPOSE) -f docker-compose.pipeline.yml --profile finetune
FT_DATA_VERSION ?= v1
VERTEX_REGION ?= us-central1
GCS_BUCKET ?= $(GCP_PROJECT)-dishmatch

finetune-data:
	$(PIPE) run --rm --build finetune-data

finetune-data-upload:
	gcloud storage rsync -r data/finetune/$(FT_DATA_VERSION) gs://$(GCS_BUCKET)/finetune/$(FT_DATA_VERSION) --project $(GCP_PROJECT)

finetune-test:
	$(PIPE) build finetune-data model-finetune
	MSYS_NO_PATHCONV=1 $(PIPE) run --rm --no-deps finetune-data python -m pytest -q tests
	MSYS_NO_PATHCONV=1 $(PIPE) run --rm --no-deps --entrypoint python model-finetune -m pytest -q tests

finetune-smoke:
	MSYS_NO_PATHCONV=1 $(PIPE) run --rm --build model-finetune --data-dir /data/finetune/$(FT_DATA_VERSION) 	  --model-id google/siglip2-base-patch16-224 --run-name smoke-base --output-dir /data/finetune-runs/smoke-base 	  --max-steps 60 --eval-every 30 --log-every 10 --eval-max-per-source 300 --classes-per-batch 16 --wandb-mode offline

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
	gcloud ai custom-jobs list --project $(GCP_PROJECT) --region $(VERTEX_REGION) --limit 10 	  --format="table(displayName,state,createTime.date(),endTime.date())"

finetune-vm:
	bash src/model-finetune/vertex/run_on_vm.sh $(or $(PRESET),lora)

adapter:
	bash src/deployment/pull_adapter.sh $(RUN)
