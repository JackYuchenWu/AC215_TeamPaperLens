# Dish-to-Menu Matcher — developer entry points. Everything runs through docker compose or gcloud.
COMPOSE ?= docker compose
-include .env
GCP_PROJECT ?= ac215-513523
GCP_ZONE ?= us-east1-b
VM_NAME ?= dishmatch-gpu

.PHONY: help env up down logs test test-backend test-frontend tunnel vm-start vm-stop vm-status models-up models-down demo pipeline

help:
	@echo "make env          copy .env.example to .env (if missing)"
	@echo "make up | down    start / stop frontend (:3000) + backend (:8000)"
	@echo "make test         backend tests (in the api image) + frontend tests"
	@echo "make tunnel       forward the GPU VM model ports to localhost:8001 (vllm) / :8003 (scorer) (keep open)"
	@echo "make vm-start | vm-stop | vm-status   control the GPU VM"
	@echo "make models-up | models-down          on the VM: start / stop vLLM + scorer"
	@echo "make demo         on the VM: model server + app on port 80"
	@echo "make pipeline     offline data pipeline (docker-compose.pipeline.yml)"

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
