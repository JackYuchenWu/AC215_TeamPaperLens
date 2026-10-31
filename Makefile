# Dish-to-Menu Matcher — Milestone 2
# All targets wrap docker compose so the pipeline is reproducible on any machine with Docker.

COMPOSE ?= docker compose

.PHONY: help env build run pipeline api down clean logs test collect process train

help:
	@echo "make env       copy .env.example to .env (if missing)"
	@echo "make build     build every image"
	@echo "make run       run the whole pipeline then serve the API (docker compose up)"
	@echo "make pipeline  run collect -> process -> train only"
	@echo "make api       start chromadb + api-service only"
	@echo "make collect | process | train   run a single stage"
	@echo "make test      run unit tests inside the api-service image"
	@echo "make logs      follow container logs"
	@echo "make down      stop containers (keeps data/ and volumes)"
	@echo "make clean     stop containers and delete volumes (data/ is kept)"

env:
	@test -f .env || cp .env.example .env

build: env
	$(COMPOSE) build

run: env
	$(COMPOSE) up --build

pipeline: env
	$(COMPOSE) up --build --abort-on-container-exit --exit-code-from model-training data-collector data-processor model-training

collect: env
	$(COMPOSE) run --rm --build data-collector

process: env
	$(COMPOSE) run --rm --build data-processor

train: env
	$(COMPOSE) run --rm --build model-training

api: env
	$(COMPOSE) up --build chromadb api-service

test: env
	$(COMPOSE) build api-service
	MSYS_NO_PATHCONV=1 $(COMPOSE) run --rm --no-deps --entrypoint "" api-service python -m pytest -q /app/dishmatch-core/tests /app/api-service/tests

logs:
	$(COMPOSE) logs -f

down:
	$(COMPOSE) down

clean:
	$(COMPOSE) down -v
