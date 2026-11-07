# Dish-to-Menu Matcher

Photograph a dish and the menu, and the app tells you which menu item it is, in any language.
One dish photo plus one or more menu photos go in; a ranked list with probabilities, an optional
one-line explanation and an explicit "not on these menus" outcome come out.

Two models do the work: **Qwen3.5-4B** reads each menu photo into structured JSON, and
**SigLIP 2 So400m** checks the inputs and matches the dish photo against the menu items. They run on one GPU VM
on Google Cloud; the app itself is two containers that run anywhere. The full design, contracts and
runbook are in [PLAN_V2.md](PLAN_V2.md) (the MS2 baseline is documented in [PLAN.md](PLAN.md)).

```
 laptop: docker compose                       GCP VM (1x NVIDIA L4): src/model-server
 ┌──────────────┐    ┌──────────────┐  SSH   ┌──────────────────┐  ┌──────────────────┐
 │ frontend-app │───►│ api-service  │ tunnel │ vllm  Qwen3.5-4B │  │ scorer  SigLIP 2 │
 │ nginx :3000  │    │ FastAPI :8000│───────►│ :8001            │  │ :8003            │
 └──────────────┘    └──────────────┘        └──────────────────┘  └──────────────────┘
```

## Repository

```
docker-compose.yml            frontend-app + api-service (the app)
docker-compose.pipeline.yml   offline data pipeline (collect -> process -> train); profile finetune: MS3 data + trainer
Makefile                      up | down | test | tunnel | vm-start | vm-stop | models-up | demo | pipeline
.env.example                  configuration template (copy to .env)
PLAN_V2.md                    design, contracts, GCP runbook, milestones
src/
  dishmatch-core/             shared package: Pydantic schemas, prompts, merge, decision rules, versioning
  api-service/                backend (no model weights): orchestrates the model server
  frontend-app/               single-page web app (Vite + React), served by nginx
  model-server/               runs on the GPU VM: vLLM (Qwen3.5-4B) + scorer (SigLIP 2)
  deployment/                 gcloud scripts: create the VM, tunnel, demo
  data-collector/ data-processor/ model-training/   offline pipeline containers
  finetune-data/               MS3: BD-Food33 + CNFOOD-241 -> deduplicated, split WebDataset shards
  model-finetune/              MS3: LoRA fine-tuning of SigLIP 2 as a Vertex AI custom job (W&B tracking)
reports/                      milestone evidence
```

## Quick start (development)

Prerequisites: Docker Desktop, `gcloud` logged in with access to the project, `make`.

```bash
cp .env.example .env     # set MODEL_API_KEY to the value used on the VM (ask the team)
make vm-start            # boots the GPU VM (about 1 minute; models come up on their own)
make tunnel              # keep this terminal open: forwards the model ports to localhost
make up                  # frontend http://localhost:3000, backend http://localhost:8000/docs
make vm-stop             # when you are done (a nightly schedule also stops it)
```

The frontend can be developed with no backend at all: `cd src/frontend-app && VITE_MOCK=1 npm run dev`.

## Tests

```bash
make test                # backend + core tests inside the api image, then frontend tests
```

Backend tests run with fake model clients: no network, no weights.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/api/match` | `dish_image`, `menu_images` (1..5), `top_k`, `explain` | parsed menus, ranking with probabilities, decision, timings |
| POST | `/api/menu/parse` | `menu_images` | parsed menus |
| POST | `/api/match/text` | `dish_image`, `dish_names` | ranking over typed names |
| GET | `/api/version` | | mode, model ids, prompt version, thresholds |
| GET | `/health` | | which stages are reachable |

Errors are `{"error": "...", "detail": {...}}` with 400 (bad input), 422 (gate rejected or no
items), 503 (model unavailable) or 504 (model timeout).

## GPU VM and model server

One-time setup, daily use, demo deployment and costs are in PLAN_V2.md section 7. In short:
`src/deployment/create_vm.sh` creates the VM; on the VM `make models-up` starts the two model
containers; `make demo` serves the whole app on port 80 for grading.

## Fine-tuning the matcher (MS3)

SigLIP 2 is fine-tuned with LoRA on dish photos from BD-Food33 (33 Bangladeshi dishes) and
CNFOOD-241 (241 Chinese dishes, English and Chinese names), as a serverless Vertex AI custom job
tracked in Weights & Biases. The adapter is merged into the scorer at startup, so serving cost does
not change. Details: [src/model-finetune/README.md](src/model-finetune/README.md) (method, metrics,
outputs) and [src/finetune-data/README.md](src/finetune-data/README.md) (dataset build).

```bash
make finetune-data && make finetune-data-upload   # ./Datasets -> shards -> GCS
make vertex-setup                                 # once: bucket, registry, service account, W&B secret
make vertex-image                                 # Cloud Build
make vertex-baseline && make vertex-lora          # zero-shot row, then the LoRA run
make adapter RUN=<run>                            # serve the adapter from the scorer on the VM
```

## Configuration

All configuration is environment variables in `.env` (see `.env.example`): model server URLs
and the shared `MODEL_API_KEY`, decision thresholds, limits, and the GCP project, zone and VM
name used by the Makefile. Never commit `.env`.
