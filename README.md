# Dish-to-Menu Matcher — AC215 Milestone 2

Restaurant menus rarely have pictures. Our app takes a **photo of a dish** and a **photo of the
menu**, reads the menu (OCR), extracts the dish names (parser), ranks the names against the
photo with **CLIP**, and returns the most likely dish names.

This repository contains the Milestone 2 backend: a reproducible, containerized pipeline
(data ingestion, preprocessing, baseline model + experiments) and a FastAPI service the
frontend will call. See [PLAN.md](PLAN.md) for the design rationale.

## Project structure

```
.
├── docker-compose.yml          API + ChromaDB; pipeline stages behind the `pipeline` profile
├── Makefile                    make run | all | pipeline | api | test | down
├── .env.example                configuration template (copy to .env)
├── PLAN.md                     MS2 plan, architecture, versioning scheme, next steps
├── data/                       bind-mounted artifacts (git-ignored); the dataset archive lives here
├── reports/ms2/                evidence: logs, sample input -> output, metrics
└── src/
    ├── dishmatch-core/         shared package: OCR engines, menu parsers, CLIP matcher, versioning, metrics
    ├── data-collector/         dataset -> data/raw/<v>/        (manifest with SHA-256s)
    ├── data-processor/         raw -> data/processed/<v>/      (224px images, synthetic menus, OCR, dish names)
    ├── model-training/         processed -> data/models/<v>/   (zero-shot CLIP experiments, model card, Chroma index)
    ├── api-service/            FastAPI: /api/match, /api/menu/parse, /api/match/text, /api/similar
    ├── frontend-app/           (placeholder, owned by the frontend work)
    └── deployment/ ml-workflow/ model-deploy/ mcp-service/   (template placeholders for later milestones)
```

Every service has its own `Dockerfile`, `pyproject.toml` (managed with [uv](https://docs.astral.sh/uv/)),
`README.md` and, where meaningful, `tests/`.

## Pipeline

```
 data/chinese_food_caption.tar.gz
          │
          ▼
 ┌─────────────────┐  raw/v1   ┌─────────────────┐ processed/v1 ┌─────────────────┐ models/v1
 │ data-collector  │──────────►│ data-processor  │─────────────►│ model-training  │──────────┐
 └─────────────────┘ images +  └─────────────────┘ images224/   └─────────────────┘ experiment│
   720 dish photos   manifest    resize, synthetic   menus/ ocr/     CLIP zero-shot   log, model│
   + captions                    menus, OCR, parse   dishes/         grid + Chroma    card      │
                                                                      index ─────► chromadb     │
                                                                                                ▼
                        dish photo + menu photo ──► api-service (FastAPI :8000) ──► ranked dish names
```

**Dataset.** [`zmao/chinese_food_caption`](https://huggingface.co/datasets/zmao/chinese_food_caption):
720 photos of Chinese dishes whose filename is the caption. Used for evaluation only at this
milestone. Because the dataset has no menus, the processor renders **synthetic menus** that list
the sampled dish names with prices, section headers, descriptions and footer noise (varied fonts,
case, dot leaders, blur, rotation), with exact ground truth, so OCR, extraction and ranking all
get real metrics.

## Quick start

Prerequisites: Docker Desktop with Compose v2 (no GPU needed). The dataset archive
`data/chinese_food_caption.tar.gz` is already in `data/` (the collector downloads it if missing).

```bash
cp .env.example .env        # or: make env
docker compose up --build   # or: make run  -> ChromaDB + API only
```

This builds the API image and starts ChromaDB and the API on <http://localhost:8000>
(interactive docs at `/docs`). **It does not run the data pipeline or re-evaluate the model**:
the collect/process/train stages are behind the Compose profile `pipeline`, so they only run
when you ask for them:

```bash
docker compose --profile pipeline up --build   # or: make all  -> collect -> process -> train, then API
make pipeline                                  # the three stages only, no API
make collect | make process | make train       # a single stage
```

Stages run in order (each waits for the previous one to finish successfully) and index the
embeddings in ChromaDB. On a laptop CPU the first run takes roughly 10 to 15 minutes including
model downloads; later runs skip stages whose `manifest.json` already matches the configuration
(`docker compose --profile pipeline run --rm -e FORCE=true <stage>` to redo one).

Without a pipeline run (for example on a fresh clone, since `data/` is git-ignored) the API still
serves `/api/match`, `/api/menu/parse` and `/api/match/text` using `PRIMARY_CLIP_MODEL` and
`PROMPT_TEMPLATE` from `.env`; only `/api/similar` (ChromaDB index) and the manifest lineage in
`/api/version` need the pipeline outputs.
If ports 8000 or 8011 are busy on your machine, change `API_PORT` / `CHROMA_EXTERNAL_PORT` in `.env`.

Other commands:

```bash
make api          # same as make run
make test         # unit tests (core package + API contract tests, no downloads)
make down         # stop; make clean also removes the Chroma/model-cache volumes
```

Try the API once it is up (these sample files are produced by the pipeline; `reports/ms2/sample/` has a committed pair):

```bash
curl -s -F dish_image=@data/processed/v1/images224/img_0000.jpg -F menu_image=@data/processed/v1/menus/menu_000.png -F top_k=3 http://localhost:8000/api/match
```

## Data and model versioning

| Variable | Default | Names |
|---|---|---|
| `DATA_VERSION` | `v1` | `data/raw/<v>`, `data/processed/<v>` |
| `MODEL_VERSION` | `v1` | `data/models/<v>` |

Each stage writes a `manifest.json` containing its configuration hash, the dataset id and
archive SHA-256 (collector), the SHA-256 of the upstream manifest it consumed (processor,
trainer) and the SHA-256 of every file it produced. `GET /api/version` reports the versions and
manifests behind the running API, so any prediction can be traced to an exact data snapshot.
This is the lightweight alternative to DVC we chose for MS2; the manifests are DVC-compatible
inputs if we adopt it later.

## Configuration

All configuration is via environment variables (`.env`, loaded by Compose). Key knobs:

| Variable | Default | Effect |
|---|---|---|
| `OCR_ENGINE` | `paddle` | `paddle` (PaddleOCR 3) or `tesseract`; Paddle falls back to Tesseract if it cannot load |
| `MENU_PARSER` | `rules` | `rules` or `llm` (Qwen2.5-0.5B-Instruct) |
| `RUN_LLM_PARSER_EXPERIMENT` | `false` | also run the LLM parser in the processor and log its recall |
| `DISHES_PER_MENU` | `10` | menu size (chance level for top-1 is 1/this) |
| `CLIP_MODELS` | B/32, B/16 | checkpoints evaluated by the trainer |
| `PRIMARY_CLIP_MODEL` | B/32 | checkpoint served by the API and indexed in Chroma |
| `MAX_IMAGES`, `MAX_EVAL_SAMPLES` | all | subsample for quick smoke tests |

Secrets: none are needed locally. For GCP (later milestones) keep service-account keys outside
the repo and point `GOOGLE_APPLICATION_CREDENTIALS` at a mounted path; never commit `.env`.

## Results

See [reports/ms2/](reports/ms2/) for pipeline logs, a sample request/response and the
experiment table produced by `model-training` (`data/models/v1/metrics.md`).

## Next steps

1. Frontend (`src/frontend-app`) calling `/api/match` and `/api/menu/parse`.
2. Real menu photos: collect a small labelled set and compare OCR on photos vs renders.
3. Adapt CLIP: linear probe / light fine-tuning on dish photos; try larger checkpoints.
4. Deploy `api-service` to Cloud Run with images in Artifact Registry (`src/deployment`).
