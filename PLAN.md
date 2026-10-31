# Milestone 2 Plan — Dish-to-Menu Matcher (backend)

Project goal (from the proposal deck): a user photographs a dish and the restaurant's
menu; the app reads the menu (OCR), extracts dish names (small language model), ranks the
names against the dish photo with CLIP, and returns the most likely dish names.

This plan covers the **backend only**. `src/frontend-app/` is intentionally left as the
template placeholder.

## What MS2 asks for (vision track)

| Requirement | How we meet it |
|---|---|
| Reproducible containerized pipeline, one command | `docker compose --profile pipeline up` / `make all` runs collect → process → train → serve; plain `docker compose up` serves the API only (no re-evaluation) |
| Dockerfile + `pyproject.toml` (uv) per container | every service under `src/` has both |
| Data/version tracking | `DATA_VERSION`, `MODEL_VERSION`; every stage writes a `manifest.json` with dataset snapshot id (HF revision), seed, SHA-256 of files, and the hash of the upstream manifest it consumed |
| Robust ingestion + preprocessing | `data-collector` (Chinese Food Caption dataset, 720 captioned dish photos, evaluation only for now), `data-processor` (resize, synthetic menus, OCR, dish-name extraction) |
| Baseline model adapted | `model-training`: zero-shot CLIP dish ranking; experiment grid over model size, prompt template, OCR vs oracle candidates; dataset-wide text-to-image retrieval; image embeddings indexed in ChromaDB |
| Early experiments documented | `data/models/<MODEL_VERSION>/experiment_log.json` + `reports/ms2/` |
| App skeleton with backend interaction | `api-service` (FastAPI) exposes `/api/match`; frontend to be added by the frontend owner |

## Architecture

```
                 ┌──────────────────┐   data/raw/<v>/        ┌──────────────────┐   data/processed/<v>/
 dataset .tar.gz ►│  data-collector  │──────────────────────►│  data-processor   │─────────────┐
                 └──────────────────┘  images + manifest     └──────────────────┘ images224/   │
                                                              synthetic menus,    menus/ ocr/   │
                                                              OCR, dish names     dishes/       ▼
                                                                                  ┌──────────────────┐
                                        ChromaDB ◄────── reference embeddings ────│  model-training  │
                                           ▲                                      └──────────────────┘
                                           │                                        data/models/<v>/
                                           │                                        experiment_log.json
                                  ┌──────────────────┐
  dish photo + menu photo ───────►│   api-service    │──► ranked dish names (JSON)
                                  └──────────────────┘
```

Shared logic (OCR engines, menu parsers, CLIP matcher, versioning) lives in one package,
`src/dishmatch-core`, installed into every container so the pipeline and the API run the
exact same code.

## Services

1. **data-collector** — ingests the Chinese Food Caption dataset (`zmao/chinese_food_caption`,
   720 JPEGs whose filename is the caption; archive already in `data/`, downloaded from the Hub if
   missing). Derives a menu-friendly `dish_name` from each caption and records the archive SHA-256
   and per-file SHA-256 in `manifest.json`. Used for evaluation only at this milestone.
2. **data-processor** —
   - resizes/normalizes images to 224×224 RGB;
   - every image is an evaluation sample (one photo per dish name);
   - renders synthetic restaurant menus (PIL) that list the sampled dish names with prices,
     sections and distractor lines, with ground truth JSON per menu;
   - runs OCR on every menu (PaddleOCR, Tesseract fallback);
   - extracts dish names from OCR lines (rule-based parser, the MS2 default; the Qwen2.5-0.5B-Instruct
     parser is implemented and can be switched on for comparison);
   - logs OCR/extraction recall against ground truth.
3. **model-training** — CLIP (`openai/clip-vit-base-patch32` / `patch16`) zero-shot ranking
   of a dish image against its menu's dish names. Experiment grid: model x prompt template x
   candidate source (oracle vs OCR), plus dataset-wide text-to-image retrieval. Indexes the primary
   model's image embeddings in ChromaDB for image-to-image lookup. Writes `experiment_log.json`,
   `metrics.md` and a model card the API reads at startup.
4. **api-service** — FastAPI. `POST /api/match` (dish image + menu image → ranked names),
   `POST /api/menu/parse`, `POST /api/match/text`, `GET /api/version`, `GET /health`.
5. **chromadb** — vector store for reference image embeddings (from the course template).

Dropped from the template for MS2 (team decision): PostgreSQL (no relational data yet) and the
MCP server (not in scope). Their folders keep the template README so they can be filled in later.

## Versioning scheme

- `DATA_VERSION` (default `v1`) names `data/raw/<v>` and `data/processed/<v>`.
- `MODEL_VERSION` (default `v1`) names `data/models/<v>`.
- Each stage refuses to run if its input manifest is missing, and records
  `upstream_fingerprint` (hash of the upstream config hash + its file hashes) so any artifact
  can be traced back to the exact raw snapshot, and an upstream re-run that yields identical data does not force re-processing.
- `GET /api/version` reports which data/model versions the running API was built from.

## Run

```bash
cp .env.example .env
make run / make api # == docker compose up --build  (chromadb + api-service; pipeline is NOT run)
make all            # == docker compose --profile pipeline up --build  (collect -> process -> train, then API)
make test           # unit tests for the shared package
```

## Next steps after MS2

- Frontend (`src/frontend-app`) calling `/api/match`.
- Real menu photos: collect a small labelled set, measure OCR on photos vs renders.
- Fine-tune CLIP (or a linear probe) on dish photos; the dataset is evaluation-only today.
- Push images to Artifact Registry and deploy `api-service` to Cloud Run (`src/deployment`).
