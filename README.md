# PaperLens

AC215 project: Ryan Lu, Zongmian Wu, Sijia Zhao, James Yan, Jack Wu.

PaperLens takes a DOI, a title, or free text (an idea, an abstract) and returns related NLP papers. Ranking is
content-only: BM25 and SPECTER2 result lists fused by rank, with document vectors in ChromaDB. The repo follows
the course template [dlops-io/project-setup-template (milestone2)](https://github.com/dlops-io/project-setup-template/tree/milestone2).

**Research question (revised after MS1 feedback).** Do content-only hybrid retrieval methods, which Basseri,
Protopapas et al. (2026) found effective for astrophysics citation recommendation, carry over to related-paper
discovery in NLP, and how much popularity bias does each retrieval signal introduce? We changed it because
citation-derived labels reward popularity: re-ranking by citation count alone raised NDCG@10 by 37%
(`experiments/bias_v1`). Graph signals are now used only to audit bias, and the primary metric is long-tail
NDCG@10 (relevant papers outside the 10% most cited). Details: [docs/ms1_feedback_response.md](docs/ms1_feedback_response.md).

## Project structure
```
docker-compose.yml        # chromadb + all PaperLens services
.env.example              # copy to .env (git-ignored)
src/
  data-collector/         # OpenAlex -> data/raw/<version>/
  data-processor/         # cleaning, BM25 index, SPECTER2 vectors -> ChromaDB, retrieval library
  model-training/         # evaluation of retrieval models (baseline_v1, bias_v1, content_v1)
  api-service/            # FastAPI: search, paper details, PDF download
  frontend-app/           # React app served by nginx
  mcp-service/ model-deploy/ ml-workflow/ deployment/   # placeholders for later milestones
data/metadata/            # dataset manifests (committed); data/raw and data/processed are git-ignored
artifacts/*/manifest.json # index manifests (committed); index files are git-ignored
experiments/              # eval sets, metrics, reports
logs/                     # run logs
docs/                     # API contract, design, Docker tests, screenshots, slides
```

## Service layout
Each service is `src/<service-name>/` with a `Dockerfile`, `pyproject.toml` + `uv.lock` (uv), `README.md`,
`src/<package>/` and `tests/`. `frontend-app` uses `package.json`/`package-lock.json` instead. The retrieval
library `paperlens_retrieval` lives in `data-processor` and is a uv path dependency of `api-service` and
`model-training`, so those three images build with `./src` as context.

## Quick start
Requires Docker with Compose v2 (Windows: Docker Desktop on WSL2, see [docs/docker_testing.md §0](docs/docker_testing.md)). Put OpenAlex API key in `.env` next to `docker-compose.yml`. The content of `.env` is: `OPENALEX_API_KEY=[your api key]`

```bash
docker compose up --build -d       # chromadb, data-collector -> data-processor -> api-service -> frontend-app
```
Get an OpenAlex key at http://openalex.org/login?redirect=/settings/api-key. Open http://localhost:3000 (the app
starts once `api-service` is healthy).

| Service | Address |
|---|---|
| Web app (`frontend-app`) | http://localhost:3000 |
| API (`api-service`) | http://localhost:8000, OpenAPI docs at `/docs` |
| ChromaDB (`chromadb`) | http://localhost:8001 |

A cold run (empty `data/`) pulls about 20k works and encodes them with SPECTER2 on CPU, which takes 15 minutes to
over an hour (the log prints `encoded N/19549`). A warm run reuses every finished step after checking sha256
manifests and takes seconds.

### GPU encoding (optional)
The images use CPU PyTorch, but the SPECTER2 index can be built on the host since `artifacts/` is shared, and
`data-processor` reuses an index that matches the corpus. Needs [uv](https://docs.astral.sh/uv/) and an NVIDIA
driver supporting CUDA 13.0. Run from the repo root:
```bash
docker compose run --rm --build data-collector    # pull; returns when done, ~2 min (reused if already pulled)
docker compose stop data-processor                # if it is already encoding on CPU (nothing is lost)
uv run --project src/data-processor --extra cu130 python -m paperlens_processor preprocess
uv run --project src/data-processor --extra cu130 python -m paperlens_processor index --device cuda
docker compose up --build -d                      # data-processor logs "up to date -- skipping", loads ChromaDB
```
The log should show `SPECTER2 loaded on cuda`. The first `uv run` downloads CUDA PyTorch (a few GB).

### Frontend dev server
With the stack running, open http://localhost:5173:
```bash
cd src/frontend-app
npm install
npm run dev          # uses the API at http://localhost:8000; `npm run dev:mock` needs no backend
```
The Docker image bakes in `PAPERLENS_API_BASE` at build time, so rebuild `frontend-app` after changing it or
`API_PORT`. See [src/frontend-app/README.md](src/frontend-app/README.md).

### Common commands
```bash
docker compose exec api-service python -m paperlens_api.smoke     # end-to-end API check
docker compose run --rm model-training evaluate                   # baseline_v1 (also: bias, benchmark)
docker compose run --rm data-processor search "citation recommendation" --method hybrid
docker compose logs -f api-service
docker compose down                                               # add -v to delete the ChromaDB volume

# full cleanup
docker compose --profile eval down -v --rmi all --remove-orphans
docker builder prune -af
```

## Configuration
Compose reads `.env`; `.env.example` documents every variable. `OPENALEX_API_KEY` is passed only to
`data-collector`. Do not commit `.env` or any credentials.

| Variable | Used by | Default |
|---|---|---|
| `OPENALEX_API_KEY`, `OPENALEX_MAILTO` | data-collector | none (key required for a fresh pull) |
| `PAPERLENS_DATASET_VERSION` | all | `openalex_nlp_v1` |
| `PAPERLENS_VECTOR_STORE` | data-processor, api-service, model-training | `chroma` in compose, `exact` for local uv runs |
| `PAPERLENS_RANKING_METHOD` | api-service | `hybrid` |
| `API_PORT`, `FRONTEND_PORT`, `CHROMA_PORT` | host ports | 8000, 3000, 8001 |

Differences from the template: no PostgreSQL (metadata is a versioned parquet snapshot with a sha256 manifest);
ChromaDB pinned to `1.5.9` with a `/api/v2/heartbeat` healthcheck instead of `latest`; `*.json` manifests and
`uv.lock` are committed rather than git-ignored.

## Milestone 2 deliverables
We are on the non-LLM track (deliverable 4). For reference: ChromaDB holds the SPECTER2 vectors (HNSW, cosine,
99.9% recall of the exact top-100), and each paper is one chunk (title + abstract, max 512 tokens, 0.1% truncated).

| # | Deliverable | Where |
|---|---|---|
| 1 | Environment setup | [docs/docker_testing.md §0](docs/docker_testing.md); uv setup in [docs/retrieval_core.md](docs/retrieval_core.md) |
| 1 | Screenshots of running instances | [docs/screenshots/](docs/screenshots/) |
| 2 | Dockerfiles + build instructions | `src/*/Dockerfile`, this README, [docs/docker_testing.md](docs/docker_testing.md) |
| 2 | `pyproject.toml` (uv) per container | `src/{data-collector,data-processor,model-training,api-service}/pyproject.toml` + `uv.lock` |
| 2 | `docker-compose.yml`, single command | `docker compose up --build` (verified 2026-10-16) |
| 2 | Data/version tracking | [data/metadata/](data/metadata/), `artifacts/*/manifest.json`, table below |
| 2 | Pipeline docs + run steps | this README, service READMEs, [docs/retrieval_core.md](docs/retrieval_core.md) |
| 2 | Evidence: logs + sample input/output | [logs/](logs/), [docs/screenshots/docker_running_instances.txt](docs/screenshots/docker_running_instances.txt), [experiments/baseline_v1/sample_queries.md](experiments/baseline_v1/sample_queries.md), [docker_desktop_logs/](docker_desktop_logs/) |
| 4 | Ingestion + preprocessing | [src/data-collector](src/data-collector), [src/data-processor](src/data-processor) |
| 4 | Baseline models: datasets, hyperparameters, versions | [src/model-training](src/model-training/README.md), [docs/retrieval_core.md](docs/retrieval_core.md) Steps 2-4, `artifacts/*/manifest.json` |
| 4 | Experiment logs, early results, next iteration | [experiments/](experiments/) (`baseline_v1`, `bias_v1`, `content_v1`); next steps in [docs/ms1_feedback_response.md §6](docs/ms1_feedback_response.md) |
| 5 | Mock-up/wireframe + app skeleton | [docs/app_design.md](docs/app_design.md) |
| - | API docs, MS1 feedback response, slides | [docs/api_contract.md](docs/api_contract.md), [docs/api.md](docs/api.md), [docs/ms1_feedback_response.md](docs/ms1_feedback_response.md) |

### End-to-end retrieval example
`POST /api/v1/searches {"query": "10.48550/arxiv.2312.07559"}`, from
`docker compose exec api-service python -m paperlens_api.smoke`:
```
1. [exact]   PaperQA: Retrieval-Augmented Generative Agent for Scientific Research
2. [related] Language agents achieve superhuman synthesis of scientific knowledge
3. [related] Synthesizing scientific literature with retrieval-augmented language models
4. [related] CLAPnq : Cohesive Long-form Answers from Passages in Natural Questions for RAG s...
5. [related] Exploring RAG Solutions to Reduce Hallucinations in LLMs
```
Each result includes `semantic_similarity` and `keyword_score`; `meta.ranking_policy_version` is
`retrieval_policy_v2`. Server time in Docker on a laptop CPU: about 8 ms for a DOI, 60-160 ms for free text
(mostly query encoding).

### Tests
85 tests pass (2026-10-16): data-collector 3, data-processor 22 (including a live ChromaDB round trip),
model-training 5, api-service 49 (including tests on the real indexes), frontend-app 6 (vitest).

## Data versions by container
Every container reads `PAPERLENS_DATASET_VERSION` (default `openalex_nlp_v1`, set in `.env`). A dataset is
identified by that name plus the sha256 of `papers.parquet` in its manifest (`files.papers.sha256`), since a new
OpenAlex pull under the same name can differ. Each index manifest records the dataset hash it was built from; an
index or ChromaDB collection with a mismatched hash is rebuilt, not reused.

| Container | Reads | Writes | Versions it pins or checks |
|---|---|---|---|
| `data-collector` | OpenAlex API (query in `config`) | `data/raw/<version>/pages/`, `data/raw/<version>/ingest_manifest.json` | dataset version; resumes or reuses a pull only for the same query |
| `data-processor` | `data/raw/<version>/` | `data/processed/<version>/{papers,citations}.parquet`, `data/metadata/<version>.json`, `artifacts/bm25_v1/`, `artifacts/specter2_index_v1/`, ChromaDB collection `specter2_index_v1__<version>` | sha256 of each output file; `bm25_v1` and `specter2_index_v1` record `dataset_papers_sha256`; SPECTER2 weights pinned by `hf_revisions` |
| `chromadb` | - | volume `chroma_data` | collection named `<index_version>__<dataset_version>`, checked against the embeddings' sha256 on load |
| `api-service` | `data/processed/<version>/`, `artifacts/bm25_v1/`, `artifacts/specter2_index_v1/manifest.json`, ChromaDB collection, `models/` | `logs/api_*.log` | refuses indexes built from a different dataset hash; responses report `meta.dataset_version`, `meta.index_versions`, `meta.ranking_policy_version` |
| `model-training` | `data/processed/<version>/`, `artifacts/*/` (incl. `dense_bge-large_v1`, `dense_qwen3-0.6b_v1` if built), `experiments/eval_sets/*__<version>.json` | `experiments/baseline_v1/` (`evaluate`), `experiments/bias_v1/` (`bias`), `experiments/content_v1/` (`benchmark`) | results record `dataset_version`; dense models pinned by `hf_revision` |
| `frontend-app` | at build time: `data/metadata/openalex_nlp_v1.json`, `artifacts/{bm25_v1,specter2_index_v1}/manifest.json`, `experiments/{baseline_v1,content_v1}/` | static site (nginx) | shows the committed numbers; rebuild after the manifests change |

Data files (`data/raw`, `data/processed`, index binaries, `models/`) are git-ignored. All manifests are committed,
so `git log` shows which data version each result came from.
