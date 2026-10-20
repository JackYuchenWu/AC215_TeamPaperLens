# PaperLens: content-first discovery of related NLP papers

AC215 project. Ryan Lu, Zongmian Wu, Sijia Zhao, James Yan, Jack Wu.

PaperLens takes a paper's DOI, its title, or any text (an idea, an abstract) and returns related NLP papers,
with the aim of surfacing **relevant papers that keyword search and popularity would miss**. It ranks on
content only: BM25 and SPECTER2 lists fused by rank, with document vectors served from ChromaDB.

The repository follows the course template
[dlops-io/project-setup-template (milestone2)](https://github.com/dlops-io/project-setup-template/tree/milestone2):
every service is a self-contained folder under `src/`, runs in its own container, and the whole system starts
with one `docker compose up`.

## Research question (revised after the MS1 feedback)
> Do content-only hybrid retrieval methods, which Basseri, Protopapas et al. (2026) found effective for
> astrophysics citation recommendation, carry over to related-paper discovery in NLP? And how much popularity
> bias does each retrieval signal introduce?

**Why the question changed.** Our own measurements (`experiments/bias_v1`) showed that citation-derived
labels reward popularity: re-ranking by citation count alone raised NDCG@10 by 37% without better content. So:
- **Ranking:** content-first, hybrid BM25 + dense.
- **Graph signals:** only for auditing bias.
- **Evaluation:** popularity-aware. The primary metric is **long-tail NDCG@10**, on relevant papers outside the
  10% most cited.

Full reasoning: [docs/ms1_feedback_response.md](docs/ms1_feedback_response.md).

## Project structure
```
.
├── docker-compose.yml        # chromadb + the PaperLens services (one command)
├── .env.example              # environment template: copy to .env (git-ignored)
├── src/
│   ├── data-collector/       # OpenAlex -> raw, versioned page files
│   ├── data-processor/       # cleaning -> corpus; BM25 index; SPECTER2 vectors -> ChromaDB; retrieval library
│   ├── model-training/       # evaluation of the retrieval models (baseline_v1, bias_v1, content_v1)
│   ├── api-service/          # FastAPI gateway (docs/api_contract.md): hybrid search, details, PDF download
│   ├── frontend-app/         # React web app served by nginx
│   ├── mcp-service/          # placeholder: agent tools over the API (after MS3)
│   ├── model-deploy/         # placeholder: separate model serving if the encoder needs a GPU endpoint
│   ├── ml-workflow/          # placeholder: Vertex AI pipeline for the monthly refresh (MS4)
│   └── deployment/           # placeholder: Pulumi IaC for GCP (deployment milestone)
├── data/metadata/            # dataset version manifests (committed); data/raw, data/processed are git-ignored
├── artifacts/*/manifest.json # index version manifests (committed); vectors and index files are git-ignored
├── experiments/              # eval sets, metrics, reports
├── logs/                     # run logs (MS2 evidence, force-added)
└── docs/                     # contract, design, Docker tests, feedback response, screenshots, slides
```

```
  OpenAlex API
       │
  data-collector ──► data/raw/<version>/
       │
  data-processor ──► data/processed/<version>/ + data/metadata/<version>.json
       │          ├─► artifacts/bm25_v1/
       │          └─► artifacts/specter2_index_v1/ ──load──► ChromaDB  (collection specter2_index_v1__<version>)
       │                                                        │
  api-service :8000  ◄── BM25 (in process) + SPECTER2 query encoder + ChromaDB ──┘
       │
  frontend-app :3000           model-training ──► experiments/   (on demand)
```

## Service layout
Each service follows the template's layout:
```
src/<service-name>/
├── Dockerfile
├── pyproject.toml            # dependencies, managed with uv (uv.lock committed)
├── README.md
├── src/<package>/            # source code
└── tests/
```
`frontend-app` uses `package.json` and `package-lock.json` instead of uv.

**Shared code.** The retrieval library `paperlens_retrieval` lives in `data-processor`, and `api-service` and
`model-training` install it as a uv path dependency. Those three images therefore build with `./src` as the
context; the template uses each service's own folder. `data-collector` builds from its own folder, as in the
template.

## Quick start
Prerequisites: Docker with Compose v2 (Windows: Docker Desktop on WSL2, see
[docs/docker_testing.md §0](docs/docker_testing.md)).
```bash
cp .env.example .env               # then set OPENALEX_API_KEY (free key, needed for a fresh data pull)
docker compose up --build -d       # chromadb, data-collector -> data-processor -> api-service -> frontend-app
docker compose ps                  # wait until api-service is "healthy" (about 1-2 min on a warm run)
```
Then open the web app at **http://localhost:3000**. `frontend-app` starts only after `api-service` is healthy.
Port 8000 is the API (JSON only), not the web app.

| Service | Address |
|---|---|
| Web app (`frontend-app`) | http://localhost:3000 |
| API (`api-service`) | http://localhost:8000 (OpenAPI docs: `/docs`) |
| ChromaDB (`chromadb`) | http://localhost:8001 |

**Frontend dev server (hot reload):** with the stack running in Docker, run the Vite dev server against the same
API and open http://localhost:5173:
```bash
cd src/frontend-app
npm install
npm run dev          # real API at http://localhost:8000; `npm run dev:mock` needs no backend
```
The Docker image bakes the API address in at build time from `PAPERLENS_API_BASE`, so rebuild `frontend-app`
after changing it or `API_PORT`. More in [src/frontend-app/README.md](src/frontend-app/README.md).

**Common commands:**
```bash
docker compose exec api-service python -m paperlens_api.smoke     # end-to-end API check
docker compose run --rm model-training evaluate                   # baseline_v1 (also: bias, benchmark)
docker compose run --rm data-processor search "citation recommendation" --method hybrid
docker compose logs -f api-service                                # follow logs
docker compose down                                               # stop everything
docker compose down -v                                            # stop and delete the ChromaDB volume
```

**Cold vs warm runs:**
- **Cold run:** a fresh clone with an empty `data/` pulls about 20k works (needs `OPENALEX_API_KEY`) and encodes
  them with SPECTER2 on CPU. The encoding takes 15 minutes to over an hour depending on the CPU (the log prints
  `encoded N/19549` every 3,200 papers). Use a GPU to cut this to a few minutes (below).
- **Warm run:** every finished step is reused, so it takes seconds. Each step checks its outputs against their
  sha256 manifests.

**Encoding on a GPU:** the Docker images ship CPU-only PyTorch, but the SPECTER2 index can be built on the host
with an NVIDIA GPU, because `artifacts/` is a shared host folder. The data-processor reuses any index that
matches the corpus. Needs [uv](https://docs.astral.sh/uv/) and an NVIDIA driver that supports CUDA 13.0.
```bash
docker compose up --build -d data-collector       # pull + wait for it to exit (skip if data/ is already pulled)
docker compose stop data-processor                # if it is already encoding on CPU (nothing is lost)
uv run --project src/data-processor --extra cu130 python -m paperlens_processor preprocess
uv run --project src/data-processor --extra cu130 python -m paperlens_processor index --device cuda
docker compose up --build -d                      # data-processor logs "up to date -- skipping", loads ChromaDB
```
Run these from the repo root: `data/` and `artifacts/` are resolved from the current folder. Check that the log
says `SPECTER2 loaded on cuda`. The first `uv run` installs CUDA PyTorch (a few GB).

## Configuration
All configuration comes from environment variables; `.env.example` documents each one. Compose reads `.env`.
`OPENALEX_API_KEY` reaches only `data-collector`. **Never commit `.env`** or credentials; keep any future GCP
service-account key outside the repository.

| Variable | Used by | Default |
|---|---|---|
| `OPENALEX_API_KEY`, `OPENALEX_MAILTO` | data-collector | none (key required for a fresh pull) |
| `PAPERLENS_DATASET_VERSION` | all | `openalex_nlp_v1` |
| `PAPERLENS_VECTOR_STORE` | data-processor, api-service, model-training | `chroma` in compose; `exact` (in process) for local uv runs |
| `PAPERLENS_RANKING_METHOD` | api-service | `hybrid` |
| `API_PORT`, `FRONTEND_PORT`, `CHROMA_PORT` | host ports | 8000, 3000, 8001 |

**Differences from the template, and why:**

| Template | PaperLens | Why |
|---|---|---|
| PostgreSQL | not used | Paper metadata is a versioned parquet snapshot plus a sha256 manifest; nothing is written at runtime. A relational store would add state without a use yet. |
| ChromaDB `latest`, `/api/v1/heartbeat` | pinned `1.5.9`, `/api/v2` heartbeat | Reproducible builds. Chroma 1.x removed the v1 API and has no `curl`, so the healthcheck uses bash. |
| `.gitignore` drops `*.json` and `uv.lock` | both committed | The manifests version every dataset, index and experiment; the lock files make builds reproducible. |
| Source mounted into containers (`./src/api-service:/app`) | images are self-contained | The images run exactly what was built and tested. |
| `mcp-server` in compose | `mcp-service` is a placeholder | No code yet; it is added to compose when it has some. |

## Adding a service
1. Create `src/<service-name>/` with the layout above.
2. Add it to `docker-compose.yml` with `container_name: paperlens-<name>` and `networks: [paperlens-network]`.

## Documentation
- **Retrieval method:** [docs/retrieval_core.md](docs/retrieval_core.md) covers the data pipeline, BM25,
  SPECTER2 + ChromaDB, hybrid fusion, versioning, results, and local development with uv on a GPU.
- **API:** [docs/api_contract.md](docs/api_contract.md) (contract) and [docs/api.md](docs/api.md) (run, test, design).
- **App design:** [docs/app_design.md](docs/app_design.md): MS1 mock-up → MS2 wireframe → screenshots.
- **Docker tests:** [docs/docker_testing.md](docs/docker_testing.md): warm, cold, API and frontend runs.
- **Feedback response:** [docs/ms1_feedback_response.md](docs/ms1_feedback_response.md): scope, updates, graph,
  evaluation, bias.
- **Slides:** [docs/slides/](docs/slides/).

## Milestone 2 deliverables

**Track.** PaperLens is a retrieval system, not an LLM-generation app, so we follow the "vision / other
modalities" track (deliverable 4). The LLM-track items still have counterparts here:
- **Vector database:** ChromaDB, holding the SPECTER2 document vectors (HNSW, cosine). It returns 99.9% of the
  exact top-100 on our corpus.
- **Chunking:** one chunk per paper, title + abstract, at most 512 tokens; only 0.1% of papers are truncated.
  Our queries and labels are paper-level, so splitting abstracts further would add nothing to measure.
- **Retrieval flow:** shown below, from query to retrieved papers.

| # | Deliverable | Where | Status |
|---|---|---|---|
| 1 | Environment setup documentation | [docs/docker_testing.md §0](docs/docker_testing.md) (WSL2, Docker Desktop, memory); uv setup in [docs/retrieval_core.md](docs/retrieval_core.md) | ✅ |
| 1 | Screenshot of running instances | [docs/screenshots/](docs/screenshots/): containers, app, API | ✅ |
| 2 | Dockerfiles + build instructions | `src/*/Dockerfile`; this README; [docs/docker_testing.md](docs/docker_testing.md) | ✅ |
| 2 | `pyproject.toml` (uv) per container | `src/{data-collector,data-processor,model-training,api-service}/pyproject.toml` + `uv.lock` | ✅ |
| 2 | `docker-compose.yml`, one command | `docker compose up --build` | ✅ verified 2026-10-16 |
| 2 | Data and version tracking | dataset manifests with sha256 ([data/metadata/](data/metadata/)); index manifests that refuse a mismatched dataset; ChromaDB collection named by index and dataset version, verified against the embeddings' sha256; Hugging Face models pinned to exact commits; `PAPERLENS_DATASET_VERSION` names the version every container uses | ✅ |
| 2 | Pipeline documentation + exact run steps | this README, each service's README, [docs/retrieval_core.md](docs/retrieval_core.md) | ✅ |
| 2 | Evidence end to end: logs + sample input → output | [logs/](logs/), [docs/screenshots/docker_running_instances.txt](docs/screenshots/docker_running_instances.txt), [experiments/baseline_v1/sample_queries.md](experiments/baseline_v1/sample_queries.md) | ✅ |
| 3 | LLM track (RAG) | not our track; see "Track" above | n/a |
| 4 | Containerized ingestion + preprocessing | [src/data-collector](src/data-collector), [src/data-processor](src/data-processor) | ✅ |
| 4 | Baseline model adaptation: datasets, hyperparameters, model versions | [src/model-training](src/model-training/README.md), [docs/retrieval_core.md](docs/retrieval_core.md) Steps 2–4, `artifacts/*/manifest.json` | ✅ |
| 4 | Experiment logs, early results, next iteration | [experiments/](experiments/) (`baseline_v1`, `bias_v1`, `content_v1`); next steps in [docs/ms1_feedback_response.md §6](docs/ms1_feedback_response.md) | ✅ |
| 5 | Mock-up / wireframe + working app skeleton (UI ↔ backend) | [docs/app_design.md](docs/app_design.md) | ✅ |
| — | Response to the MS1 feedback | [docs/ms1_feedback_response.md](docs/ms1_feedback_response.md) | ✅ |
| — | Slides | [docs/slides/](docs/slides/) | ✅ |

**End-to-end retrieval example.** Input `POST /api/v1/searches {"query": "10.48550/arxiv.2312.07559"}`
returns, from `docker compose exec api-service python -m paperlens_api.smoke` (SPECTER2 vectors from ChromaDB):
```
1. [exact]   PaperQA: Retrieval-Augmented Generative Agent for Scientific Research
2. [related] Language agents achieve superhuman synthesis of scientific knowledge
3. [related] Synthesizing scientific literature with retrieval-augmented language models
4. [related] CLAPnq : Cohesive Long-form Answers from Passages in Natural Questions for RAG s...
5. [related] Exploring RAG Solutions to Reduce Hallucinations in LLMs
```
Each card carries `semantic_similarity` and `keyword_score`; `meta.ranking_policy_version` is `retrieval_policy_v2`.
Server time in Docker on a laptop CPU:
- DOI search: about 8 ms.
- Free-text search: 60–160 ms, mostly SPECTER2 encoding the query on CPU.

**Tests** (2026-10-16): 85 pass.

| Service | Tests | Notes |
|---|---|---|
| data-collector | 3 | |
| data-processor | 22 | includes a live ChromaDB round trip |
| model-training | 5 | |
| api-service | 49 | includes the tests on the real indexes |
| frontend-app | 6 | vitest |
