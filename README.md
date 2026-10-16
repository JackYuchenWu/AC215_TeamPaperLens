# PaperLens: content-first discovery of related NLP papers

AC215 project. Ryan Lu, Zongmian Wu, Sijia Zhao, James Yan, Jack Wu.

PaperLens takes a paper's DOI, its title, or any text (an idea, an abstract) and returns related NLP papers,
with the aim of surfacing **relevant papers that keyword search and popularity would miss**.

## Research question (revised after the MS1 feedback)
> Do content-only hybrid retrieval methods, which Basseri, Protopapas et al. (2026) found effective for
> astrophysics citation recommendation, carry over to related-paper discovery in NLP? And how much popularity
> bias does each retrieval signal introduce?

**Why the question changed.** The MS1 plan ranked papers with citation-graph features. Our own measurements
(`experiments/bias_v1`) showed that citation-derived labels reward popularity:
- re-ranking by citation count alone raised NDCG@10 by 37% without retrieving better content;
- so citation features could not be validated that way.

PaperLens is therefore content-first:
- **Ranking:** hybrid BM25 + dense retrieval.
- **Graph signals:** only for auditing bias.
- **Evaluation:** popularity-aware. The primary metric is **long-tail NDCG@10**, measured on relevant papers
  outside the 10% most cited, plus the share of famous papers in the top 10.

Full reasoning: [docs/ms1_feedback_response.md](docs/ms1_feedback_response.md).

## Status
| Component | Location | Status |
|---|---|---|
| OpenAlex ingestion + preprocessing | `services/data_pipeline` | `openalex_nlp_v1`: 19,082 papers, 734k citation edges. `openalex_nlp_v2` profile ready: all NLP-topic works, missing-language works kept, PDF links, DOI aliases. |
| Retrieval | `services/retrieval` | BM25, SPECTER2, general-purpose dense encoders (bge-large, Qwen3-Embedding-0.6B), **hybrid rank fusion** |
| Evaluation | `services/retrieval`, `experiments/` | `content_v1`: survey benchmark (expert-curated) + citation benchmark, time-aware, long-tail and exposure metrics, popularity control. Best so far: Qwen3-Embedding-0.6B (alone or fused with BM25), +0.027 long-tail NDCG@10 over SPECTER2. Earlier: `baseline_v1` (MS2), `bias_v1` (feedback evidence). |
| PaperLens API (FastAPI) | `services/api` | implements `docs/api_contract.md`; ranking `retrieval_policy_v2` = hybrid |
| Frontend (React + Vite, nginx) | `services/frontend` | container on http://localhost:3000; also `npm run dev` (real API) or `npm run dev:mock` |
| Docker Compose pipeline | `docker-compose.yml` | data-pipeline → indexer → api → frontend in one command (→ evaluate) |

## Run
Prerequisites: Docker Desktop with Compose v2 (Windows: WSL2 backend; see
[docs/docker_testing.md §0](docs/docker_testing.md)).
```bash
cp .env.example .env                   # then set OPENALEX_API_KEY (free key, needed for a fresh data pull)
docker compose up --build              # OpenAlex -> corpus -> indexes -> API :8000 (/docs) -> web app :3000
docker compose exec api python -m paperlens_api.smoke   # end-to-end API check (second terminal)
docker compose run --rm evaluate       # baseline experiment
docker compose down                    # stop
```
- **Open the app** at http://localhost:3000 once `docker compose ps` shows the api as `healthy`.
- **OpenAlex key:** get a free key at https://openalex.org/settings/api. Since October 2026, OpenAlex refuses
  cursor paging past the first page without one. A pull that already finished is reused and needs no key.
  `.env` is git-ignored; never commit it.
- **Frontend:** [services/frontend/README.md](services/frontend/README.md). Design (MS1 mock-up → MS2 wireframe →
  screenshots): [docs/app_design.md](docs/app_design.md)
- **Local development without Docker (uv, GPU), versioning, schemas and results:**
  [docs/retrieval_core.md](docs/retrieval_core.md)
- **Response to MS1 feedback (scope, updates, graph, evaluation, bias):**
  [docs/ms1_feedback_response.md](docs/ms1_feedback_response.md), with evidence in `experiments/bias_v1/` and
  `experiments/content_v1/`
- **API contract:** [docs/api_contract.md](docs/api_contract.md)
- **API run, test and design notes:** [docs/api.md](docs/api.md)
- **Step-by-step Docker test procedure:** [docs/docker_testing.md](docs/docker_testing.md)

## Layout
```
services/data_pipeline/   OpenAlex ingestion + preprocessing  (Dockerfile, pyproject.toml, uv.lock)
services/retrieval/       BM25, dense encoders, FAISS, fusion, evaluation (Dockerfile, pyproject.toml, uv.lock)
services/api/             FastAPI over the retrieval core     (Dockerfile, pyproject.toml, uv.lock)
services/frontend/        React + Vite web app, nginx image   (Dockerfile, package.json, package-lock.json)
data/metadata/            dataset version manifests (committed); data/raw + data/processed are git-ignored
artifacts/*/manifest.json index version manifests (committed); index binaries are git-ignored
experiments/              eval sets, metrics, reports, sample queries
logs/                     pipeline and API run logs (MS2 evidence; force-added, logs/ is git-ignored)
docker_desktop_logs/      Docker Desktop exports from the first Docker tests (10/09)
docs/                     documentation; docs/screenshots (running instances), docs/design (mock-up, wireframe),
                          docs/slides (presentation), docs/course (proposal, guidelines, planning notes)
.env.example              environment template (copy to .env)
```

## Milestone 2 deliverables

**Track.** PaperLens is a retrieval system, not an LLM-generation app, so we follow the "vision / other
modalities" track (deliverable 4). The LLM-track items still have counterparts here:
- **Vector database:** FAISS, one exact `IndexFlatIP` per encoder.
- **Chunking:** one chunk per paper, title + abstract, at most 512 tokens. Only 0.1% of papers are truncated.
  Abstracts are short, and our queries and labels are paper-level, so splitting them further would add nothing
  to measure.
- **Retrieval flow:** documented below with an example input and output.

| # | Deliverable | Where | Status |
|---|---|---|---|
| 1 | Environment setup documentation | [docs/docker_testing.md §0](docs/docker_testing.md) (WSL2, Docker Desktop, memory); uv setup in [docs/retrieval_core.md](docs/retrieval_core.md) | ✅ |
| 1 | Screenshot of running instances | [docs/screenshots/docker_running_instances.png](docs/screenshots/docker_running_instances.png) (+ `.txt`), app and API screenshots in [docs/screenshots/](docs/screenshots/) | ✅ |
| 2 | Dockerfiles + build instructions | `services/{data_pipeline,retrieval,api,frontend}/Dockerfile`; [docs/docker_testing.md](docs/docker_testing.md) | ✅ |
| 2 | `pyproject.toml` (uv) per container | `services/{data_pipeline,retrieval,api}/pyproject.toml` + `uv.lock`; the frontend uses `package.json` + `package-lock.json` | ✅ |
| 2 | `docker-compose.yml`, one command | `docker compose up --build`: data-pipeline → indexer → api → frontend | ✅ verified 2026-10-16 |
| 2 | Data and version tracking | dataset manifest with sha256 ([data/metadata/](data/metadata/)); index manifests (`artifacts/*/manifest.json`) that refuse a mismatched dataset; Hugging Face models pinned to exact commits; eval sets frozen per dataset version; `PAPERLENS_DATASET_VERSION` in compose names the version every container uses. See [docs/retrieval_core.md → Versioning](docs/retrieval_core.md). | ✅ |
| 2 | Pipeline documentation + exact run steps | this README, [docs/retrieval_core.md](docs/retrieval_core.md), [docs/api.md](docs/api.md) | ✅ |
| 2 | Evidence end to end: logs + sample input → output | [logs/](logs/), [docs/screenshots/docker_running_instances.txt](docs/screenshots/docker_running_instances.txt) (smoke `PASS`), [experiments/baseline_v1/sample_queries.md](experiments/baseline_v1/sample_queries.md) | ✅ |
| 3 | LLM track (RAG) | not our track; see "Track" above | n/a |
| 4 | Containerized ingestion + preprocessing | [services/data_pipeline](services/data_pipeline) | ✅ |
| 4 | Baseline model adaptation: datasets, hyperparameters, model versions | pretrained BM25, SPECTER2 + adapters, bge-large, Qwen3-Embedding-0.6B, hybrid fusion: [docs/retrieval_core.md](docs/retrieval_core.md) Steps 2–4 and `artifacts/*/manifest.json` | ✅ |
| 4 | Experiment logs, early results, next iteration | [experiments/baseline_v1](experiments/baseline_v1), [experiments/bias_v1](experiments/bias_v1), [experiments/content_v1](experiments/content_v1); next steps in [docs/ms1_feedback_response.md §6](docs/ms1_feedback_response.md) | ✅ |
| 5 | Mock-up / wireframe + working app skeleton (UI ↔ backend) | [docs/app_design.md](docs/app_design.md): MS1 mock-up, MS2 wireframe, what changed and why, screenshots of the running app | ✅ |
| — | Response to the MS1 feedback | [docs/ms1_feedback_response.md](docs/ms1_feedback_response.md) | ✅ |
| — | Slides | [docs/slides/](docs/slides/) | ✅ |

**End-to-end retrieval example.** Input `POST /api/v1/searches {"query": "10.48550/arxiv.2312.07559"}`
returns, from `docker compose exec api python -m paperlens_api.smoke`:
```
1. [exact]   PaperQA: Retrieval-Augmented Generative Agent for Scientific Research
2. [related] Language agents achieve superhuman synthesis of scientific knowledge
3. [related] Synthesizing scientific literature with retrieval-augmented language models
4. [related] CLAPnq : Cohesive Long-form Answers from Passages in Natural Questions for RAG s...
5. [related] Exploring RAG Solutions to Reduce Hallucinations in LLMs
```
Each card carries `semantic_similarity` and `keyword_score`; `meta.ranking_policy_version` is `retrieval_policy_v2`.

**Tests:** `pytest` passes in every Python service on 2026-10-16:

| Service | Result |
|---|---|
| data_pipeline | 8 passed |
| retrieval | 13 passed |
| api | 49 passed, including the tests on the real indexes |
