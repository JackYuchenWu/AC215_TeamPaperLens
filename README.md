# PaperLens

AC215 project by Ryan Lu, Zongmian Wu, Sijia Zhao, James Yan and Jack Wu.

PaperLens finds related NLP papers. You can give it a DOI, a paper title, or just a piece of text such as an
abstract or a rough idea. We care most about papers that are relevant but easy to miss with keyword search or
when results are sorted by popularity.


## Status

| Component | Location | Status |
|---|---|---|
| OpenAlex ingestion and preprocessing | `services/data_pipeline` | `openalex_nlp_v1` has 19,082 papers and 734k citation edges. `openalex_nlp_v2` is set up but not pulled yet; it covers all NLP-topic works, keeps works with no language tag, and adds PDF links and DOI aliases. |
| Retrieval | `services/retrieval` | BM25, SPECTER2, general dense encoders (bge-large, Qwen3-Embedding-0.6B) and hybrid rank fusion |
| Evaluation | `services/retrieval`, `experiments/` | `content_v1` is the current evaluation, on a survey benchmark and a citation benchmark. Qwen3-Embedding-0.6B does best so far (+0.027 long-tail NDCG@10 over SPECTER2). `baseline_v1` is from MS2 and `bias_v1` backs up the feedback response. |
| API (FastAPI) | `services/api` | Implements `docs/api_contract.md` and ranks with the hybrid (`retrieval_policy_v2`). |
| Frontend (React + Vite) | `services/frontend` | Runs against the API (`npm run dev`) or a mock (`npm run dev:mock`) |
| Docker Compose pipeline | `docker-compose.yml` | data-pipeline -> indexer -> api, plus an optional evaluate step. No frontend container yet. |

## Running it

```bash
docker compose up --build              # OpenAlex -> corpus -> indexes -> API on http://localhost:8000 (docs at /docs)
docker compose exec api python -m paperlens_api.smoke   # end-to-end API check, in a second terminal
docker compose run --rm evaluate       # baseline experiment
```

A fresh OpenAlex pull needs a free API key from https://openalex.org/settings/api. Since October 2026 OpenAlex
won't page past the first page of results without one. Put `OPENALEX_API_KEY=...` in a `.env` file next to
`docker-compose.yml`. Pulls that have already finished are reused and don't need the key.

To run things without Docker (uv, GPU), see [docs/retrieval_core.md](docs/retrieval_core.md), which also covers
versioning, schemas and results. The API is documented in [docs/api_contract.md](docs/api_contract.md) and
[docs/api.md](docs/api.md), the frontend in [services/frontend/README.md](services/frontend/README.md), and
[docs/docker_testing.md](docs/docker_testing.md) walks through testing the Docker setup step by step. The
[bias audit](experiments/bias_v1/report.md) and [content-first evaluation](experiments/content_v1/report.md)
explain why we changed scope after MS1. Our [proposal](docs/proposal/PaperLens%20Proposal.pdf), the
[course guidelines](docs/course/AC%20215%20Project%20Guidelines.md) and some
[old planning notes](docs/archive/Pre%20Project%20Outline.txt) are also in `docs/`.

## Layout

```
services/data_pipeline/   OpenAlex ingestion and preprocessing  (Dockerfile, pyproject.toml, uv.lock)
services/retrieval/       BM25, dense encoders, FAISS, fusion, evaluation (Dockerfile, pyproject.toml, uv.lock)
services/api/             FastAPI on top of the retrieval code  (Dockerfile, pyproject.toml, uv.lock)
services/frontend/        React + Vite web app                  (package.json)
data/metadata/            dataset version manifests (committed); data/raw and data/processed are git-ignored
artifacts/*/manifest.json index version manifests (committed); index binaries are git-ignored
experiments/              eval sets, metrics, reports, sample queries
logs/                     pipeline and API run logs (git-ignored)
docs/                     setup and API docs, proposal, course guidelines, old planning notes
```

Logs and Docker Desktop exports aren't committed. The recorded results live in the experiment reports, metrics,
eval sets and version manifests that are.
