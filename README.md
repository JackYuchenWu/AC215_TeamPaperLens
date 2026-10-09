# PaperLens: citation-aware hybrid retrieval for related NLP papers

AC215 project. Ryan Lu, Zongmian Wu, Sijia Zhao, James Yan, Jack Wu.

## Milestone 2 status
| Component | Location | Status |
|---|---|---|
| OpenAlex ingestion + preprocessing | `services/data_pipeline` | done: `openalex_nlp_v1`, 19,082 papers, 734k citation edges |
| BM25 baseline + evaluation | `services/retrieval` | done: `bm25_v1`, `experiments/baseline_v1` |
| SPECTER2 + FAISS vector search | `services/retrieval` | done: `specter2_index_v1` |
| Docker Compose pipeline | `docker-compose.yml` | data-pipeline → indexer (→ evaluate); api/frontend to be added |
| FastAPI backend + frontend | TBD | |

## Run
```bash
docker compose up --build              # OpenAlex -> corpus -> BM25 + SPECTER2 indexes
docker compose run --rm evaluate       # baseline experiment
```
Local development without Docker (uv, GPU), versioning, schemas and results:
**[docs/retrieval_core.md](docs/retrieval_core.md)**. Step-by-step Docker test procedure:
**[docs/docker_testing.md](docs/docker_testing.md)**.

## Layout
```
services/data_pipeline/   OpenAlex ingestion + preprocessing  (Dockerfile, pyproject.toml, uv.lock)
services/retrieval/       BM25, SPECTER2, FAISS, evaluation   (Dockerfile, pyproject.toml, uv.lock)
data/metadata/            dataset version manifests (committed); data/raw + data/processed are git-ignored
artifacts/*/manifest.json index version manifests (committed); index binaries are git-ignored
experiments/              eval sets, metrics, reports, sample queries
logs/                     pipeline run logs (MS2 evidence)
docs/                     documentation
```
