# API Service

FastAPI gateway for PaperLens. It runs on port 8000 and implements the contract in
[`docs/api_contract.md`](../../docs/api_contract.md). Search uses the retrieval library from
[`data-processor`](../data-processor/README.md) (a uv path dependency): BM25 in process, and SPECTER2 query
encoding in process with document vectors from **ChromaDB**.

| Endpoint | Purpose |
|---|---|
| `GET /health` | readiness of the dataset, BM25, the SPECTER2 vectors in ChromaDB, the query encoder and the search store |
| `POST /api/v1/searches` | detect DOI, exact title or free text, then rank (default `retrieval_policy_v2` = hybrid BM25 + SPECTER2) |
| `GET /api/v1/searches/{id}/results` | cursor pages over the 100 kept results |
| `GET /api/v1/papers/{id}` | paper details |
| `GET /api/v1/papers/{id}/download` | open-access PDF proxy |

## Run
```bash
docker compose up --build api-service  # from the repo root; runs chromadb, data-collector and data-processor first
docker compose exec api-service python -m paperlens_api.smoke
```
Locally with uv: [`docs/api.md`](../../docs/api.md). It covers settings, tests, the stale-package note, and how a
search is answered.

## Layout
```
src/paperlens_api/  main.py (app, routes, errors) · backend.py (retrieval + hybrid fusion) · search.py (query
                    detection, cards) · store.py (30-min search store) · cards.py · pdf.py · config.py · smoke.py
tests/              contract tests on a fake backend + tests on the real indexes (skipped if not built)
Dockerfile          build context is src/ (needs ../data-processor and ../data-collector)
```

**Environment:**

| Variable | Meaning |
|---|---|
| `PAPERLENS_VECTOR_STORE` | `chroma` in compose. Locally `exact` is the default and needs no server. |
| `CHROMA_HOST`, `CHROMA_PORT` | where ChromaDB is (`chromadb:8000` inside compose) |
| `PAPERLENS_RANKING_METHOD` | `hybrid` (default), `specter2` or `bm25` |

All settings are listed in [`docs/api.md`](../../docs/api.md).
