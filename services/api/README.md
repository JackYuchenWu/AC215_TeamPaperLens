# PaperLens API (`services/api`)

A FastAPI service over the retrieval core (`services/retrieval`, installed as a uv path dependency). It
implements the contract in [`docs/api_contract.md`](../../docs/api_contract.md):

| Endpoint | Purpose |
|---|---|
| `GET /health` | readiness of the dataset, both indexes, the query encoder and the search store |
| `POST /api/v1/searches` | detect DOI, exact title or free text, then rank (default `retrieval_policy_v2` = hybrid BM25 + SPECTER2) |
| `GET /api/v1/searches/{id}/results` | cursor pages over the 100 kept results |
| `GET /api/v1/papers/{id}` | paper details |
| `GET /api/v1/papers/{id}/download` | open-access PDF proxy |

## Run
```bash
docker compose up --build api          # from the repo root; also runs data-pipeline and indexer first
docker compose exec api python -m paperlens_api.smoke
```
Locally with uv: [`docs/api.md`](../../docs/api.md). It covers settings, tests, the stale-package note, and how a
search is answered.

## Layout
```
src/paperlens_api/  main.py (app, routes, errors) · backend.py (retrieval + hybrid fusion) · search.py (query
                    detection, cards) · store.py (30-min search store) · cards.py · pdf.py · config.py · smoke.py
tests/              contract tests on a fake backend + tests on the real indexes (skipped if not built)
Dockerfile          build context is services/ (needs ../retrieval)
```
