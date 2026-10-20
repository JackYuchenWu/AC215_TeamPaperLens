# API Service

FastAPI backend on port 8000 implementing [`docs/api_contract.md`](../../docs/api_contract.md). It uses the
retrieval library from [`data-processor`](../data-processor/README.md): BM25 and SPECTER2 query encoding run in
process, document vectors come from ChromaDB, and the default ranking is hybrid (`retrieval_policy_v2`).

Endpoints: `GET /health`, `POST /api/v1/searches`, `GET /api/v1/searches/{id}/results`,
`GET /api/v1/papers/{id}`, `GET /api/v1/papers/{id}/download` (open-access PDF proxy). Interactive docs at
http://localhost:8000/docs.

```bash
docker compose up --build api-service     # also runs chromadb, data-collector and data-processor
docker compose exec api-service python -m paperlens_api.smoke

# locally, from the repo root (--extra cpu without an NVIDIA GPU)
uv run --project src/api-service --extra cu130 uvicorn paperlens_api.main:app --port 8000
uv run --project src/api-service --extra cu130 pytest src/api-service
```

Tests in `tests/` check the contract on a fake backend; `test_real_backend.py` is skipped if the indexes
aren't built.

Env vars:
- `PAPERLENS_VECTOR_STORE`: `chroma` in compose, `exact` locally (no server needed).
- `CHROMA_HOST`, `CHROMA_PORT`: `chromadb:8000` inside compose.
- `PAPERLENS_RANKING_METHOD`: `hybrid` (default), `specter2` or `bm25`.
- `PAPERLENS_CORS_ORIGINS`: default `*`.

Other settings (device, search TTL, PDF limits) are in `src/paperlens_api/config.py` and
[`docs/api.md`](../../docs/api.md).
