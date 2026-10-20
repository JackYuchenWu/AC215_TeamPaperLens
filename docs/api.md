# PaperLens API (`src/api-service`)

FastAPI service (package `paperlens_api`) implementing [api_contract.md](api_contract.md) on top of the retrieval
library `paperlens_retrieval` (see [retrieval_core.md](retrieval_core.md)). The frontend talks only to this API.

## Run

Docker:
```bash
docker compose up --build
docker compose exec api-service python -m paperlens_api.smoke   # end-to-end check
```
The API starts after the data-processor finishes and is healthy once the corpus, BM25, the vector store and the
SPECTER2 query encoder are loaded. Docs at http://localhost:8000/docs, schema at `/openapi.json`.

Locally with uv, from the repo root (`--extra cpu` without an NVIDIA GPU). Local runs default to
`PAPERLENS_VECTOR_STORE=exact`, so ChromaDB is not needed.
```bash
uv run --project src/api-service --extra cu130 uvicorn paperlens_api.main:app --port 8000
uv run --project src/api-service --extra cu130 python -m paperlens_api.smoke
uv run --project src/api-service --extra cu130 pytest src/api-service
```
The API installs `src/data-processor` as a non-editable path dependency, so later changes to the retrieval code
are not picked up automatically. If you see e.g. `No module named 'paperlens_retrieval.fusion'`, reinstall it once:
```bash
uv run --project src/api-service --extra cu130 --reinstall-package paperlens-data-processor pytest src/api-service
```
Docker images are built fresh and are not affected.

## Settings

All optional environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `PAPERLENS_RANKING_METHOD` | `hybrid` | `hybrid`, `specter2` or `bm25`; reported as `meta.ranking_method` |
| `PAPERLENS_VECTOR_STORE` | `exact` (`chroma` in Docker) | where SPECTER2 vectors are searched; Chroma at `CHROMA_HOST`:`CHROMA_PORT` |
| `PAPERLENS_DEVICE` | `auto` (`cpu` in Docker) | device for query encoding |
| `PAPERLENS_CORS_ORIGINS` | `*` | comma-separated allowed origins |
| `PAPERLENS_SEARCH_TTL_SECONDS` | `1800` | search expiry (contract: 30 minutes) |
| `PAPERLENS_SEARCH_STORE_CAPACITY` | `10000` | active searches before `503 search_capacity_exceeded` |
| `PAPERLENS_PDF_TIMEOUT_SECONDS` | `20` | upstream PDF timeout before `504 pdf_timeout` |
| `PAPERLENS_PDF_MAX_BYTES` | 50 MB | larger PDFs return `502 pdf_upstream_error` |
| `PAPERLENS_DATA_DIR`, `PAPERLENS_ARTIFACTS_DIR`, `PAPERLENS_MODEL_DIR`, `PAPERLENS_LOG_DIR` | repo folders | `/data`, `/artifacts`, `/models`, `/logs` in Docker |

Each request is logged (request id, path, status, time) to stdout and `logs/api_<timestamp>.log`. Every response
has an `X-Request-ID` header matching the body's `request_id`.

## How a search is answered (`retrieval_policy_v2`)

Default ranking is hybrid: reciprocal rank fusion of the SPECTER2 and BM25 top-100 lists (weights 0.6 / 0.4,
m = 60), following Basseri, Protopapas et al. (2026). It was best on long-tail NDCG@10 in `experiments/content_v1`
without raising the share of famous papers, and uses no citation-count or graph signals. Cards keep the component
scores they have (`semantic_similarity`, `keyword_score`). `retrieval_policy_v1` (MS2 until 15 Oct) was SPECTER2
only; `PAPERLENS_RANKING_METHOD=specter2` reproduces it.

| Query | Detected as | Results |
|---|---|---|
| `10.48550/arxiv.2312.07559`, `doi:10…`, `https://doi.org/10…` | `doi` | the paper first, then up to 99 papers nearest its stored SPECTER2 vector (`related`, `reference: seed_paper`); an unknown DOI returns `201` with no results and `doi_not_in_corpus` |
| `doi:` or `10.` that is not a valid DOI | | `422 invalid_doi` |
| a corpus title (case and punctuation ignored) | `exact_title` | one match: as for a DOI; several matches: all of them, then text retrieval (`retrieved`, `reference: query_text`), `seed_paper_id: null` |
| anything else (approximate title, idea, abstract) | `text` | hybrid BM25 + SPECTER2 (adhoc_query adapter under 25 words, proximity otherwise); `meta.query_truncated` is `true` past 512 tokens |

- At most 100 papers per search (`result_limit`), exact matches included. Ranks continue across batches.
- `semantic_similarity` is a cosine that bunches around 0.80–0.86, so the frontend shows rank order and treats
  the score as secondary.

## Design choices

- `download.available`: no explicit PDF URL was ingested, so a source counts as known when the open-access link is
  a PDF endpoint (`.pdf`, `/pdf`, `arxiv.org/pdf/`, `/download/`) or the DOI is an ACL Anthology DOI
  (`10.18653/v1/<id>` -> `https://aclanthology.org/<id>.pdf`). That covered 12,944 of 19,082 papers (67.8%). The
  endpoint checks the bytes are a PDF before sending; login-walled publisher pages return `502 pdf_upstream_error`.
- Searches live in memory in one process, so run one worker. After a restart the frontend gets
  `404 search_not_found` and searches again. A `search_id` embeds its creation time, so an old unknown id returns
  `410 search_expired`.
- Cursors are opaque base64 strings holding the search id and offset; replaying one returns the same batch.

## Tests (49)

| File | Checks |
|---|---|
| `tests/test_contract.py` (35) | every endpoint, field, key order, status and error code in the contract, against a small in-memory backend |
| `tests/test_pdf_source.py` (11) | PDF source rules on real corpus URL patterns, 300-character snippet limit |
| `tests/test_real_backend.py` (3) | real corpus and indexes on CPU: DOI, exact-title and text search, details; skipped if data isn't built |
| `python -m paperlens_api.smoke` | against a running server: health, DOI search, load more, text search, details, PDF download, error shape |

On a laptop CPU, DOI/title searches took 2–46 ms and free-text searches 28–71 ms; startup takes about 16 s until
`/health` is ready (about 50 s the first time torch is imported in a fresh environment).

## Next steps

- Dataset v2: accept missing `language` (the `en` filter drops BERT, so its DOI returns `doi_not_in_corpus`),
  keep merged duplicates' DOIs as aliases, and ingest `best_oa_location.pdf_url`.
- No rate limiting or PDF caching yet; searches would need Redis to be shared across workers.
