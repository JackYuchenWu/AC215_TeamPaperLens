# PaperLens API (`services/api`)

FastAPI service that implements the contract in [api_contract.md](api_contract.md) on top of the retrieval core
(`paperlens_retrieval`). The frontend talks only to this API.

```
browser ──► frontend ──HTTP──► api (FastAPI, :8000) ──► paperlens_retrieval (corpus, BM25, SPECTER2/FAISS)
                                   │                          ▲
                                   └── in-memory search store │ data/, artifacts/, models/ (bind mounts)
```

## Run it

**Docker (the MS2 one-command path):**
```bash
docker compose up --build
```
- **Startup order:** the API starts after the indexer finishes. It is healthy once the corpus, both indexes and
  SPECTER2 are loaded, which takes about 16 s on CPU.
- **Docs:** interactive docs are at http://localhost:8000/docs; the raw schema is at `/openapi.json`.
- **End-to-end check:**
  ```bash
  docker compose exec api python -m paperlens_api.smoke
  ```

**Locally with uv** (from the repo root; use `--extra cpu` on machines without an NVIDIA GPU):
```bash
uv run --project services/api --extra cu130 uvicorn paperlens_api.main:app --port 8000
```
```bash
uv run --project services/api --extra cu130 python -m paperlens_api.smoke
```
```bash
uv run --project services/api --extra cu130 pytest services/api
```
The API installs `services/retrieval` as a regular (non-editable) path dependency, so later changes to the
retrieval code are not picked up automatically. If you see an error like
`No module named 'paperlens_retrieval.fusion'`, refresh the installed copy once:
```bash
uv run --project services/api --extra cu130 --reinstall-package paperlens-retrieval pytest services/api
```
Docker images are built fresh each time and aren't affected.

**Settings** (environment variables, all optional):

| Variable | Default | Meaning |
|---|---|---|
| `PAPERLENS_RANKING_METHOD` | `hybrid` | `hybrid`, `specter2` or `bm25`; reported as `meta.ranking_method` |
| `PAPERLENS_DEVICE` | `auto` (`cpu` in Docker) | Where SPECTER2 encodes queries |
| `PAPERLENS_CORS_ORIGINS` | `*` | Comma-separated allowed origins, e.g. `http://localhost:5173` |
| `PAPERLENS_SEARCH_TTL_SECONDS` | `1800` | Search expiry (contract: 30 minutes) |
| `PAPERLENS_SEARCH_STORE_CAPACITY` | `10000` | Active searches before `503 search_capacity_exceeded` |
| `PAPERLENS_PDF_TIMEOUT_SECONDS` | `20` | Upstream PDF timeout before `504 pdf_timeout` |
| `PAPERLENS_PDF_MAX_BYTES` | 50 MB | Larger PDFs return `502 pdf_upstream_error` |
| `PAPERLENS_DATA_DIR`, `PAPERLENS_ARTIFACTS_DIR`, `PAPERLENS_MODEL_DIR`, `PAPERLENS_LOG_DIR` | repo folders | Set to `/data`, `/artifacts`, `/models`, `/logs` in Docker |

Each request is logged with its `request_id`, path, status and time to stdout and `logs/api_<timestamp>.log`.
Every response carries an `X-Request-ID` header that matches the body's `request_id`.

## How a search is answered (`retrieval_policy_v2`)

Since 15 Oct the default ranking is **hybrid**: reciprocal rank fusion of the SPECTER2 and BM25 top-100 lists (weights 0.6 / 0.4, m = 60), the recipe from Basseri, Protopapas et al. (2026). It is the best method on long-tail NDCG@10 in `experiments/content_v1` without raising the share of famous papers, and uses no citation-count or graph signals. Each card keeps the component scores it has (`semantic_similarity` and/or `keyword_score`). `retrieval_policy_v1` (MS2) was SPECTER2 only; set `PAPERLENS_RANKING_METHOD=specter2` to reproduce it.

| Query | Detected as | Results |
|---|---|---|
| `10.48550/arxiv.2312.07559`, `doi:10…`, `https://doi.org/10…` | `doi` | The exact paper first, then up to 99 papers nearest to its stored SPECTER2 embedding (`related`, `reference: seed_paper`). An unknown DOI returns `201` with no results and `doi_not_in_corpus`. |
| `doi:` or `10.` that isn't a valid DOI | — | `422 invalid_doi` |
| A title equal to a corpus title (case and punctuation ignored) | `exact_title` | One match: like a DOI. Several matches (5 short titles, e.g. *Neural CRF Parsing*): all exact matches, then text retrieval (`retrieved`, `reference: query_text`), with `seed_paper_id: null`. |
| Anything else (approximate title, idea, pasted abstract) | `text` | Hybrid: BM25 on the text, fused with SPECTER2 query encoding (the keyword adapter for under 25 words, the paper adapter otherwise). `meta.query_truncated` is `true` past 512 tokens. |

- At most 100 papers are kept per search (`result_limit`), exact matches included. Ranks continue across batches.
- `metrics.semantic_similarity` is a cosine. It bunches around 0.80–0.86, so the frontend should show rank order
  and treat the score as secondary.

## Decisions the contract left open

- **Which PDFs count as available** (`download.available`). We did not ingest an explicit PDF URL, so the API
  calls a source "known" when:
  - the open-access link is a PDF endpoint (`.pdf`, `/pdf`, `arxiv.org/pdf/`, `/download/`), or
  - the DOI is an ACL Anthology DOI (`10.18653/v1/<id>` → `https://aclanthology.org/<id>.pdf`).

  That covers **12,944 of 19,082 papers (67.8%)**. Before sending, the download endpoint checks that the bytes
  really are a PDF. Publisher pages that require a login return `502 pdf_upstream_error`. A real arXiv download
  was verified (637 KB).
- **Searches live in memory in one process.** Run the API with **one worker**. A restart forgets active searches,
  and the frontend then gets `404 search_not_found` and searches again, as the contract says. A `search_id`
  embeds its creation time, so an unknown old id returns `410 search_expired` rather than `404`.
- **Cursors** are opaque base64 strings holding the search id and offset. Replaying a cursor returns the same
  batch.

## Tests (46 total)

| File | What it checks |
|---|---|
| `tests/test_contract.py` (33) | Every endpoint, field, key order, status code and error code in the contract, using a small in-memory backend (runs in under 1 s) |
| `tests/test_pdf_source.py` (10) | PDF source rules on real URL patterns from the corpus, and the 300-character snippet limit |
| `tests/test_real_backend.py` (3) | The real corpus and indexes on CPU: a DOI search returns 100 results in score order, plus exact-title search, text search and details. Skipped if the data isn't built. |
| `python -m paperlens_api.smoke` | Against a running server: health → DOI search → load more → text search → details → a real PDF download → error shape |

Measured on a laptop CPU through the real stack: DOI/title searches take 2–46 ms, free-text searches 28–71 ms,
and startup takes about 16 s until `/health` is ready (about 50 s the first time a fresh environment imports torch).

## What to add next, and what to check

**For the frontend (Person 5):**
- Wait for `GET /health` to return 200 before enabling search. On 503, show "preparing" and retry every few
  seconds.
- Keep `search_id` and `next_cursor` together. When `has_more` is false, stop.
- On `404 search_not_found` or `410 search_expired`, re-run the original query.
- Download: enable the button only when `download.available` is true. Treat 409, 502 and 504 as
  "open Read paper instead".
- Set `PAPERLENS_CORS_ORIGINS` to the frontend's origin instead of `*` before deploying.

**For integration (Person 4):**
- Add the frontend service with `depends_on: api: condition: service_healthy`.
- Run the smoke check after `docker compose up` and keep its output as MS2 evidence.
- Not yet verified: the `api` image has not been built under Docker. The uv install steps were run locally with
  the Dockerfile's exact folder layout and flags, so expect it to work. Record the image size once it is built.

**Data fixes (dataset v2):**
- **Papers with no language are excluded.** The `language:en` filter drops works whose language is missing in
  OpenAlex. That excludes **BERT** (31,944 citations), *Chain-of-Thought Prompting*, *InstructGPT* and 87 more
  papers with 14 or more citations, so searching BERT's DOI currently returns `doi_not_in_corpus`. Fix: accept
  `en` or missing language.
- **Only the winning DOI is kept.** When duplicates are merged, only the kept record's DOI stays searchable. Keep
  the merged records' DOIs as aliases.
- **No explicit PDF URL.** Ingest `best_oa_location.pdf_url` so `download.available` no longer depends on URL
  patterns.

**Ranking (MS3):**
- Rank fusion of BM25 and SPECTER2, then the citation-aware reranker. Bump `ranking_policy_version` and fill both
  `semantic_similarity` and `keyword_score`.
- "Why this paper?" explanations are not in the contract yet. Agree on a field, e.g. `card.explanation`, before
  building it.

**Operations:**
- Searches are held in memory, so they can't be shared across workers or restarts. Use Redis if the API is ever
  scaled out.
- There is no rate limiting yet.
- PDF downloads are proxied and not cached.
