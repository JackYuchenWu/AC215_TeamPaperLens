# Data Collector

Pulls raw work records for one versioned NLP dataset profile from the OpenAlex REST API into
`data/raw/<version>/pages/*.json.gz`. One gzip'd page is written per request, so an interrupted pull resumes.
Cleaning, deduplication and indexing happen in [`data-processor`](../data-processor/README.md).

```bash
docker compose run --rm data-collector                      # profile openalex_nlp_v1 (20k most-cited works)
docker compose run --rm data-collector ingest --version openalex_nlp_v2

# locally, from the repo root
uv run --project src/data-collector python -m paperlens_data ingest --max-papers 2000 --version openalex_nlp_dev
uv run --project src/data-collector pytest src/data-collector
```

| Module | Purpose |
|---|---|
| `config.py` | `DatasetConfig` and named profiles (`openalex_nlp_v1`, `openalex_nlp_v2`): topics, years, types, size, sort. **Changing it means a new dataset version.** Shared with the processor, which records it in the dataset manifest. |
| `ingest.py` | Cursor-paged pull with retry and backoff, a budget check, and resumable page files. Finished pulls are skipped. |
| `versioning.py` | sha256 and git-commit helpers for manifests |

**Environment** (from `.env`, see `.env.example`):

| Variable | Default / meaning |
|---|---|
| `OPENALEX_API_KEY` | **Required for a fresh pull.** Since October 2026 OpenAlex refuses cursor paging past page 1 without a free key. |
| `OPENALEX_MAILTO` | optional, sent to OpenAlex |
| `PAPERLENS_DATA_DIR` | default `data` (`/data` in the container) |
| `PAPERLENS_LOG_DIR` | default `logs` (`/logs` in the container) |

**Output:** `data/raw/<version>/pages/` plus `ingest_manifest.json`, which records the config, the number of
works and pages, the cost and the timing.
