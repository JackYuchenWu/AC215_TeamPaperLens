# Data Collector

Pulls raw work records for a versioned dataset profile from the OpenAlex API into
`data/raw/<version>/pages/*.json.gz` (one page file per request, so an interrupted pull resumes). Cleaning and
indexing are done by [`data-processor`](../data-processor/README.md).

```bash
docker compose run --rm data-collector                                   # ingest openalex_nlp_v1
docker compose run --rm data-collector ingest --version openalex_nlp_v2

# locally, from the repo root
uv run --project src/data-collector python -m paperlens_data ingest --max-papers 2000 --version openalex_nlp_dev
uv run --project src/data-collector pytest src/data-collector
```

Options: `--version`, `--max-papers`, `--force` (re-download a finished pull). Dataset profiles (topics, years,
size, sort) are in `config.py`; changing one means a new dataset version.

Env vars (from `.env`, see `.env.example`):
- `OPENALEX_API_KEY`: required for a fresh pull (OpenAlex refuses cursor paging past page 1 without a key).
- `OPENALEX_MAILTO`: optional.
- `PAPERLENS_DATA_DIR`, `PAPERLENS_LOG_DIR`: default `data` and `logs` (`/data`, `/logs` in the container).

Output: `data/raw/<version>/pages/` and `ingest_manifest.json` (config, work and page counts, cost, timing).
