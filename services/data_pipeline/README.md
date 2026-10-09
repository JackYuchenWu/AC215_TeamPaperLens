# data_pipeline

OpenAlex → NLP corpus. Full documentation: [docs/retrieval_core.md](../../docs/retrieval_core.md#step-1-data-pipeline-servicesdata_pipeline).

```bash
# from the repo root
uv run --project services/data_pipeline python -m paperlens_data all            # ingest + preprocess
uv run --project services/data_pipeline python -m paperlens_data ingest --max-papers 2000 --version openalex_nlp_dev
uv run --project services/data_pipeline pytest services/data_pipeline
```

| Module | Purpose |
|---|---|
| `config.py` | `DatasetConfig`: topics, years, types, size, sort. **Changing it = new dataset version.** |
| `ingest.py` | Cursor-paged OpenAlex pull with retry/backoff, budget check, resumable per-page files in `data/raw/<version>/pages/` |
| `preprocess.py` | Abstract reconstruction, cleaning, filtering, 3-stage dedup with citation remapping, citation edges |
| `versioning.py` | sha256 + git commit for the manifest at `data/metadata/<version>.json` |

Environment: `PAPERLENS_DATA_DIR` (default `data`), `PAPERLENS_LOG_DIR` (default `logs`), and optionally
`OPENALEX_API_KEY` (free key = 10x daily budget) and `OPENALEX_MAILTO`.
