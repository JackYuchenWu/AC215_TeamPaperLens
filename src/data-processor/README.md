# Data Processor

Cleans the raw OpenAlex pull into a versioned corpus, builds the BM25 index, encodes SPECTER2 document vectors
and loads them into **ChromaDB** for vector search. It also holds `paperlens_retrieval`, the search library
that `api-service` and `model-training` import.

```
data/raw/<version>/  ──preprocess──►  data/processed/<version>/{papers,citations}.parquet + data/metadata/<version>.json
                     ──index──────►  artifacts/bm25_v1/            BM25 (bm25s, Lucene k1=1.5 b=0.75)
                                     artifacts/specter2_index_v1/  embeddings.npy + doc_ids.json + manifest.json
                     ──load-vectors►  ChromaDB collection specter2_index_v1__<version>  (HNSW, cosine)
```

```bash
docker compose up --build data-processor          # runs the collector first; then `all`
docker compose run --rm data-processor search "citation recommendation" --method hybrid

# locally, from the repo root (use --extra cpu without an NVIDIA GPU)
uv run --project src/data-processor --extra cu130 python -m paperlens_processor all          # preprocess + index
uv run --project src/data-processor --extra cu130 python -m paperlens_processor load-vectors  # needs ChromaDB on :8001
uv run --project src/data-processor --extra cu130 pytest src/data-processor
```

| Package / module | Purpose |
|---|---|
| `paperlens_processor/preprocess.py` | Abstract reconstruction, cleaning, filtering, 3-stage dedup with citation remapping, citation edges |
| `paperlens_processor/__main__.py` | Jobs: `preprocess`, `index`, `load-vectors`, `all`, `build-dense`, `search`. Each skips outputs that match their manifests. |
| `paperlens_retrieval/corpus.py` | Loads `papers.parquet` and verifies the dataset hash |
| `paperlens_retrieval/bm25.py` | BM25 index build/load/search |
| `paperlens_retrieval/specter2.py` | SPECTER2 encoder (pinned Hugging Face commits, adapters) and document vectors |
| `paperlens_retrieval/vector_store.py` | **ChromaDB** collection load/verify/query, plus an exact in-process store for tests and local runs |
| `paperlens_retrieval/fusion.py` | Weighted reciprocal rank fusion (hybrid search) |
| `paperlens_retrieval/dense.py` | bge-large and Qwen3-Embedding comparison encoders (offline; used by `model-training`) |
| `paperlens_retrieval/retriever.py` | `PaperLensRetriever`: `search_bm25` / `search_specter2` / `search_hybrid`, one result schema (`schema.py`) |

**Vector store.** `PAPERLENS_VECTOR_STORE` selects it:
- `chroma`: the compose default, with `CHROMA_HOST`/`CHROMA_PORT`.
- `exact`: the local default, which searches `embeddings.npy` in process.

The ChromaDB collection is versioned:
- Its name is `<index version>__<dataset version>`.
- Its metadata records the dataset hash, the sha256 of `embeddings.npy` and the vector count.
- Readers refuse a collection that doesn't match the files, so a stale vector database never serves a new corpus.
- HNSW (`ef_search` 200, `max_neighbors` 32) returns 99.9% of the exact top-100 on our corpus.

The full method and results are in [docs/retrieval_core.md](../../docs/retrieval_core.md).
