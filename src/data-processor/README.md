# Data Processor

Turns the raw OpenAlex pull into a versioned corpus, builds the BM25 index and SPECTER2 document vectors, and
loads the vectors into ChromaDB. It also contains `paperlens_retrieval`, the search library used by
`api-service` and `model-training`.

```
preprocess    data/raw/<version>/ -> data/processed/<version>/{papers,citations}.parquet, data/metadata/<version>.json
index         artifacts/bm25_v1/ (bm25s, k1=1.5 b=0.75), artifacts/specter2_index_v1/ (embeddings.npy, doc_ids.json)
load-vectors  ChromaDB collection specter2_index_v1__<version> (HNSW, cosine)
all           all three; each step is skipped if its outputs match their manifests (--force to redo)
```

```bash
docker compose up --build data-processor        # runs data-collector first, then `all`
docker compose run --rm data-processor search "citation recommendation" --method hybrid

# locally, from the repo root (--extra cpu without an NVIDIA GPU)
uv run --project src/data-processor --extra cu130 python -m paperlens_processor all
uv run --project src/data-processor --extra cu130 python -m paperlens_processor load-vectors   # ChromaDB on :8001
uv run --project src/data-processor --extra cu130 pytest src/data-processor
```

Other commands: `build-dense --model ...` (bge-large / Qwen3-Embedding comparison indexes for `model-training`)
and `search <query> --method bm25|specter2|hybrid|all`.

Env vars:
- `PAPERLENS_DATASET_VERSION`: default `openalex_nlp_v1`.
- `PAPERLENS_VECTOR_STORE`: `chroma` in compose; `exact` (in-process search over `embeddings.npy`) is the local
  default. `all` only loads ChromaDB when this is `chroma`.
- `CHROMA_HOST`, `CHROMA_PORT`: default `localhost:8001`; `chromadb:8000` inside compose.

The ChromaDB collection metadata stores the dataset hash, the sha256 of `embeddings.npy` and the vector count,
and readers refuse a collection that doesn't match the files on disk. Method and results:
[docs/retrieval_core.md](../../docs/retrieval_core.md).
