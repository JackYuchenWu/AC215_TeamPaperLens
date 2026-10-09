# retrieval

BM25 + SPECTER2/FAISS search over the processed corpus, plus the baseline evaluation.
Full documentation: [docs/retrieval_core.md](../../docs/retrieval_core.md).

```python
from paperlens_retrieval import load, search_bm25, search_specter2
load()                                    # at API startup
search_bm25("citation recommendation", k=5)
search_specter2("citation recommendation", k=5)   # same result schema (schema.py)
```

```bash
# from the repo root; use --extra cpu on machines without an NVIDIA GPU
uv run --project services/retrieval --extra cu130 python -m paperlens_retrieval build      # skips up-to-date indexes
uv run --project services/retrieval --extra cu130 python -m paperlens_retrieval evaluate   # -> experiments/baseline_v1/
uv run --project services/retrieval --extra cu130 python -m paperlens_retrieval latency --device cpu
uv run --project services/retrieval --extra cu130 python -m paperlens_retrieval search "your query" -k 5
uv run --project services/retrieval --extra cu130 pytest services/retrieval
```

| Module | Purpose |
|---|---|
| `schema.py` | `SearchResult`, the one result format shared by both methods |
| `corpus.py` | Loads `papers.parquet`, verifies the dataset hash |
| `bm25.py` | BM25 index build/load/search (bm25s, Lucene variant) |
| `specter2.py` | SPECTER2 encoder (pinned HF commits) + FAISS `IndexFlatIP` build/load/search |
| `retriever.py` | `PaperLensRetriever` and the module-level `search_bm25` / `search_specter2` API |
| `metrics.py` | Recall@k, NDCG@k, AP, MRR, bootstrap CI |
| `evaluate.py` | Citation-prediction eval set, quality, latency, sample queries, report |
