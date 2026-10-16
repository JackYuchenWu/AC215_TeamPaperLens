# Model Training

Evaluates the retrieval models. PaperLens adapts pretrained models (BM25, SPECTER2 with its adapters,
bge-large, Qwen3-Embedding-0.6B) and trains nothing yet, so this service holds the **experiments** that
choose between them. It reads the corpus and indexes written by [`data-processor`](../data-processor/README.md)
and searches SPECTER2 through ChromaDB, like the API.

```bash
docker compose run --rm model-training evaluate     # baseline_v1: BM25 vs SPECTER2, latency, sample queries
docker compose run --rm model-training bias         # bias_v1: popularity / recency diagnostics, hybrid, time-aware
docker compose run --rm model-training benchmark    # content_v1: survey + citation benchmarks, long-tail NDCG

# locally, from the repo root (exact vector search unless PAPERLENS_VECTOR_STORE=chroma)
uv run --project src/model-training --extra cu130 python -m paperlens_eval benchmark
uv run --project src/model-training --extra cu130 pytest src/model-training
```

`benchmark` also compares the general-purpose encoders. Build them first with
`python -m paperlens_processor build-dense --model all`, preferably on a GPU.

| Module | Purpose |
|---|---|
| `evaluate.py` | Eval sets (citation prediction, survey benchmark), quality metrics with bootstrap CIs, latency, report |
| `metrics.py` | Recall@k, NDCG@k, AP, MRR, bootstrap CI |
| `bias.py` | Popularity-boost control, time-aware protocol, popularity and recency diagnostics |
| `benchmark.py` | Long-tail NDCG@10 and head share, encoders × hybrids, paired CIs vs SPECTER2 |

**Outputs** go to `experiments/<name>/` (`results.json`, `per_query_metrics.csv`, `report.md`), each recording
the dataset, index and model versions and the git commit.

**Key hyperparameters:**

| Setting | Value |
|---|---|
| BM25 | k1 1.5, b 0.75 |
| SPECTER2 | proximity / adhoc_query adapters, 512 tokens |
| Fusion | 0.6 dense / 0.4 BM25, m = 60 |
| Evaluation | depth 100; head = the top 10% by citations |

Full results: [docs/retrieval_core.md](../../docs/retrieval_core.md#step-4-hybrid-fusion-dense-encoders-and-popularity-aware-evaluation-after-the-ms1-feedback).
