# Model Training

Offline evaluation of the retrieval models. We use pretrained models (BM25, SPECTER2, bge-large,
Qwen3-Embedding-0.6B) and don't train anything yet, so this service runs the experiments that compare them. It
reads the corpus and indexes from [`data-processor`](../data-processor/README.md) and queries SPECTER2 through
ChromaDB, like the API.

```bash
docker compose run --rm model-training evaluate     # baseline_v1: BM25 vs SPECTER2, latency, sample queries
docker compose run --rm model-training bias         # bias_v1: popularity / recency diagnostics
docker compose run --rm model-training benchmark    # content_v1: long-tail NDCG, encoders and hybrids
docker compose run --rm model-training latency

# locally, from the repo root (exact vector search unless PAPERLENS_VECTOR_STORE=chroma)
uv run --project src/model-training --extra cu130 python -m paperlens_eval benchmark
uv run --project src/model-training --extra cu130 pytest src/model-training
```

`model-training` is in the `eval` compose profile, so `docker compose up` doesn't start it. `benchmark` needs
the dense comparison indexes: `python -m paperlens_processor build-dense --model all` (GPU recommended).

Outputs go to `experiments/<name>/` (`results.json`, `per_query_metrics.csv`, `report.md`) with the dataset,
index and model versions and the git commit. Settings: BM25 k1 1.5 / b 0.75; fusion weights 0.6 SPECTER2 /
0.4 BM25; evaluation depth 100; "head" = top 10% of papers by citations.

Results: [docs/retrieval_core.md](../../docs/retrieval_core.md#step-4-hybrid-fusion-dense-encoders-and-popularity-aware-evaluation-after-the-ms1-feedback).
