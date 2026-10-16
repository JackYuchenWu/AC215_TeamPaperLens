# content_v1: content-first evaluation (direction A)

Dataset `openalex_nlp_v1` · time-aware · head = corpus top 10% by citations (≥ 134) · commit `584dcfa17928b37fd5368e36d109f3fff2361c03` · 2026-10-16T01:06:39+00:00

Dense models: `bge-large` = BAAI/bge-large-en-v1.5@d4aa6901, `qwen3-0.6b` = Qwen/Qwen3-Embedding-0.6B@97b0c614

## survey_v1 (328 queries) — primary

Labels: median 114 citations, 46.1% in the head.

| Method | ndcg@10 | tail_ndcg@10 | recall@100 | tail_recall@100 | map@100 | head_share@10 | Δ tail NDCG@10 vs SPECTER2 [95% CI] |
|---|---|---|---|---|---|---|---|
| qwen3-0.6b | 0.261 | 0.172 | 0.304 | 0.336 | 0.104 | 24.0% | +0.0266 [+0.0126, +0.0408] |
| hybrid(qwen3-0.6b+bm25) | 0.249 | 0.168 | 0.305 | 0.339 | 0.101 | 22.8% | +0.0217 [+0.0075, +0.0359] |
| hybrid(bge-large+bm25) | 0.249 | 0.165 | 0.287 | 0.318 | 0.095 | 23.1% | +0.0193 [+0.0060, +0.0330] |
| bge-large | 0.250 | 0.161 | 0.287 | 0.312 | 0.095 | 24.0% | +0.0147 [+0.0006, +0.0289] |
| hybrid(specter2+bm25) | 0.240 | 0.158 | 0.282 | 0.313 | 0.091 | 22.4% | +0.0125 [+0.0011, +0.0236] |
| specter2 | 0.223 | 0.146 | 0.266 | 0.291 | 0.084 | 21.7% | reference |
| bm25 | 0.195 | 0.140 | 0.226 | 0.257 | 0.069 | 18.8% | -0.0057 [-0.0211, +0.0101] |
| control: popularity boost | 0.303 | 0.094 | 0.295 | 0.274 | 0.104 | 55.8% | -0.0514 [-0.0623, -0.0410] |

## citation_pred_v1 (500 queries)

Labels: median 192 citations, 58.7% in the head.

| Method | ndcg@10 | tail_ndcg@10 | recall@100 | tail_recall@100 | map@100 | head_share@10 | Δ tail NDCG@10 vs SPECTER2 [95% CI] |
|---|---|---|---|---|---|---|---|
| hybrid(qwen3-0.6b+bm25) | 0.228 | 0.203 | 0.386 | 0.476 | 0.121 | 20.7% | +0.0307 [+0.0173, +0.0448] |
| qwen3-0.6b | 0.231 | 0.201 | 0.378 | 0.461 | 0.123 | 20.5% | +0.0286 [+0.0155, +0.0428] |
| hybrid(specter2+bm25) | 0.207 | 0.189 | 0.358 | 0.437 | 0.111 | 20.0% | +0.0168 [+0.0074, +0.0270] |
| hybrid(bge-large+bm25) | 0.210 | 0.186 | 0.355 | 0.430 | 0.111 | 20.6% | +0.0144 [+0.0009, +0.0286] |
| bge-large | 0.208 | 0.178 | 0.348 | 0.422 | 0.108 | 22.3% | +0.0067 [-0.0053, +0.0188] |
| specter2 | 0.193 | 0.171 | 0.346 | 0.417 | 0.100 | 20.9% | reference |
| bm25 | 0.177 | 0.165 | 0.284 | 0.368 | 0.085 | 17.0% | -0.0051 [-0.0193, +0.0097] |
| control: popularity boost | 0.248 | 0.114 | 0.381 | 0.421 | 0.128 | 52.1% | -0.0536 [-0.0636, -0.0434] |

Sorted by long-tail NDCG@10, the primary metric. Read `head_share@10` next to it: the popularity control shows that standard NDCG can rise just by surfacing famous papers.
