# Baseline retrieval experiment (MS2)

- Dataset: `openalex_nlp_v1` (19082 papers)
- Indexes: `bm25_v1`, `specter2_index_v1`
- Eval set: `citation_pred_v1` -- 500 queries, seed 42. citation prediction: query = title+abstract of a corpus paper; relevant = its in-corpus references; query paper excluded from results
- Code commit: `38c3804561f9db129791a65b536759027d342323`  |  run at 2026-10-09T18:05:29+00:00

## Retrieval quality (mean, 95% bootstrap CI)

| Method | recall@5 | recall@10 | recall@100 | ndcg@10 | map@100 | mrr@10 |
|---|---|---|---|---|---|---|
| bm25 | 0.054 [0.047, 0.061] | 0.082 [0.073, 0.091] | 0.238 [0.220, 0.256] | 0.138 [0.124, 0.153] | 0.061 [0.054, 0.069] | 0.313 [0.281, 0.347] |
| specter2 | 0.060 [0.052, 0.067] | 0.086 [0.077, 0.095] | 0.285 [0.267, 0.303] | 0.142 [0.128, 0.157] | 0.070 [0.063, 0.078] | 0.332 [0.298, 0.366] |

## Complementarity (motivates hybrid candidate generation in MS3)

- recall@50_bm25: **0.1757**
- recall@50_specter2: **0.2061**
- recall@100_bm25: **0.2381**
- recall@100_specter2: **0.285**
- recall_union_top50_each: **0.2604**
- mean_top10_overlap: **0.2596**
- ndcg@10_per_query_bm25_wins: **155**
- ndcg@10_per_query_specter2_wins: **183**
- ndcg@10_per_query_ties: **162**

## By query publication year (recall@10 / ndcg@10)

| Years | Method | recall@10 | ndcg@10 |
|---|---|---|---|
| <=2017 | bm25 | 0.094 | 0.106 |
| <=2017 | specter2 | 0.104 | 0.118 |
| 2018-2020 | bm25 | 0.084 | 0.127 |
| 2018-2020 | specter2 | 0.088 | 0.132 |
| >=2021 | bm25 | 0.077 | 0.158 |
| >=2021 | specter2 | 0.079 | 0.160 |

## Latency per query (k=10, in-process, excludes HTTP)

| Device | Method / query type | mean ms | p50 ms | p95 ms |
|---|---|---|---|---|
| cuda | bm25/short_query | 0.59 | 0.53 | 0.89 |
| cuda | specter2/short_query | 13.92 | 14.3 | 18.28 |
| cuda | bm25/title_abstract_query | 0.98 | 1.01 | 1.34 |
| cuda | specter2/title_abstract_query | 15.2 | 15.08 | 18.38 |
| cpu | bm25/short_query | 0.59 | 0.46 | 0.98 |
| cpu | specter2/short_query | 16.27 | 16.08 | 17.77 |
| cpu | bm25/title_abstract_query | 1.12 | 1.12 | 1.66 |
| cpu | specter2/title_abstract_query | 45.5 | 43.78 | 70.98 |

## Largest per-query wins (NDCG@10 gap); ✓ = cited by the query paper

- **bm25 wins** on *Joint Inference for Event Coreference Resolution.* (5 relevant)
  - bm25 top-5 hits: `✓····`
  - specter2 top-5 hits: `·····`
- **bm25 wins** on *Bangla Natural Language Processing: A Comprehensive Analysis of Classical, Machine Learning, and Deep Learning-Based Methods* (18 relevant)
  - bm25 top-5 hits: `✓·✓✓✓`
  - specter2 top-5 hits: `·····`
- **bm25 wins** on *Word-Level Coreference Resolution* (8 relevant)
  - bm25 top-5 hits: `✓✓···`
  - specter2 top-5 hits: `·✓···`
- **specter2 wins** on *Analyzing the Mono- and Cross-Lingual Pretraining Dynamics of Multilingual Language Models* (31 relevant)
  - bm25 top-5 hits: `·····`
  - specter2 top-5 hits: `✓··✓·`
- **specter2 wins** on *Cross-Task Instance Representation Interactions and Label Dependencies for Joint Information Extraction with Graph Convolutional Networks* (25 relevant)
  - bm25 top-5 hits: `✓····`
  - specter2 top-5 hits: `✓✓✓·✓`
- **specter2 wins** on *kNN-TL: k-Nearest-Neighbor Transfer Learning for Low-Resource Neural Machine Translation* (24 relevant)
  - bm25 top-5 hits: `✓····`
  - specter2 top-5 hits: `✓·✓·✓`

See `notes.md` for interpretation and next steps.
