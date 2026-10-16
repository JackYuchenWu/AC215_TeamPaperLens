# bias_v1: system and benchmark bias

Dataset `openalex_nlp_v1` · eval set `citation_pred_v1` (500 queries) · commit `cc0a7df52881c29aa35ab8f5c8da84cb53083183` · 2026-10-15T17:34:09+00:00

## Quality

| Variant | recall@10 | recall@100 | ndcg@10 | map@100 | mrr@10 |
|---|---|---|---|---|---|
| bm25 | 0.082 | 0.238 | 0.138 | 0.061 | 0.313 |
| specter2 | 0.086 | 0.285 | 0.142 | 0.070 | 0.332 |
| hybrid | 0.097 | 0.296 | 0.157 | 0.076 | 0.348 |
| control: specter2 + popularity boost | 0.117 | 0.285 | 0.195 | 0.092 | 0.427 |
| time-aware bm25 | 0.105 | 0.284 | 0.177 | 0.085 | 0.395 |
| time-aware specter2 | 0.119 | 0.346 | 0.193 | 0.100 | 0.415 |
| time-aware hybrid | 0.128 | 0.358 | 0.207 | 0.111 | 0.435 |

## Paired NDCG@10 differences (95% bootstrap CI)

- hybrid vs specter2: **+0.0149** [+0.0077, +0.0227]
- popularity boost vs specter2: **+0.0526** [+0.0426, +0.0632]
- time-aware hybrid vs time-aware specter2: **+0.0143** [+0.0062, +0.0228]

## Popularity and recency of the top 10

Corpus median citations: 30; the 10% most-cited papers have ≥ 134 citations.

| Ranking | median citations | share in corpus top 10% | share published after the query |
|---|---|---|---|
| bm25 | 34 | 12.2% | 35.8% |
| specter2 | 37 | 15.9% | 38.5% |
| hybrid | 36 | 14.9% | 36.3% |
| control: specter2 + popularity boost | 107 | 41.5% | 30.4% |
| **ground-truth labels** (what papers actually cite) | 192 | 58.7% | 0% by construction |

## Reading

- Content-based retrieval returns papers close to the corpus's popularity distribution; the labels are far more popular. A ranking that simply favours famous papers therefore scores higher on this benchmark without retrieving better content (the popularity-boost control).
- Over a third of retrieved papers are newer than the query and can never be correct; the time-aware protocol removes that artifact.
- The hybrid's gain survives both protocols, so it is not a popularity or recency effect.
- Consequence: a citation-aware reranker cannot be validated on citation-derived labels alone. See docs/ms1_feedback_response.md.
