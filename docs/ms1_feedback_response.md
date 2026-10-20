# Response to MS1 feedback

Feedback (15 Oct 2026):

> Check this https://arxiv.org/abs/2610.15832. Very unrealistic plan.
> 1. Where does the data come from? Are you planning to index every paper?
> 2. How often would you update this?
> 3. What graph-based representation?
>
> Important: how do you evaluate the system? What biases will the system introduce?

The linked paper (Basseri et al., *Local Citation Recommendation Without Graph Signals*, 2026) argues that
citation graphs are biased toward popular and recent papers, so they make poor ground truth. It finds that
re-ranking by citation count or recency hurts, while content-only fusion of dense retrieval and BM25 helps.
Our MS1 plan was built on the opposite hypothesis, so we tested it on our own system.

Numbers below come from [`experiments/bias_v1`](../experiments/bias_v1/report.md) and
[`experiments/content_v1`](../experiments/content_v1/report.md).

## 1. What we measured

On our 500 citation-prediction queries (`bias_v1`):

| Variant | NDCG@10 | Top 10 in corpus top 10% by citations |
|---|---|---|
| BM25 | 0.138 | 12.2% |
| SPECTER2 | 0.142 | 15.9% |
| Hybrid (RRF, 0.6 SPECTER2 / 0.4 BM25) | 0.157 | 14.9% |
| SPECTER2 re-ranked by citation count | 0.195 | 41.5% |
| Ground-truth labels | | 58.7% |

Re-ranking by citation count alone raised NDCG@10 by 37% over SPECTER2 (+0.053, 95% CI [+0.043, +0.063])
without retrieving better content. The labels have a median of 192 citations against 30 for the corpus. A
citation-aware reranker evaluated on these labels would mostly learn popularity, and graph features computed
from the same graph would partly leak the labels. Hybrid fusion gave a smaller but genuine gain (+0.015
[+0.008, +0.023]) without raising popularity, and it held under a time-aware protocol (+0.014). That protocol
matters because 36-39% of top-10 results were published after the query paper and could never count as
correct.

So we changed scope: ranking is content-first (hybrid BM25 + dense), and graph signals are used only to audit
bias.

## 2. Data and updates

We do not index every paper. The data is OpenAlex metadata and abstracts (CC0) for NLP only.

- v1 (current): OpenAlex topics T10181 and T10028, 2015-2026, the 20,000 most-cited works, 19,082 after
  cleaning.
- v2 (profile ready): all works in those topics for 2015-2026, with no citation cutoff (the cutoff is itself a
  popularity filter) and works with missing language kept (v1 dropped BERT this way). That is at most 174,340
  works, about 0.54 GB of 768-d vectors, well within what ChromaDB (HNSW) handles. The pull needs an
  `OPENALEX_API_KEY`.

Updates are a monthly incremental pull of works created or updated since the last pull. New vectors are
added to the ChromaDB collection, BM25 is rebuilt, and each refresh becomes a new dataset version with its own manifest and
frozen benchmark queries. New papers have few citations, which is another reason not to rank on citations.

## 3. Graph representation

A directed citation graph stored as an edge list (`citations.parquet`, 734,563 edges, 206,365 inside the
corpus) and loaded as a sparse adjacency matrix A. Derived signals are bibliographic coupling (A·Aᵀ) and
co-citation (Aᵀ·A), degree-normalized. We use them for bias auditing and for at most one ablation, where a
query's own outgoing edges are removed before computing its features so labels cannot leak.

## 4. Evaluation and bias

- Primary: a survey benchmark (`survey_v1`). 328 NLP surveys from the corpus are used as queries, and the
  papers each one cites in the corpus are the relevant set.
- Secondary: the 500 citation-prediction queries, run time-aware.
- Every method is reported next to a popularity-boost control, with paired bootstrap CIs.

The survey labels turned out to be popularity-skewed too (median 114 citations, 46.1% in the top 10%), so plain
NDCG@10 is not the headline metric. We report long-tail NDCG@10, which is NDCG@10 counted only on relevant
papers outside the corpus's 10% most cited (≥ 134 citations), together with head share, the fraction of the top
10 that falls in that top 10%. A new component is accepted only if it improves long-tail NDCG@10 on the survey
benchmark with a 95% CI above zero, and does not raise head share by more than 2 points over the current
default (22.4%).

Known biases: popularity in corpus selection and in labels, missing-metadata exclusion, time leakage,
SPECTER2's training on a citation graph, coverage limited to two topics, and a feedback loop once deployed. The
mitigations are the ones above, plus monitoring result popularity in API logs.

## 5. Early results (`content_v1`, dataset v1, time-aware)

| Method | Survey NDCG@10 | Survey long-tail NDCG@10 | Survey head share | Citation long-tail NDCG@10 | Citation head share |
|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B | 0.261 | 0.172 | 24.0% | 0.201 | 20.5% |
| hybrid(Qwen3 + BM25) | 0.249 | 0.168 | 22.8% | 0.203 | 20.7% |
| hybrid(bge-large + BM25) | 0.249 | 0.165 | 23.1% | 0.186 | 20.6% |
| bge-large-en-v1.5 | 0.250 | 0.161 | 24.0% | 0.178 | 22.3% |
| hybrid(SPECTER2 + BM25), current API default | 0.240 | 0.158 | 22.4% | 0.189 | 20.0% |
| SPECTER2 | 0.223 | 0.146 | 21.7% | 0.171 | 20.9% |
| BM25 | 0.195 | 0.140 | 18.8% | 0.165 | 17.0% |
| Popularity control | 0.303 | 0.094 | 55.8% | 0.114 | 52.1% |

- The popularity control has the best plain NDCG@10 on surveys and the worst long-tail NDCG@10 on both
  benchmarks.
- Qwen3-Embedding-0.6B beats SPECTER2 on long-tail NDCG@10 on both benchmarks: +0.027 [+0.013, +0.041] on
  surveys and +0.029 [+0.016, +0.043] on citations. Its head share is 2.3 points higher on surveys and 0.4
  lower on citations.
- BM25 fusion helps SPECTER2 and bge-large but adds nothing measurable to Qwen3 (0.168 vs 0.172 on surveys,
  0.203 vs 0.201 on citations). In our domain, lexical fusion compensates for a weaker encoder.
- Content methods put 17-24% head papers in the top 10, against 52-56% for the popularity control.

## 6. Next steps

1. Pull the v2 corpus once the OpenAlex key is set, and rerun `content_v1` on it.
2. Switch the API to `retrieval_policy_v3` = hybrid(Qwen3 + BM25) if Qwen3 query latency on CPU in the API
   container is acceptable. We prefer the hybrid over Qwen3 alone because it matches on long-tail NDCG@10, has
   lower head share on surveys, and BM25 keeps exact matches for acronyms and model names.
3. Fuse title-only and title + abstract query representations, as in the paper.
4. Add sentence-level survey queries, the MDCR benchmark and a small hand-judged query set.
5. Run the one leakage-guarded graph ablation. Graph signals enter ranking only if they beat the popularity
   control on long-tail NDCG@10.
6. Replace the "Why this paper?" placeholder with content evidence (shared rare terms from BM25, closest
   abstract sentence) rather than citation counts.
7. Track head share per release and log result popularity in the API.
