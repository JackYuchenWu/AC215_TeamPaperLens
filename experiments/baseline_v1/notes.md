# Baseline experiment notes: what we learned and what comes next

Experiment `baseline_v1` compares our two MS2 baselines, BM25 (`bm25_v1`) and SPECTER2 (`specter2_index_v1`).
Both run on dataset `openalex_nlp_v1` (19,082 NLP papers) with eval set `citation_pred_v1`
(500 queries, seed 42). Raw numbers are in `report.md` / `results.json`, and per-query scores are in
`per_query_metrics.csv`.

## Setup in one paragraph
Each query is the title + abstract of a corpus paper. The "relevant" papers are the papers it cites that are
also in the corpus. On average a query has 16.6 relevant papers (median 13). Each method ranks the whole corpus,
with the query paper itself excluded. This is the weak-supervision signal named in the proposal, and it is the
same task as MDCR (citation recommendation), so the numbers will be directly comparable once MDCR is added.

## Findings

1. **SPECTER2 beats BM25 on every metric. The gap is small at the top of the list and clear deeper down.**
   NDCG@10 is 0.142 vs 0.138, and the 95% CIs overlap. Recall@100 is 0.285 vs 0.238, and the CIs do not overlap.
   SPECTER2's advantage is in *candidate generation depth*: it finds more of the cited papers somewhere in the
   top 100.

2. **The two methods find different papers.** Their top-10 lists share only 26% of papers on average.
   Per query (NDCG@10), SPECTER2 wins 183, BM25 wins 155, and 162 are ties. Neither method dominates.
   - BM25 wins on terminology-specific topics where shared rare terms are strong evidence, e.g.
     *Word-Level Coreference Resolution*, *Joint Inference for Event Coreference Resolution*.
   - SPECTER2 wins when the cited work uses different wording than the query, e.g. *kNN-TL ... Low-Resource NMT*
     and *Mono- and Cross-Lingual Pretraining Dynamics of Multilingual LMs*.

3. **Simply concatenating the two candidate lists is not enough.** Union(BM25 top-50, SPECTER2 top-50) reaches
   recall 0.260. That beats either method at 50 (0.176 / 0.206) but does **not** beat SPECTER2 alone at the same
   100-paper budget (0.285). Combining the methods needs to be **score/rank-aware** (e.g. reciprocal rank fusion),
   and the final order needs a **reranker**. This is the core MS3 plan in our proposal, and these numbers now
   justify it.

4. **Absolute scores are low because the task is hard, not because the system is broken.**
   - Many references are background citations, such as datasets, optimizers and tooling, and are not topically
     similar to the query.
   - With roughly 17 relevant papers per query, Recall@5 can be at most about 0.3.
   - MRR@10 of about 0.32 means a cited paper typically shows up near rank 3.
   - The sample free-text queries (`sample_queries.md`) return clearly on-topic papers from both methods.

5. **Latency is far below the interactive budget.** Times are per query, k=10, inside the process (no HTTP).
   Numbers below are for title + abstract queries; short queries are faster.
   | | BM25 | SPECTER2, GPU | SPECTER2, CPU native | SPECTER2, CPU in Docker |
   |---|---|---|---|---|
   | Typical (p50) | ~1 ms | 15 ms | 62 ms | 79 ms |
   | Worst 5% (p95) | ~2 ms | 19 ms | 86 ms | 224 ms |

   - Encoding the query dominates SPECTER2's time; the exact FAISS search over 19k vectors is negligible.
   - The Docker CPU column is what the containerized API will see. Its higher p95 is most likely CPU
     scheduling in the WSL2 VM; re-measure on the deployment VM.
   - The first query after loading used to take about 1.1 s. A warm-up pass at load time now absorbs that.

## Caveats (to state when asked)
- **Label leakage favoring SPECTER2.** SPECTER/SPECTER2 were trained with citation-based objectives, and we
  evaluate with citations as labels, so SPECTER2's advantage may be overstated. MDCR plus a small set of
  hand-judged queries (proposal) will check this.
- **Newer papers are unfairly penalized.** Papers published *after* the query paper can never be "relevant",
  yet both methods retrieve them. A time-respecting variant (only papers from the query year or earlier) is
  planned.
- **Corpus scope and popularity bias.** The corpus is the 20k most-cited works of two OpenAlex topics. Queries
  outside those topics do badly: "detecting hate speech on social media" is weak because hate speech is a
  separate OpenAlex topic (T12262) that we did not include.

## Next iteration (MS3)
1. Hybrid candidate generation: reciprocal rank fusion of BM25 top-100 and SPECTER2 top-100, compared against
   the numbers above.
2. Citation-aware reranker: shared references and co-citation computed from `citations.parquet`, plus the
   BM25 and SPECTER2 scores, trained on citation pairs that are not in the eval set.
3. Evaluation: add MDCR, the time-respecting variant, and about 30 hand-judged queries.
4. Data v2 (`openalex_nlp_v2`):
   - **accept works whose language is missing.** `language:en` silently drops them. Among works with 14 or more
     citations that is 90 papers, including BERT (31,944 citations), Chain-of-Thought Prompting and InstructGPT.
     Found while testing the API, when BERT's DOI returned `doi_not_in_corpus`;
   - keep the DOIs of merged duplicate records as aliases, so every version's DOI resolves;
   - ingest `best_oa_location.pdf_url` for PDF downloads;
   - add OpenAlex topics T12262, T12031, T11550 and T13629;
   - consider sampling by year instead of only "most cited" to reduce popularity bias;
   - make the cutoff deterministic: pull the whole tie group at the boundary, then sort locally by
     (citations, OpenAlex id). Docker Test B showed two same-day pulls differed by 3 papers tied at the cutoff.
   - choose eval queries by a hash of the paper id instead of `DataFrame.sample`. Adding or removing one paper
     then changes at most one query, instead of reshuffling the set: in Test B only 71 of 500 queries
     survived a 1-paper change in the eligible pool.

## Reproducibility check (Docker Test B)
Test B re-pulled the data, built the indexes on CPU inside Docker, and was then scored on this experiment's
committed query file. It reproduced every metric above to 3 decimals.

With **re-sampled** queries, the same system scored NDCG@10 of 0.119 (BM25) and 0.133 (SPECTER2), against
0.138 and 0.142 here. That spread comes purely from *which* 500 queries are drawn, and it is a useful reminder
of how much sampling variance there is. For MS3 comparisons, always use the committed query file and compare
methods per query.
