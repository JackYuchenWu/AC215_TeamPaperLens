# baseline_v1 notes

BM25 (`bm25_v1`) vs SPECTER2 (`specter2_index_v1`) on `openalex_nlp_v1` (19,082 papers), eval set
`citation_pred_v1` (500 queries, seed 42). Full numbers: `report.md`, `results.json`, `per_query_metrics.csv`.

Task: the query is a corpus paper's title + abstract; relevant papers are its references that are in the
corpus (16.6 per query on average, median 13). The query paper is excluded from results. This is the same task
as MDCR, so we can compare once MDCR is added.

## Results

- SPECTER2 is better on every metric, but only slightly at the top: NDCG@10 0.142 vs 0.138 (CIs overlap).
  Recall@100 is 0.285 vs 0.238 (CIs don't overlap), so SPECTER2 mainly finds more cited papers deeper in the list.
- The two methods return different papers: 26% top-10 overlap on average. Per query (NDCG@10), SPECTER2 wins
  183, BM25 155, ties 162. BM25 wins on terminology-heavy topics (e.g. *Joint Inference for Event Coreference
  Resolution*); SPECTER2 wins when cited work is worded differently from the query.
- Taking the union of each method's top 50 gives recall 0.260: better than either at 50 (0.176 / 0.206) but
  worse than SPECTER2's top 100 (0.285). Combining them needs rank-aware fusion, not concatenation.
- Absolute scores are low because many references are background citations (datasets, optimizers, tools), and
  with ~17 relevant papers Recall@5 can't exceed ~0.3. MRR@10 is 0.31 (BM25) / 0.33 (SPECTER2). The free-text
  sample queries (`sample_queries.md`) return on-topic papers for both methods.
- Latency per title + abstract query, k=10, in process:

  | | BM25 | SPECTER2 GPU | SPECTER2 CPU | SPECTER2 CPU (Docker) |
  |---|---|---|---|---|
  | p50 | ~1 ms | 15 ms | 62 ms | 79 ms |
  | p95 | ~2 ms | 19 ms | 86 ms | 224 ms |

  Query encoding dominates SPECTER2's time. The Docker p95 is probably WSL2 scheduling; re-measure on the
  deployment VM. A warm-up pass at load removes the ~1.1 s first-query delay.

## Caveats

- SPECTER2 was trained with citation-based objectives and we use citations as labels, so its advantage may be
  overstated. MDCR and hand-judged queries will check this.
- Papers published after the query paper can't be relevant but are still retrieved; a time-respecting variant
  is planned.
- The corpus is the ~20k most-cited works in two OpenAlex topics, so off-topic queries do badly (e.g. hate
  speech is topic T12262, which we didn't include).

## Next steps

1. Hybrid candidate generation: reciprocal rank fusion of BM25 and SPECTER2 top-100, compared with the numbers
   above. (Now the API default, `retrieval_policy_v2`; see `experiments/content_v1`.)
2. Evaluation: add MDCR, the time-respecting variant and ~30 hand-judged queries.
3. Data v2 (`openalex_nlp_v2`):
   - keep works with a missing language field. `language:en` drops 90 works with 14+ citations, including BERT,
     Chain-of-Thought Prompting and InstructGPT (found when BERT's DOI returned `doi_not_in_corpus`);
   - keep DOIs of merged duplicates as aliases;
   - ingest `best_oa_location.pdf_url` for PDF downloads;
   - add topics T12262, T12031, T11550 and T13629;
   - consider sampling by year instead of only most-cited, to reduce popularity bias;
   - make the cutoff deterministic (pull the whole tie group at the boundary, sort by citations then id); two
     same-day pulls in Docker Test B differed by 3 tied papers;
   - pick eval queries by hashing the paper id instead of `DataFrame.sample`; in Test B a 1-paper change kept
     only 71 of 500 queries.

## Reproducibility (Docker Test B)

Re-pulling the data and rebuilding the indexes on CPU in Docker reproduced every metric above to 3 decimals on
the committed query file. With re-sampled queries the same system scored NDCG@10 0.119 (BM25) / 0.133
(SPECTER2), so query sampling alone moves results noticeably. Later comparisons use the committed query file
and per-query comparisons.
