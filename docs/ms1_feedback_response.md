# Response to MS1 feedback

**Feedback (Pavlos Protopapas, 15 Oct 2026, on the MS1 proposal):**

> Check this https://arxiv.org/abs/2610.15832. Very unrealistic plan.
> 1. Where does the data come from? Are you planning to index every paper?
> 2. How often would you update this?
> 3. What graph-based representation?
>
> Important: how do you evaluate the system? What biases will the system introduce?

This document covers:
- what the linked paper shows;
- how our own data confirms the critique;
- what it changes in the project direction;
- what we changed now, what changes in MS3 and later, and the decision the team needs to make.

Every number below comes from our repo:
- **Bias numbers:** `experiments/bias_v1/`, reproduced with `python -m paperlens_retrieval bias`.
- **Encoder and benchmark comparison:** `experiments/content_v1/`, reproduced with
  `python -m paperlens_retrieval build-dense --model all`, then `python -m paperlens_retrieval benchmark`.

---

## 1. What the linked paper says

Basseri, Protopapas, Zhang, Accomazzi, Jarmak, Kelbert (2026). *Local Citation Recommendation Without
Graph Signals.* WASP @ AACL-IJCNLP 2026.

**Task.** Given a sentence from a scientific text, retrieve the papers it should cite (local citation
recommendation). The domain is astrophysics, using data from NASA ADS.

**Ground truth.** Expert-curated citations taken from 354 review papers (14,735 statements), not the
citation graph at large. Their argument:
- citation graphs bias toward citation count and recency (the "Matthew effect");
- using them as ground truth means we can't tell whether a system finds appropriate papers or just
  reproduces popularity.

**Method.** A dense retrieval index over the full text of 52,618 papers, split into chunks, with no
metadata or graph signals.

**Findings relevant to us:**

| Finding | Number in the paper | Relevance to PaperLens |
|---|---|---|
| General-purpose embedders beat SPECTER2 by a wide margin | Recall@25: Qwen3-Embedding-8B 0.712, bge-large 0.616, **SPECTER2 0.428** | Our dense baseline is SPECTER2 |
| Rank fusion of dense + BM25 helps | RRF with weights 0.6 (cosine) / 0.4 (BM25), m = 60 | This is our planned stage 3, with tested weights |
| Re-ranking by citation count or recency **hurts** | every weight combination tested lowered recall | This is the core of our planned reranker |
| A query plus its context, fused, beats either alone | +8.0% Recall@25 over the dense baseline | Applies to our abstract-length queries |
| Future work: does this carry over to other domains? | stated in their conclusion | NLP is exactly such a domain |

The paper is a direct challenge to the central PaperLens hypothesis ("explicit citation-graph signals
improve ranking"), written by the course instructor.

---

## 2. Is the critique right? We measured it on our own system

`experiments/bias_v1` uses our 500 committed citation-prediction queries:

| Variant | NDCG@10 | Recall@100 | What it shows |
|---|---|---|---|
| BM25 | 0.138 | 0.238 | baseline |
| SPECTER2 | 0.142 | 0.285 | baseline |
| **Hybrid** (RRF 0.6 SPECTER2 / 0.4 BM25, the paper's recipe) | **0.157** | **0.296** | +0.015 over SPECTER2, paired 95% CI [+0.008, +0.023] |
| **Control: SPECTER2 + popularity boost** (re-ordered by citation count only) | **0.195** | 0.285 | +0.053 [+0.043, +0.063]: **adding popularity "wins" more than better retrieval** |
| Time-aware SPECTER2 / hybrid (only papers ≤ query year) | 0.193 / 0.207 | 0.346 / 0.358 | hybrid still +0.014 [+0.006, +0.023] |

How popular the top 10 is, compared with the labels:

| Ranking | Median citations | Share in corpus's 10% most cited | Share published *after* the query paper |
|---|---|---|---|
| corpus (all 19,082 papers) | 30 | 10% by definition | — |
| BM25 | 34 | 12.2% | 35.8% |
| SPECTER2 | 37 | 15.9% | 38.5% |
| hybrid | 36 | 14.9% | 36.3% |
| **ground-truth labels** (what papers actually cite) | **192** | **58.7%** | 0% |

**Conclusions:**
1. **Our benchmark rewards popularity.**
   - Content-based retrieval returns papers about as popular as the corpus overall.
   - The labels are six times more popular than the corpus median.
   - A ranking that just favours famous papers gains +37% NDCG@10 with no better content.
   - So a citation-aware reranker evaluated this way would "succeed" mostly by learning popularity, which
     is exactly the paper's warning.
2. **The planned validation of the core hypothesis is circular.** For each query, the labels are the
   query's own outgoing citations. Graph features computed from the same graph (shared references,
   co-citation) partly encode those labels. Our MS1 plan had no protection against that leakage.
3. **The benchmark also penalizes on time.**
   - More than a third of the top 10 are newer than the query paper, so they can never be counted correct.
   - Our MS2 numbers understate every method.
   - A time-aware protocol fixes this.
4. **The paper's content-only fusion carries over to our domain.** The hybrid gain holds under both
   protocols and does not raise popularity. It is a real improvement, not a bias effect.

**Verdict:** the critique is correct on evaluation and bias, and partly correct on scope.
- **Scope:** the infrastructure we built for MS2 (versioned corpus, two baselines, evaluation harness,
  containers, API) is realistic.
- **Hypothesis and validation:** the MS3 plan as written in the proposal (a learned citation-aware reranker,
  graph-based explanations, validated on citation labels) is not.

---

## 3. Answers to the four questions

### Q1. Where does the data come from? Are we indexing every paper?
**No, not every paper.**
- **Source:** the OpenAlex REST API. The data is CC0, and we use metadata and abstracts only.
- **Scope:** the index is bounded to one domain, NLP.
- **v1 (today):** OpenAlex topics T10181 and T10028, 2015–2026, the 20,000 most-cited works, which leaves
  19,082 papers after cleaning.
- **v2 (planned):** *all* works in the NLP topics for 2015–2026, with no citation-count cutoff and works with
  missing language included. That is at most 174,340 works (measured on 14 Oct).

| Resource for v2 | Size |
|---|---|
| Vectors | about 0.54 GB at 768 dimensions |
| GPU encoding | about 17 min |
| BM25 build | seconds |

Exact search is still fast at this size. Approximate search (HNSW) is only needed beyond about a million
papers.

**Why we drop the citation cutoff:** choosing papers by citation count was itself a popularity filter.

**Full text:** not needed for paper-level search. If we adopt Option B (below), we would use openly licensed
full text from the ACL Anthology.

### Q2. How often would we update it?
**Monthly**, as an incremental refresh.
1. **Pull:** works created or updated since the last pull, using OpenAlex date filters. The exact filter
   names still need checking against our API key.
2. **Index:** append new vectors to the FAISS index; rebuild BM25, which takes seconds; do a full rebuild
   when records were merged or deleted.
3. **Version:** each refresh is a new dataset version (e.g. `openalex_nlp_2026_11`) with its own manifest.

**Why this works:**
- **Low cost:**
  - New papers: about 1–2 thousand a month (174k works over 12 years).
  - Refreshed citation counts: every work's count changes over time, so updating them means one full
    re-pull. That's about 1,750 requests, roughly $0.18, within a free API key's daily allowance.
- **Version checks:** our existing hash checks already stop an index from loading against a different
  dataset.
- **Comparable evaluation:** the benchmark query file is frozen per dataset version, so results stay
  comparable over time.

**Bias note:** new papers have few or no citations, so any citation feature disadvantages exactly the papers a
monthly refresh adds. That's another reason to keep ranking content-first.

### Q3. What graph-based representation?
**The graph:**
- A directed citation graph G = (V, E). V is the corpus papers plus the external papers they cite.
- E has 734,563 citing→cited edges, 206,365 of them inside the corpus.
- It's stored as an edge list (`citations.parquet`) and loaded as a sparse adjacency matrix A.

**Signals derived from it:**
- **Bibliographic coupling:** A·Aᵀ, papers that cite the same references.
- **Co-citation:** Aᵀ·A, papers cited together by later papers.
- **Direct citation links.**

Each is normalized by degree (cosine or Jaccard) so heavily cited papers don't dominate. No graph neural
network: it isn't needed at this scale, and it would make bias harder to control.

**Role after this feedback:**
- **Bias auditing.**
- **One controlled ablation**, which must beat the popularity control on a *non-citation* ground truth.
  When scoring query q, q's own outgoing edges are removed before computing its features, so the labels
  can't leak.

The graph is no longer the core ranking signal.

### Q4 (important). How do we evaluate, and what biases does the system introduce?
**Evaluation, in three layers:**
1. **Primary, new: expert-curated ground truth.** Following the paper's method, we use NLP *survey* papers as
   curated citation sets: a survey's section or abstract is the query, and the papers it cites inside our
   corpus are the relevant set. This is the target that graph features and popularity can't game.
2. **Secondary: citation prediction** on the committed 500 queries, now run time-aware and always reported
   with:
   - the popularity-boost control;
   - the bias diagnostics (median citations of results, share in the top 10%, share published after the
     query);
   - paired confidence intervals.
3. **External:** the MDCR benchmark from the proposal, plus a small hand-judged query set.

**Primary metric:** long-tail NDCG@10. It is NDCG@10 counted only on relevant papers outside the corpus's 10%
most cited (≥ 134 citations).

**Why this metric:** the survey labels turned out to be popularity-skewed too: median 114 citations, 46% in the
top 10%. On them the popularity control still wins plain NDCG@10 (0.303 vs SPECTER2 0.223), but it scores
lowest on long-tail NDCG@10 (0.094). See section 5.

**Acceptance rule for any new component:**
- it must improve long-tail NDCG@10 with a paired 95% CI above zero, on the survey benchmark;
- and it must not raise the share of top-10%-cited papers in the top 10 by more than 2 points over the current
  default. On the time-aware survey benchmark that default share is 22.4%.

**Biases, what we know about each, and what we do about it:**

| Bias | Source | Measured | Mitigation |
|---|---|---|---|
| Popularity in corpus selection | v1 keeps the 20k most cited | by design | v2 drops the citation cutoff |
| Missing-metadata exclusion | `language:en` drops works whose language is missing | 90 papers with ≥ 14 citations, including BERT | v2 accepts missing language |
| Popularity in labels | citation-based ground truth | labels: median 192 citations, 58.7% in the top 10% | expert-curated ground truth; popularity control |
| Time leakage / recency | later papers can't be cited; new papers have few citations | 36–39% of top-10 results are newer than the query | time-aware protocol; content-first ranking |
| Model bias | SPECTER2 was trained on the Semantic Scholar citation graph | top-10 share in top 10%: 15.9% vs BM25 12.2% | compared with general-purpose embedders in `content_v1`: Qwen3-Embedding is better *and* no more popularity-skewed |
| Coverage | 2 OpenAlex topics, English, mostly ACL Anthology and arXiv venues | — | state the scope; add topics in v2 |
| Feedback loop once deployed | recommending popular papers makes them more cited | not measurable offline | keep graph signals out of the default ranking; monitor result popularity in production |

---

## 4. What this means for the project direction

The question was: *do citation-graph features improve ranking?* The evidence says we can't answer it with
citation labels, and the instructor's own results suggest the answer is no. We see three options:

| | Option A: content-first PaperLens (**recommended**) | Option B: local citation recommendation for NLP | Option C: keep the MS1 plan |
|---|---|---|---|
| Research question | Do content-only hybrid retrieval and its query handling carry over from astrophysics citation recommendation to NLP related-paper discovery, and how much popularity bias does each signal add? | Same question as the paper, sentence-level, in NLP | Do citation features improve ranking? |
| User task | Paper or abstract → related papers (unchanged) | A sentence while writing → papers to cite | unchanged |
| Data | v2 corpus (metadata + abstracts) plus NLP surveys for evaluation | Plus full text of NLP papers (ACL Anthology, open licence) and parsing | unchanged |
| Reuse of MS2 work | ~95% | ~60% (new data pipeline for full text and sentences) | 100% |
| Risk | low | high in our remaining time | high: it can't be validated, and it conflicts with the instructor's evidence |
| Graph | diagnostics + one leakage-guarded ablation | none | core |

**Recommendation: Option A.** It answers all five questions, keeps the user and the product, reuses almost
everything we built, and directly picks up the future work stated in the instructor's paper. Sentence-level
queries from surveys (Option B) can be added later as a second query type in the evaluation, if time
allows, without changing the system.

---

## 5. What changed now (14–15 Oct, before MS2): Option A in progress

**Team decision:** Option A, content-first PaperLens.

### Code and data
| Change | Where |
|---|---|
| **Hybrid retrieval** (RRF, 0.6 dense / 0.4 BM25, m = 60) as `search_hybrid()` and `method="hybrid"` | `services/retrieval/.../fusion.py`, `retriever.py`; tests in `test_fusion.py` |
| **API default is hybrid**, `retrieval_policy_v2`. Each card keeps both component scores; `meta.ranking_method` can be `"hybrid"`. | `services/api` (backend, search, config, tests); `docs/api_contract.md`; frontend `types.ts` |
| **General-purpose dense encoders**: bge-large-en-v1.5 and Qwen3-Embedding-0.6B, pinned to exact commits, with a FAISS index each | `services/retrieval/.../dense.py`; `build-dense --model ...` |
| **Survey benchmark** `survey_v1`: 328 NLP surveys from the corpus; relevant = the papers each one cites in the corpus (median 36) | `evaluate.py` → `experiments/eval_sets/survey_v1__openalex_nlp_v1.json` |
| **Content benchmark** `content_v1`: time-aware, long-tail and exposure metrics, popularity control, paired CIs | `benchmark.py` → `experiments/content_v1/` |
| **Bias experiment** `bias_v1` | `bias.py` → `experiments/bias_v1/` |
| **Dataset profile v2**: all NLP-topic works 2015–2026, missing language kept, PDF links, DOI aliases. v1 still rebuilds byte-identically. | `services/data_pipeline` (`--version openalex_nlp_v2`) |
| README and this response | `README.md`, `docs/ms1_feedback_response.md` |

**Blocked: the v2 pull.** Since October 2026 OpenAlex requires a free API key to page past the first page.
The pull needs `OPENALEX_API_KEY` set. After that it is about 1,750 requests, roughly $0.18.

### Results (`experiments/content_v1`, dataset v1, time-aware)

**Survey benchmark (primary), 328 queries:**

| Method | NDCG@10 | Long-tail NDCG@10 | Head share of top 10 |
|---|---|---|---|
| Qwen3-Embedding-0.6B | 0.261 | **0.172** | 24.0% |
| hybrid(Qwen3 + BM25) | 0.249 | 0.168 | 22.8% |
| hybrid(bge-large + BM25) | 0.249 | 0.165 | 23.1% |
| bge-large | 0.250 | 0.161 | 24.0% |
| hybrid(SPECTER2 + BM25), the current API default | 0.240 | 0.158 | 22.4% |
| SPECTER2 | 0.223 | 0.146 | 21.7% |
| BM25 | 0.195 | 0.140 | 18.8% |
| control: popularity boost | **0.303** | 0.094 | 55.8% |

**Citation benchmark (secondary), 500 queries:** the same order. hybrid(Qwen3 + BM25) has long-tail NDCG@10 of
0.203, Qwen3 0.201, hybrid(SPECTER2 + BM25) 0.189, SPECTER2 0.171, and the popularity control 0.114.

### What we learned
1. **The survey labels are popularity-skewed too.** Their median is 114 citations, and 46% are in the top 10%.
   - The popularity control "wins" plain NDCG@10 by putting 56% famous papers in the top 10.
   - It is the worst method on long-tail NDCG@10.
   - So plain NDCG cannot be the headline metric. Long-tail NDCG@10 plus head share replace it.
2. **The general-purpose encoder beats the scientific one.** Qwen3-Embedding-0.6B beats SPECTER2 on long-tail
   NDCG@10 on both benchmarks:
   - survey: +0.027 [+0.013, +0.041];
   - citation: +0.029 [+0.016, +0.043].

   Its head share is within ±2 points of SPECTER2's. It also beats bge-large: +0.023 [+0.010, +0.037] on the
   citation benchmark, and +0.012 [−0.000, +0.023] on surveys. It fits our 8 GB GPU (fp16), and building the
   index took 4 minutes.
3. **The paper's hybrid gain carries over only for weaker encoders.** BM25 fusion improves SPECTER2 and
   bge-large. With Qwen3, the hybrid's long-tail NDCG@10 is statistically the same as Qwen3 alone:
   - survey: −0.005 [−0.014, +0.004];
   - citation: +0.002 [−0.007, +0.011].

   This is a finding for the "does it carry over to other domains" question. Lexical fusion makes up for
   encoder weakness; it is not a gain that holds regardless of encoder.
4. **No method we tried increases popularity bias meaningfully** except the popularity control. Content
   retrieval puts 19–24% head papers in its top 10; the popularity control puts in 52–56%.

**Proposed for MS3 (`retrieval_policy_v3`):** hybrid(Qwen3 + BM25).
- **Why not Qwen3 alone:** it is as good on long-tail NDCG@10, its head share is about 1 point lower than
  Qwen3 alone, and BM25 keeps exact matches for acronyms and model names.
- **Before switching, measure:** Qwen3's query latency on CPU in the API container, and the results on v2.

**Kept as is:** `baseline_v1` remains the committed MS2 experiment.

**Still to do before 20 Oct:**
- **Slides:** one slide answering the feedback (sections 2–3), one slide with the `content_v1` table.
- **v2 pull:** once someone has created a free OpenAlex key.
- **API end to end:** check it against the real indexes with hybrid on (frontend + `test_real_backend.py`).

## 6. What changes in MS3 and later

| Area | Now (MS2) | MS3 | Final |
|---|---|---|---|
| Corpus | v1: 19,082 most-cited papers; v2 profile ready | v2: all NLP-topic works 2015–26, missing language included, DOI aliases, PDF links | monthly incremental refresh, one version per refresh |
| Retrieval | BM25, SPECTER2, bge-large, Qwen3-Embedding-0.6B; API = hybrid(SPECTER2 + BM25) | `retrieval_policy_v3` = hybrid(Qwen3 + BM25) if CPU latency allows; rerun `content_v1` on v2 | best encoder + hybrid, re-checked each release |
| Queries | title + abstract | mixed query representation (title-only and title + abstract, fused), as in the paper | tuned |
| Evaluation | `content_v1`: survey (primary) + citation benchmarks, long-tail NDCG, head share, popularity control | sentence-level survey queries; MDCR + hand-judged queries | bias metrics tracked per release |
| Graph | edge list only | diagnostics + one ablation with a leakage guard | only if it beats the popularity control on long-tail NDCG |
| "Why this paper?" | placeholder | content evidence: shared rare terms (BM25 contributions) and the closest abstract sentence | same; no citation-count reasons |
| Product safeguards | — | — | monitor result popularity (share in top 10%) in API logs |

---

## 7. Draft reply to the instructor

> Thank you. We read the paper and tested its main point on our own system. On our citation-prediction
> benchmark, simply re-ranking by citation count raises NDCG@10 by 37% without better content. That shows
> citation-derived labels reward popularity, and that our planned citation-aware reranker could not be
> validated this way. We therefore redirect PaperLens to content-first retrieval:
> - hybrid BM25 + dense fusion, which reproduces the paper's gain on our NLP corpus with SPECTER2;
> - expert-curated evaluation from NLP survey papers. The survey labels are popularity-skewed too, so our
>   primary metric is NDCG@10 on relevant papers outside the 10% most cited;
> - bias diagnostics reported for every method.
>
> Testing whether your findings carry over to NLP gave one new result. A general-purpose encoder
> (Qwen3-Embedding-0.6B) beats SPECTER2 on long-tail NDCG@10 on both benchmarks (+0.027, CI above zero), with
> no more popular results. With that encoder, BM25 fusion no longer adds a measurable gain. So in our domain,
> lexical fusion helps by making up for a weaker encoder.
>
> Answers to your questions:
> 1. **Data:** OpenAlex metadata and abstracts for a bounded NLP corpus, not every paper (v2: about 175k
>    works).
> 2. **Updates:** a monthly incremental refresh, with one dataset version per refresh.
> 3. **Graph:** an edge list with normalized coupling and co-citation, used only for auditing and one
>    leakage-guarded ablation.
>
> Details: docs/ms1_feedback_response.md.
