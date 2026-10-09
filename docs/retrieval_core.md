# PaperLens retrieval core (MS2): data pipeline, BM25, SPECTER2

This document covers the three workstreams that produce PaperLens's search engine core:

| Step | Owner | Service | Output |
|---|---|---|---|
| 1. Data pipeline | Person 1 | `services/data_pipeline` | `papers.parquet`, `citations.parquet`, dataset manifest |
| 2. BM25 + evaluation | Person 2 | `services/retrieval` (`bm25.py`, `metrics.py`, `evaluate.py`) | `artifacts/bm25_v1/`, `experiments/baseline_v1/` |
| 3. SPECTER2 + vector search | Person 3 | `services/retrieval` (`specter2.py`) | `artifacts/specter2_index_v1/` |

It ends with the interface handed to the API/frontend (Person 5) and to MLOps (Person 4).

```
OpenAlex API ──► data-pipeline ──► data/processed/openalex_nlp_v1/{papers,citations}.parquet
                 (ingest, filter,          │                         + data/metadata/openalex_nlp_v1.json
                  clean, dedup)            ▼
                                      indexer (services/retrieval)
                                 ┌─────────┴──────────┐
                           BM25 index           SPECTER2 embeddings ─► FAISS IndexFlatIP
                        artifacts/bm25_v1     artifacts/specter2_index_v1
                                 └─────────┬──────────┘
                     search_bm25(query, k) / search_specter2(query, k)  ──► FastAPI (Person 5)
                                           │
                                       evaluate ──► experiments/baseline_v1/
```

---

## Quick start

### Docker (what the MS2 "one command" uses)
```bash
docker compose up --build              # data-pipeline -> indexer
docker compose run --rm evaluate       # BM25 vs SPECTER2 experiment -> experiments/baseline_v1/
```
- Both steps are **idempotent**. A finished OpenAlex pull is not downloaded again, and an index already built from
  the same dataset file (same sha256) is not rebuilt.
- The Docker image uses CPU-only torch. A full cold run in Docker (Test B, 2026-10-09) took **about 16 minutes**:
  - download: 94 s
  - preprocessing: 4 s
  - BM25: 1 s
  - SPECTER2 encoding on CPU: **857 s (22 papers/s)**

  The same encoding takes 112 s on the RTX 5070. Building once on a GPU and sharing `artifacts/` saves this time.

### Local with uv (fast iteration, GPU)
Run these from the repo root:
```bash
uv run --project services/data_pipeline python -m paperlens_data all
uv run --project services/retrieval --extra cu130 python -m paperlens_retrieval build
uv run --project services/retrieval --extra cu130 python -m paperlens_retrieval evaluate
uv run --project services/retrieval --extra cu130 python -m paperlens_retrieval search "retrieval augmented generation" -k 5
```
- Use `--extra cpu` instead of `--extra cu130` on machines without an NVIDIA GPU. Always pass one of the two;
  without it uv installs the default PyPI torch.
- Tests: `uv run --project services/data_pipeline pytest services/data_pipeline` and `uv run --project services/retrieval --extra cu130 pytest services/retrieval`.

### Cost, time and disk (measured 2026-10-09, 20k papers)
| Item | Value |
|---|---|
| OpenAlex cost | **$0.02** (200 list requests at $0.0001). Free: the keyless budget is $0.10/day, and a free API key gives 10x. |
| Download time | 104 s (200 pages x 100 works) |
| Preprocessing | 4 s |
| BM25 build | 1.2 s |
| SPECTER2 encode (RTX 5070, fp32) | 112 s (170 papers/s) |
| SPECTER2 encode (CPU, in Docker on the same laptop) | 857 s (22 papers/s) |
| Evaluation (500 queries x 2 methods) | ~3 s |
| `data/` (raw gzip 29 MB + parquet 26 MB) | 55 MB |
| `artifacts/` (BM25 14 MB + embeddings 59 MB + FAISS 59 MB) | 131 MB |
| `models/` (SPECTER2 base + 2 adapters) | 427 MB |
| Local Python env with CUDA torch | 3.2 GB |
| **Total** | **≈ 4 GB**, well under the 20 GB limit |

---

## Step 1: Data pipeline (`services/data_pipeline`)

### Source and filter
We pull from the OpenAlex REST API `/works` endpoint using cursor paging, 100 works per request, and only the
fields we need (`select=`). The filter, from `config.py`, is:

```
primary_topic.id:T10181|T10028, publication_year:2015-2026, language:en,
type:article|conference-paper|preprint, is_retracted:false      sort=cited_by_count:desc, first 20,000
```

**Why these two topics?** We probed the candidate NLP topics on 2026-10-09 (first 100 most-cited works each):

| Topic | Works (2015–26, en) | Abstract coverage | Mean references |
|---|---|---|---|
| T10181 *Natural Language Processing Techniques* | 24.5k + conference papers | 89% | 68 |
| T10028 *Topic Modeling* (in practice BERT/T5/GPT/LLaMA-era work) | 45.9k + conference papers | 95% | 68 |
| T12031 *Speech and dialogue systems* | 8.6k | 87% | 64 |
| T11550 *Text and Document Classification* | 8.3k | 51% | 78 |

T10181 and T10028 together are the NLP core, about 141k matching works. They have the best abstract coverage and
a dense reference graph. NLP is also a good domain for accessibility: 79.7% of the final corpus is open access
(ACL Anthology, arXiv).

**Why most-cited first?** For a 20k corpus this gives a dense, connected citation graph: on average 10.8 references
per paper point to other papers in the corpus. A random 20k sample would have very few in-corpus links. The
trade-off is a bias toward established papers, which is documented in `experiments/baseline_v1/notes.md`.

### Processing steps (`preprocess.py`) and what each removed
| Step | What happens | Count |
|---|---|---|
| Raw records | as pulled | 20,000 |
| Normalize | rebuild abstracts from `abstract_inverted_index`, strip HTML/JATS tags and "Abstract:" prefixes, flatten authors/venue/topic/OA link | |
| Filter | no title | −2 |
| | proceedings front matter ("Proceedings of …") | −32 |
| Dedup by DOI | keep the record with an abstract / more citations / more references | −24 |
| Dedup by normalized title (≥ 20 chars) | mostly arXiv vs. conference versions of the same paper | −860 |
| **Final papers** | | **19,082** |
| Missing abstract | kept, flagged `has_abstract=False`, searchable by title only | 2,333 (12.2%), including 95 shorter than 20 words |
| Citation edges | from `referenced_works`; duplicates remapped to the kept record; self-citations dropped | 734,563 |
| In-corpus edges | `cited_in_corpus=True` | 206,365 |
| Papers with ≥ 5 in-corpus references | eligible as evaluation queries | 11,939 |

When two records are merged, the dropped record's references are moved onto the kept record, and any citation
that pointed at the dropped id is remapped to the kept id. No graph information is lost.

### Output schema
`data/processed/openalex_nlp_v1/papers.parquet` has one row per paper:

| Column | Type | Notes |
|---|---|---|
| `paper_id` | str | OpenAlex work id, e.g. `W2963403868` (primary key) |
| `doi` | str or null | lower-case, no `https://doi.org/` prefix |
| `title`, `abstract` | str | cleaned; abstract is `""` if missing |
| `has_abstract` | bool | |
| `text` | str | `title + ". " + abstract` (what BM25 indexes) |
| `year`, `publication_date`, `type`, `venue` | | `venue` = primary location source |
| `authors` | list[str] | |
| `primary_topic`, `primary_topic_id` | str | |
| `cited_by_count` | int | global OpenAlex count, as of the pull date |
| `is_oa`, `oa_url`, `url`, `openalex_url` | | `url` = DOI link, else landing page |
| `n_references`, `n_in_corpus_references`, `n_in_corpus_citations` | int | out-degree / in-corpus out-degree / in-corpus in-degree |

`data/processed/openalex_nlp_v1/citations.parquet` has one row per citation edge: `citing_id` (str, always in the
corpus), `cited_id` (str), `cited_in_corpus` (bool).

---

## Versioning (data, models, indexes)

| What | Version id | Where it is recorded (committed to git) |
|---|---|---|
| Dataset | `openalex_nlp_v1` | `data/metadata/openalex_nlp_v1.json`: exact API filter/sort/select, pull date, request count and cost, row counts per step, **sha256 of both parquet files**, code commit |
| BM25 index | `bm25_v1` | `artifacts/bm25_v1/manifest.json`: bm25s version, k1/b, tokenizer, vocab size, dataset version + sha256 |
| SPECTER2 model | `allenai/specter2_base@3447645e`, adapters `allenai/specter2@20815596` and `allenai/specter2_adhoc_query@3f444881` | `artifacts/specter2_index_v1/manifest.json` (full commit hashes) |
| Vector index | `specter2_index_v1` | same manifest: FAISS type/version, dim 768, pooling, normalization, max length, device, encode time, dataset version + sha256 |
| Eval set | `citation_pred_v1` | `experiments/eval_sets/citation_pred_v1__openalex_nlp_v1.json`: the 500 query ids and their relevant ids. **This committed file, not the seed, defines the benchmark**; re-sampling on a re-pulled snapshot picks mostly different queries. |
| Experiment | `baseline_v1` | `experiments/baseline_v1/results.json`: all of the above versions plus the code commit |

Rules enforced in code:
- An index **refuses to load** if its manifest's dataset sha256 or row order differs from the corpus on disk.
- Model weights are downloaded **at an exact Hugging Face commit** into `models/<org--name>/<sha>/`. Queries are
  always encoded with the same commits that encoded the documents.
- Changing the filter, size, preprocessing or index recipe means **bumping the version id**, e.g.
  `openalex_nlp_v2` or `bm25_v2`. The ingest step refuses to reuse a raw pull made with a different config.

Large files (`data/raw`, `data/processed`, index binaries, `models/`) are git-ignored. Only manifests are committed.

> **Reproducibility caveat.** Re-pulling from OpenAlex does not give a byte-identical dataset, even on the same day.
> In Test B (pulled about 1.5 h after the original), the two corpora shared all but **3 of 19,082 papers**:
> - **Cause:** 907 papers are tied at the 20,000th-paper cutoff (14 citations each), and OpenAlex does not order
>   ties consistently.
> - **Everything else matched:** titles, abstracts, citation counts and reference counts were identical for every
>   shared paper; only 15 papers' in-corpus reference counts changed.
> - **Over longer gaps** citation counts also change.
>
> The sha256 in the manifest tells you whether you have the identical dataset. To share the exact v1 data, copy
> `data/raw/openalex_nlp_v1/` (29 MB) or `data/processed/openalex_nlp_v1/` (26 MB); a DVC remote is the natural
> next step for Person 4.

---

## Step 2: BM25 + evaluation

**BM25** (`bm25.py`) uses `bm25s` with the Lucene BM25 variant (k1 = 1.5, b = 0.75).
- **Indexed text:** title + abstract, or the title alone when the abstract is missing.
- **Tokenizer:** lowercase word tokens, English stopwords removed, Snowball English stemmer.
- **Size:** vocab of 33,750 terms; builds in 1.2 s.
- **Query terms not in the corpus** are ignored. If no term matches, the result list is empty.

**Evaluation** (`evaluate.py`, `metrics.py`):
- **Task:** citation prediction. Each query is a corpus paper (title + abstract), chosen only from papers that
  have an abstract and at least 5 in-corpus references. Its relevant set is those in-corpus references, 16.6 on
  average.
- **Ranking:** each method ranks the full corpus to depth 100, with the query paper excluded.
- **Metrics:** Recall@5/10/100, NDCG@10, MAP@100 (normalized by all relevant papers, as trec_eval does) and
  MRR@10, each with a 95% bootstrap CI.
- **Reproducible:** 500 queries sampled with seed 42 and saved to file, so every future model is scored on the
  same queries.
- **Also reported:** how much the two methods' results overlap, the gain from taking the union of both, a
  breakdown by query year, the largest per-query wins for each method, latency (GPU and CPU), and 8
  free-text sample queries.

## Step 3: SPECTER2 + vector search

**Encoder** (`specter2.py`):
- Base model: `allenai/specter2_base` with AdapterHub adapters. We use the pretrained weights and do **not**
  fine-tune.
- **Documents** are encoded as `title [SEP] abstract` (the official recipe) with the *proximity* adapter.
  Truncation at 512 tokens affects 0.1% of papers.
- **Pooling:** [CLS] token, then L2-normalized, giving 768-dim float32 vectors.
- **Short free-text queries** (< 25 words) use the *adhoc_query* adapter, which SPECTER2 trained to land in the
  same space as proximity embeddings. Longer, paper-like queries use the *proximity* adapter.

**Vector database:** FAISS `IndexFlatIP`. With normalized vectors, inner product equals cosine similarity, so
this is exact search. It was chosen as the simplest option: one file and no server. At 19k x 768 a search takes
well under 1 ms. An approximate index (HNSW/IVF) only becomes worthwhile at around 1M papers.

## Results (`experiments/baseline_v1/`)

| Method | Recall@5 | Recall@10 | Recall@100 | NDCG@10 | MAP@100 | MRR@10 |
|---|---|---|---|---|---|---|
| BM25 | 0.054 | 0.082 | 0.238 | 0.138 | 0.061 | 0.313 |
| SPECTER2 | 0.060 | 0.086 | 0.285 | 0.142 | 0.070 | 0.332 |

| Latency per query, k=10, title + abstract query | p50 | p95 |
|---|---|---|
| BM25 (any runtime) | ~1 ms | 1.5–2.2 ms |
| SPECTER2, RTX 5070 (native Windows) | 15 ms | 19 ms |
| SPECTER2, CPU (native Windows) | 62 ms | 86 ms |
| SPECTER2, CPU (**Docker** on the same laptop, WSL2) | 79 ms | 224 ms |

The Docker CPU row is what the containerized API will see. Its p95 is about 2.6x the native one, most likely
because of CPU scheduling in the WSL2 VM. That is still interactive, but worth re-measuring on the deployment VM.

`notes.md` covers interpretation, caveats (citation-label leakage, time leakage, popularity bias) and the
MS3 plan. Example queries with both methods' top 5 are in `sample_queries.md`.

---

## Interface for the API (Person 5) and integration (Person 4)

```python
from paperlens_retrieval import load, search_bm25, search_specter2, get_paper, versions

load()   # once at startup: loads corpus + both indexes + SPECTER2 (~5 s); otherwise lazy on first call

search_bm25("retrieval augmented generation", k=5)      -> list[SearchResult]
search_specter2("retrieval augmented generation", k=5)  -> list[SearchResult]
get_paper("W2963403868")                                -> dict | None
versions()  -> {"dataset_version": "openalex_nlp_v1", "bm25_index": "bm25_v1", "specter2_index": ..., ...}
```

Every result has exactly these keys, in this order (`schema.py`):

```json
{"rank": 1, "paper_id": "W4389761608", "title": "PaperQA: Retrieval-Augmented Generative Agent for Scientific Research",
 "year": 2023, "venue": "arXiv (Cornell University)", "authors": ["Jakub Lála", "Odhran O’Donoghue", "..."],
 "url": "https://doi.org/10.48550/arxiv.2312.07559", "oa_url": "https://arxiv.org/pdf/2312.07559",
 "abstract_snippet": "Large Language Models (LLMs) generalize well across language...", "score": 9.661334, "method": "bm25"}
```

Contract details:
- **Score scale:** `score` is only comparable within one method. BM25 scores are unbounded and positive;
  SPECTER2 scores are cosines.
- **Errors:** an empty query or k outside 1..100 raises `ValueError`. Map it to HTTP 422.
- **Extras on the class:** `PaperLensRetriever` additionally offers `exclude_ids=` and
  `search_by_paper(paper_id, method, k)` for the "select an existing paper" flow from the proposal.
- **Thread safety:** the functions are safe to call from FastAPI worker threads. SPECTER2 encoding is serialized
  with a lock.
- **Paths:** set by environment variables, defaulting to repo-relative folders: `PAPERLENS_DATA_DIR`,
  `PAPERLENS_ARTIFACTS_DIR`, `PAPERLENS_MODEL_DIR`, `PAPERLENS_DATASET_VERSION`. The `paperlens/retrieval`
  Docker image already sets them to `/data`, `/artifacts` and `/models`.
- **Using it from the API service**, either:
  - add `paperlens-retrieval = { path = "../retrieval" }` as a uv path dependency, or
  - build the API image `FROM paperlens/retrieval`.

## Questions every team member should be able to answer
- **How do we filter NLP?** OpenAlex primary topics T10181 and T10028; English; 2015–2026; articles, conference
  papers and preprints; not retracted; the 20k most cited.
- **Missing abstracts?** 12.2% of papers. They are kept with a flag and searched by title only, both in BM25 and
  in SPECTER2 (title-only input).
- **Duplicates?** We dedup by id, then DOI, then normalized title. Duplicates are merged, not just dropped, and
  citations are remapped to the kept record.
- **What does BM25 do?** It scores term overlap, weighted by how rare each term is (IDF) and normalized for
  document length (k1 controls term-frequency saturation, b controls length normalization). It is the baseline
  because it is fast, interpretable and strong when the query and the paper use the same words. It fails on
  vocabulary mismatch.
- **What does SPECTER2 embed?** `title [SEP] abstract` → the [CLS] vector, with task adapters. Similar papers end
  up close together because SPECTER was trained so that papers which cite each other have nearby embeddings.
- **How does vector search work?** Encode the query, then take the inner product with all 19k normalized document
  vectors (exact cosine) and return the top k.
- **How is everything versioned?** Through manifests holding dataset sha256 values and model commit hashes, and
  indexes refuse to load if they don't match the data (see "Versioning" above).
- **What happens if preprocessing changes?** Bump the dataset version. The new parquet hash invalidates the old
  indexes, `build` rebuilds them, and the evaluation reruns on the same query ids.
