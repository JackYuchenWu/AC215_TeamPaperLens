# PaperLens retrieval core: data, BM25, SPECTER2, hybrid fusion

| Step | Code | Output |
|---|---|---|
| 1. Data pipeline | `src/data-collector` (`paperlens_data`), `src/data-processor` (`paperlens_processor`) | `data/processed/<version>/{papers,citations}.parquet`, `data/metadata/<version>.json` |
| 2. BM25 + evaluation | `src/data-processor` (`paperlens_retrieval/bm25.py`), `src/model-training` (`paperlens_eval`) | `artifacts/bm25_v1/`, `experiments/baseline_v1/` |
| 3. SPECTER2 + vector search | `paperlens_retrieval/specter2.py`, `vector_store.py` | `artifacts/specter2_index_v1/`, ChromaDB collection |
| 4. Hybrid fusion, dense encoders, long-tail evaluation | `paperlens_retrieval/fusion.py`, `dense.py`; `paperlens_eval/benchmark.py`, `bias.py` | `artifacts/dense_*_v1/`, `experiments/content_v1/`, `experiments/bias_v1/` |

## Running it

Docker (CPU torch):
```bash
docker compose up --build                       # chromadb, data-collector -> data-processor -> api-service -> frontend-app
docker compose run --rm model-training evaluate # also: latency, bias, benchmark
```
Every step is idempotent: a finished pull is not downloaded again, and an index built from the same dataset
file (same sha256) is not rebuilt.

Locally with uv, from the repo root. Use `--extra cpu` instead of `--extra cu130` without an NVIDIA GPU; always
pass one or uv installs the default PyPI torch. Local runs default to `PAPERLENS_VECTOR_STORE=exact` (in-process
exact cosine, no ChromaDB). A fresh pull needs `OPENALEX_API_KEY` in the environment.
```bash
uv run --project src/data-collector python -m paperlens_data ingest
uv run --project src/data-processor --extra cu130 python -m paperlens_processor preprocess
uv run --project src/data-processor --extra cu130 python -m paperlens_processor index --device cuda
uv run --project src/data-processor --extra cu130 python -m paperlens_processor search "retrieval augmented generation" -k 5
uv run --project src/data-processor --extra cu130 python -m paperlens_processor build-dense --model all
uv run --project src/model-training --extra cu130 python -m paperlens_eval evaluate    # -> experiments/baseline_v1/
uv run --project src/model-training --extra cu130 python -m paperlens_eval bias        # -> experiments/bias_v1/
uv run --project src/model-training --extra cu130 python -m paperlens_eval benchmark   # -> experiments/content_v1/
```
`paperlens_processor all` runs preprocess, index and (with `PAPERLENS_VECTOR_STORE=chroma`) load-vectors.

Tests:
```bash
uv run --project src/data-collector pytest src/data-collector
uv run --project src/data-processor --extra cu130 pytest src/data-processor
uv run --project src/model-training --extra cu130 pytest src/model-training
```

Cost and time, measured 2026-10-09 on 19,082 papers:

| Item | Value |
|---|---|
| OpenAlex cost | $0.02 (200 list requests at $0.0001). Keyless budget is $0.10/day; a free key gives 10x. Since October 2026 paging past page 1 returns 401 without `OPENALEX_API_KEY`. |
| Download | 104 s (200 pages x 100 works) |
| Preprocessing | 4 s |
| BM25 build | 1.2 s |
| SPECTER2 encode | 112 s on an RTX 5070 (170 papers/s); 857 s on CPU in Docker (22 papers/s) |
| Evaluation (500 queries x 2 methods) | ~3 s |
| Disk | `data/` 55 MB, `artifacts/` ~72 MB (BM25 14 MB + embeddings 58 MB), `models/` 428 MB, CUDA Python env 3.2 GB; about 4 GB in total |

A cold Docker run on CPU took about 16 minutes, almost all of it SPECTER2 encoding. Building the index once on a
GPU and sharing `artifacts/` avoids that (see the README).

## Step 1: Data pipeline

OpenAlex `/works`, cursor paging, 100 works per request, only the needed fields (`select=`). Filter, from
`paperlens_data/config.py`:
```
primary_topic.id:T10181|T10028, publication_year:2015-2026, language:en,
type:article|conference-paper|preprint, is_retracted:false      sort=cited_by_count:desc, first 20,000
```
T10181 (*Natural Language Processing Techniques*) and T10028 (*Topic Modeling*, in practice BERT/T5/GPT-era work)
had the best abstract coverage (89% and 95%) and dense reference lists among the NLP topics we probed. Sorting by
citations gives a connected citation graph (about 11 in-corpus references per paper); a random 20k sample would
have few in-corpus links. The cost is a bias toward established papers, which Step 4 measures.

Preprocessing (`paperlens_processor/preprocess.py`) rebuilds abstracts from `abstract_inverted_index`, strips
HTML/JATS tags and "Abstract:" prefixes, drops untitled records and proceedings front matter, then dedups by DOI and
by normalized title (mostly arXiv vs. conference versions). Merged records keep the dropped record's references,
and citations to the dropped id are remapped, so no graph information is lost. Papers without an abstract are kept
with `has_abstract=False` and searched by title only.

Counts from the committed manifest `data/metadata/openalex_nlp_v1.json` (pulled 2026-10-20):

| Step | Count |
|---|---|
| Raw records | 20,000 |
| Front matter removed | 29 |
| Duplicates by DOI / by title | 24 / 398 |
| Final papers | 19,549 |
| Missing abstract | 2,349 (12.0%) |
| Citation edges / in-corpus edges | 681,383 / 225,663 |
| Papers with >= 5 in-corpus references (eligible eval queries) | 12,387 |
| Open access | 82.2% |

`baseline_v1` and `content_v1` below were run on the earlier 2026-10-09 pull (19,082 papers), as recorded in
their `results.json`.

`papers.parquet` has one row per paper keyed by OpenAlex `paper_id` (column types are in the manifest's
`schema`); `citations.parquet` has `citing_id`, `cited_id`, `cited_in_corpus`.

## Versioning

| What | Version | Recorded in (committed) |
|---|---|---|
| Dataset | `openalex_nlp_v1` | `data/metadata/openalex_nlp_v1.json`: API filter/sort/select, pull date, request count and cost, counts per step, sha256 of both parquet files, code commit |
| BM25 index | `bm25_v1` | `artifacts/bm25_v1/manifest.json`: bm25s version, k1/b, tokenizer, vocab size, dataset sha256 |
| SPECTER2 | `allenai/specter2_base@3447645e`, adapters `allenai/specter2@20815596`, `allenai/specter2_adhoc_query@3f444881` | `artifacts/specter2_index_v1/manifest.json` (full hashes, pooling, max length, device, encode time, embeddings sha256, dataset sha256) |
| Vector store | ChromaDB collection `specter2_index_v1__openalex_nlp_v1` | collection metadata holds the embeddings sha256 |
| Dense encoders | `dense_bge-large_v1`, `dense_qwen3-0.6b_v1` | `artifacts/dense_*_v1/manifest.json` (`hf_revision`) |
| Eval sets | `citation_pred_v1`, `survey_v1` | `experiments/eval_sets/*__openalex_nlp_v1.json` (query ids and relevant ids) |
| Experiments | `baseline_v1`, `bias_v1`, `content_v1` | `experiments/*/results.json`: all versions above plus the code commit |

- An index or ChromaDB collection is refused if its dataset or embeddings sha256 does not match the files on disk,
  and the data-processor rebuilds it.
- Model weights are downloaded at an exact Hugging Face commit into `models/<org--name>/<sha>/`; queries use the
  same commits as the documents.
- Changing the filter, preprocessing or index recipe means a new version id (`openalex_nlp_v2`, `bm25_v2`). Ingest
  refuses to reuse a raw pull made with a different config.
- `data/raw`, `data/processed`, index binaries and `models/` are git-ignored; manifests are committed.

Re-pulls are not identical (ties at the 20,000th-paper cutoff are ordered inconsistently, and citation counts
drift), so the sha256 says whether two copies match, and the committed eval-set files, not the seed, define the
benchmarks.

## Step 2: BM25 + evaluation

BM25 (`bm25.py`): `bm25s`, Lucene variant, k1 = 1.5, b = 0.75, over title + abstract (title only if the abstract
is missing). Lowercase word tokens, English stopwords removed, Snowball English stemmer. Vocabulary 34,340 terms on
the current corpus; builds in about 2 s. Query terms not in the vocabulary are ignored.

Evaluation (`paperlens_eval/evaluate.py`, `metrics.py`), task citation prediction:
- Query = a corpus paper (title + abstract) with an abstract and >= 5 in-corpus references; relevant set = those
  references (16.6 on average). 500 queries, seed 42, saved to `citation_pred_v1`.
- Each method ranks the full corpus to depth 100, query paper excluded.
- Recall@5/10/100, NDCG@10, MAP@100 (normalized by all relevant papers, as trec_eval does), MRR@10, each with a
  95% bootstrap CI. Also overlap between methods, per-year breakdown, latency, and 8 free-text sample queries.

## Step 3: SPECTER2 + vector search

- `allenai/specter2_base` with AdapterHub adapters, pretrained, not fine-tuned.
- Documents: `title [SEP] abstract` with the proximity adapter, max 512 tokens (0.1% truncated); [CLS] pooling,
  L2-normalized, 768-dim float32.
- Queries under 25 words use the adhoc_query adapter; longer, paper-like queries use proximity.
- Vector store (`vector_store.py`, `PAPERLENS_VECTOR_STORE`): `chroma` in Docker, a ChromaDB 1.5.9 collection
  (HNSW, cosine, ef_construction 200, max_neighbors 32, ef_search 200) that returns 99.9% of the exact top 100 on
  this corpus; `exact` locally and in tests, a numpy inner product over the normalized vectors.

## Step 4: Hybrid fusion, dense encoders, long-tail evaluation

After the MS1 feedback ([ms1_feedback_response.md](ms1_feedback_response.md)) we rank on content only and
evaluate on the long tail, because citation-derived labels reward popularity.

Hybrid retrieval (`fusion.py`, `search_hybrid`, API default `retrieval_policy_v2`): weighted reciprocal rank
fusion, score(d) = sum over methods of w / (m + rank(d)), with SPECTER2 0.6, BM25 0.4, m = 60, top 100 candidates
per method, ties broken in first-seen order (dense list first). The weights are the setting reported by Basseri,
Protopapas et al. (2026). Ranks are fused instead of scores because BM25 scores are unbounded and cosines are not.

Dense encoders (`paperlens_processor build-dense --model bge-large|qwen3-0.6b|all`), searched exactly:

| Encoder | Revision | Pooling | Precision | Max tokens | Query prefix |
|---|---|---|---|---|---|
| SPECTER2 + adapters | see its manifest | CLS | fp32 | 512 | none (adapter by query length) |
| BAAI/bge-large-en-v1.5 | `d4aa6901` | CLS | fp32 | 512 | "Represent this sentence for searching relevant passages: " |
| Qwen/Qwen3-Embedding-0.6B | `97b0c614` | last token (left padding) | fp16 | 512 | "Instruct: Given a description of a research topic, retrieve related scientific papers / Query: " |

Each index took about 4 minutes on the RTX 5070.

Benchmark (`paperlens_eval benchmark`, experiment `content_v1`):
- `survey_v1` (primary, 328 queries): NLP surveys in the corpus (title matches the survey patterns in
  `evaluate.py`, >= 40 references, >= 10 in corpus), relevant set = their in-corpus references.
- `citation_pred_v1` (secondary, the 500 baseline queries).
- Time-aware: only papers published in or before the query's year can be returned.
- Primary metric: long-tail NDCG@10, counting only relevant papers outside the 10% most cited (>= 134 citations).
  Head share@10 is the share of the top 10 from that 10%.
- Control: "popularity boost" fuses the SPECTER2 top 300 (0.6) with the same 300 sorted by citations (0.4).
- Paired bootstrap 95% CIs against SPECTER2.

## Results

`experiments/baseline_v1/` (citation prediction, 500 queries):

| Method | Recall@5 | Recall@10 | Recall@100 | NDCG@10 | MAP@100 | MRR@10 |
|---|---|---|---|---|---|---|
| BM25 | 0.054 | 0.082 | 0.238 | 0.138 | 0.061 | 0.313 |
| SPECTER2 | 0.060 | 0.086 | 0.285 | 0.142 | 0.070 | 0.332 |

Latency per query (k=10, title + abstract query), p50 / p95: BM25 ~1 ms / 1.5–2.2 ms; SPECTER2 on the RTX 5070
15 / 19 ms; on CPU (native Windows) 62 / 86 ms; on CPU in Docker (WSL2) 79 / 224 ms.

`experiments/content_v1/report.md`, long-tail NDCG@10:

| Method | Survey | Citation | Head share@10 (surveys) |
|---|---|---|---|
| Qwen3-Embedding-0.6B | 0.172 | 0.201 | 24.0% |
| hybrid(Qwen3 + BM25) | 0.168 | 0.203 | 22.8% |
| hybrid(bge-large + BM25) | 0.165 | 0.186 | 23.1% |
| bge-large | 0.161 | 0.178 | 24.0% |
| hybrid(SPECTER2 + BM25), API default | 0.158 | 0.189 | 22.4% |
| SPECTER2 | 0.146 | 0.171 | 21.7% |
| BM25 | 0.140 | 0.165 | 18.8% |
| control: popularity boost | 0.094 | 0.114 | 55.8% |

- Fusing BM25 helps SPECTER2 and bge-large, reproducing the paper's result in NLP.
- Qwen3-Embedding-0.6B is the best encoder on both benchmarks (+0.027 over SPECTER2, 95% CI above zero on both);
  fusing BM25 on top of it adds nothing measurable.
- The popularity control wins plain NDCG@10 but loses badly on the long tail, which is why the long tail is the
  headline metric.

Caveats (label leakage, time leakage, popularity bias) are in `experiments/baseline_v1/notes.md`; example
queries in `sample_queries.md`.

Next iteration (MS3):
- `retrieval_policy_v3` = hybrid(Qwen3 + BM25), after measuring Qwen3's CPU query latency in the API container.
- Rerun the benchmarks on the v2 corpus.

## Python interface

```python
from paperlens_retrieval import load, search_bm25, search_specter2, search_hybrid, get_paper, versions

load()                                                  # optional; otherwise lazy on first call
search_hybrid("retrieval augmented generation", k=5)    # -> list[SearchResult]; also search_bm25, search_specter2
get_paper("W2963403868")                                # -> dict | None
versions()                                              # dataset and index versions
```
Result fields are fixed in `schema.py`; scores are only comparable within one method. An empty query or k
outside 1..100 raises `ValueError`. SPECTER2 encoding is serialized with a lock, so the functions are safe from
FastAPI worker threads. api-service and model-training install the library as the uv path dependency
`paperlens-data-processor`.
