# PaperLens

AC215 project by Ryan Lu, Zongmian Wu, Sijia Zhao, James Yan and Jack Wu.

PaperLens finds related NLP papers. You can give it a DOI, a paper title, or just a piece of text such as an
abstract or a rough idea. We care most about papers that are relevant but easy to miss with keyword search or
when results are sorted by popularity.

## Research question

This was revised after the MS1 feedback:

> Basseri, Protopapas et al. (2026) found that content-only hybrid retrieval works well for citation recommendation
> in astrophysics. Does it also work for finding related NLP papers, in particular relevant papers outside the
> most-cited 10%? And how far does each signal (BM25, dense embeddings, and their fusion) push the top results
> toward papers that are already popular?

In MS1 we planned to rank papers using citation-graph features. When we tested this (`experiments/bias_v1`),
we found that the labels in a citation benchmark are much more popular than the corpus as a whole: 59% of them
are in the top 10% by citations. Boosting SPECTER2's results by citation count raised NDCG@10 by 37% (0.142 to
0.195) even though the content was no better, so a citation-based reranker can't be fairly validated on labels
like these.

So we switched to a content-first design. Papers are ranked with hybrid BM25 + dense retrieval, and the
citation graph is only used to check for bias. Our main metric is long-tail NDCG@10, computed on relevant papers
outside the 10% most cited, and we report it alongside the share of the top 10 that are highly cited. More
detail is in [docs/ms1_feedback_response.md](docs/ms1_feedback_response.md), with the supporting results in
`experiments/bias_v1/` and `experiments/content_v1/`.

## Status

| Component | Location | Status |
|---|---|---|
| OpenAlex ingestion and preprocessing | `services/data_pipeline` | `openalex_nlp_v1` has 19,082 papers and 734k citation edges. The `openalex_nlp_v2` profile is ready: all NLP-topic works, works with missing language kept, PDF links and DOI aliases. |
| Retrieval | `services/retrieval` | BM25, SPECTER2, general dense encoders (bge-large, Qwen3-Embedding-0.6B) and hybrid rank fusion |
| Evaluation | `services/retrieval`, `experiments/` | `content_v1` uses a survey benchmark (expert-curated) and a citation benchmark, with time-aware splits, long-tail and exposure metrics and a popularity control. Qwen3-Embedding-0.6B is currently best, on its own or fused with BM25, at +0.027 long-tail NDCG@10 over SPECTER2. Older runs: `baseline_v1` (MS2) and `bias_v1` (evidence for the feedback response). |
| API (FastAPI) | `services/api` | Implements `docs/api_contract.md`. Ranking policy `retrieval_policy_v2` is the hybrid. |
| Frontend (React + Vite) | `services/frontend` | Runs against the API (`npm run dev`) or a mock (`npm run dev:mock`) |
| Docker Compose pipeline | `docker-compose.yml` | data-pipeline → indexer → api (→ evaluate). Frontend container not added yet. |

## Running it

```bash
docker compose up --build              # OpenAlex -> corpus -> indexes -> API on http://localhost:8000 (docs at /docs)
docker compose exec api python -m paperlens_api.smoke   # end-to-end API check, in a second terminal
docker compose run --rm evaluate       # baseline experiment
```

A fresh OpenAlex pull needs a free API key from https://openalex.org/settings/api. Since October 2026 OpenAlex
won't page past the first page of results without one. Put `OPENALEX_API_KEY=...` in a `.env` file next to
`docker-compose.yml`. Pulls that have already finished are reused and don't need the key.

To run things without Docker (uv, GPU), see [docs/retrieval_core.md](docs/retrieval_core.md), which also covers
versioning, schemas and results. The API is documented in [docs/api_contract.md](docs/api_contract.md) and
[docs/api.md](docs/api.md), the frontend in [services/frontend/README.md](services/frontend/README.md), and
[docs/docker_testing.md](docs/docker_testing.md) walks through testing the Docker setup step by step.

## Layout

```
services/data_pipeline/   OpenAlex ingestion and preprocessing  (Dockerfile, pyproject.toml, uv.lock)
services/retrieval/       BM25, dense encoders, FAISS, fusion, evaluation (Dockerfile, pyproject.toml, uv.lock)
services/api/             FastAPI on top of the retrieval code  (Dockerfile, pyproject.toml, uv.lock)
services/frontend/        React + Vite web app                  (package.json)
data/metadata/            dataset version manifests (committed); data/raw and data/processed are git-ignored
artifacts/*/manifest.json index version manifests (committed); index binaries are git-ignored
experiments/              eval sets, metrics, reports, sample queries
logs/                     pipeline and API run logs (MS2 evidence)
docs/                     documentation
```
