# PaperLens: content-first discovery of related NLP papers

AC215 project. Ryan Lu, Zongmian Wu, Sijia Zhao, James Yan, Jack Wu.

PaperLens takes a paper's DOI, its title, or any text (an idea, an abstract) and returns related NLP papers,
with the aim of surfacing **relevant papers that keyword search and popularity would miss**.

## Research question (revised after the MS1 feedback)
> Do content-only hybrid retrieval methods, which Basseri, Protopapas et al. (2026) found effective for
> astrophysics citation recommendation, carry over to related-paper discovery in NLP? And how much popularity
> bias does each retrieval signal introduce?

**Why the question changed.** The MS1 plan ranked papers with citation-graph features. Our own measurements
(`experiments/bias_v1`) showed that citation-derived labels reward popularity:
- re-ranking by citation count alone raised NDCG@10 by 37% without retrieving better content;
- so citation features could not be validated that way.

PaperLens is therefore content-first:
- **Ranking:** hybrid BM25 + dense retrieval.
- **Graph signals:** only for auditing bias.
- **Evaluation:** popularity-aware. The primary metric is **long-tail NDCG@10**, measured on relevant papers
  outside the 10% most cited, plus the share of famous papers in the top 10.

Evidence for the revised scope: [bias audit](experiments/bias_v1/report.md) and
[content-first evaluation](experiments/content_v1/report.md).

## Status
| Component | Location | Status |
|---|---|---|
| OpenAlex ingestion + preprocessing | `services/data_pipeline` | `openalex_nlp_v1`: 19,082 papers, 734k citation edges. `openalex_nlp_v2` profile ready: all NLP-topic works, missing-language works kept, PDF links, DOI aliases. |
| Retrieval | `services/retrieval` | BM25, SPECTER2, general-purpose dense encoders (bge-large, Qwen3-Embedding-0.6B), **hybrid rank fusion** |
| Evaluation | `services/retrieval`, `experiments/` | `content_v1`: survey benchmark (expert-curated) + citation benchmark, time-aware, long-tail and exposure metrics, popularity control. Best so far: Qwen3-Embedding-0.6B (alone or fused with BM25), +0.027 long-tail NDCG@10 over SPECTER2. Earlier: `baseline_v1` (MS2), `bias_v1` (feedback evidence). |
| PaperLens API (FastAPI) | `services/api` | implements `docs/api_contract.md`; ranking `retrieval_policy_v2` = hybrid |
| Frontend (React + Vite) | `services/frontend` | runs against the API (`npm run dev`) or a mock (`npm run dev:mock`) |
| Docker Compose pipeline | `docker-compose.yml` | data-pipeline → indexer → api (→ evaluate); frontend container to be added |

## Run
```bash
docker compose up --build              # OpenAlex -> corpus -> indexes -> API on http://localhost:8000 (docs: /docs)
docker compose exec api python -m paperlens_api.smoke   # end-to-end API check (second terminal)
docker compose run --rm evaluate       # baseline experiment
```
- **OpenAlex key:** a fresh pull needs a free key from https://openalex.org/settings/api. Since October 2026,
  OpenAlex refuses cursor paging past the first page without one. Put `OPENALEX_API_KEY=...` in a `.env`
  file next to `docker-compose.yml`. Already-finished pulls are reused and don't need the key.
- **Frontend:** [services/frontend/README.md](services/frontend/README.md)
- **Local development without Docker (uv, GPU), versioning, schemas and results:**
  [docs/retrieval_core.md](docs/retrieval_core.md)
- **Scope and evaluation:** [bias audit](experiments/bias_v1/report.md) and
  [content-first evaluation](experiments/content_v1/report.md)
- **API contract:** [docs/api_contract.md](docs/api_contract.md)
- **API run, test and design notes:** [docs/api.md](docs/api.md)
- **Step-by-step Docker test procedure:** [docs/docker_testing.md](docs/docker_testing.md)
- **Project references:** [proposal](docs/proposal/PaperLens%20Proposal.pdf),
  [course guidelines](docs/course/AC%20215%20Project%20Guidelines.md), and
  [archived planning notes](docs/archive/Pre%20Project%20Outline.txt)

## Layout
```
services/data_pipeline/   OpenAlex ingestion + preprocessing  (Dockerfile, pyproject.toml, uv.lock)
services/retrieval/       BM25, dense encoders, FAISS, fusion, evaluation (Dockerfile, pyproject.toml, uv.lock)
services/api/             FastAPI over the retrieval core     (Dockerfile, pyproject.toml, uv.lock)
services/frontend/        React + Vite web app                (package.json)
data/metadata/            dataset version manifests (committed); data/raw + data/processed are git-ignored
artifacts/*/manifest.json index version manifests (committed); index binaries are git-ignored
experiments/              eval sets, metrics, reports, sample queries
logs/                     generated pipeline and API logs (git-ignored)
docs/                     setup and API documentation, proposal, course references, archived planning
```

Generated logs and Docker Desktop exports are kept out of Git. Committed experiment reports,
metrics, evaluation sets and version manifests preserve the recorded results.
