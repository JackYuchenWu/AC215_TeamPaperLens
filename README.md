# PaperLens

AC215 project by Ryan Lu, Zongmian Wu, Sijia Zhao, James Yan and Jack Wu.

PaperLens finds related NLP papers from a DOI, title or text query. It combines keyword and semantic search
to help researchers find scientifically related work.

## Features

- [x] OpenAlex collection, metadata cleaning and deduplication
- [x] BM25 keyword search and SPECTER2 semantic search
- [x] Combined keyword and semantic rankings using rank fusion
- [x] Retrieval quality and popularity bias evaluation
- [x] DOI, title and text search with paper details
- [x] Docker pipeline for ingestion, indexing and the API
- [ ] Expanded corpus with PDF links and alternate DOIs
- [ ] Recommendation reasons based on matching terms or semantic similarity
- [ ] Final evaluation on a fixed relevance benchmark
- [ ] Frontend container for a complete Docker setup
- [ ] Cloud deployment and concurrent search testing
- [ ] _Optional_: citation graph features (to be discussed)

## Quick start

### Prerequisites

- Docker with Compose
- Node.js 18 or later with npm
- [OpenAlex API key](https://openalex.org/settings/api)

### Run

Set `OPENALEX_API_KEY=your_key` in a root `.env` file.

```bash
docker compose up --build  # Start backend
```

In another terminal, start the frontend:

```bash
cd services/frontend
npm ci
npm run dev
```

| Service | Address |
| --- | --- |
| Frontend | [http://localhost:5173](http://localhost:5173) |
| API | [http://localhost:8000](http://localhost:8000) |

Optional checks from the repo root:

```bash
docker compose exec api python -m paperlens_api.smoke  # Check API
docker compose run --rm evaluate                      # Run evaluation
```

See [local setup](docs/retrieval_core.md), [API docs](docs/api.md) and
[frontend setup](services/frontend/README.md) for details.

## Layout

```
services/data_pipeline/   Data ingestion
services/retrieval/       Search and evaluation
services/api/             Backend API
services/frontend/        Web interface
data/metadata/            Dataset manifests
artifacts/               Index manifests
experiments/              Benchmarks and results
logs/                     Runtime logs
docs/                     Documentation
```
