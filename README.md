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
- [x] Docker services for data processing, API and frontend
- [x] ChromaDB storage for semantic search vectors
- [ ] Expanded corpus with PDF links and alternate DOIs
- [ ] Recommendation reasons based on matching terms or semantic similarity
- [ ] Final evaluation on a fixed relevance benchmark
- [ ] Cloud deployment and concurrent search testing
- [ ] _Optional_: citation graph features (to be discussed)

## Quick start

### Prerequisites

- Docker with Compose v2
- [OpenAlex API key](https://openalex.org/settings/api)

### Run

Copy `.env.example` to `.env` and set `OPENALEX_API_KEY=your_key`.

```bash
docker compose up --build -d  # Start services
```

The first run downloads data and builds indexes.

| Service | Address |
| --- | --- |
| Frontend | [http://localhost:3000](http://localhost:3000) |
| API | [http://localhost:8000](http://localhost:8000) |
| ChromaDB | [http://localhost:8001](http://localhost:8001) |

Optional checks from the repo root:

```bash
docker compose exec api-service python -m paperlens_api.smoke  # Check API
docker compose run --rm model-training evaluate              # Run evaluation
```

See [local setup](docs/retrieval_core.md), [API docs](docs/api.md) and
[frontend setup](src/frontend-app/README.md) for details.

## Layout

```
src/data-collector/      Data collection
src/data-processor/      Cleaning and indexing
src/model-training/      Retrieval evaluation
src/api-service/         Backend API
src/frontend-app/        Web interface
data/metadata/           Dataset manifests
artifacts/               Index manifests
experiments/             Benchmarks and results
logs/                    Milestone run evidence
docs/                    Documentation
```
