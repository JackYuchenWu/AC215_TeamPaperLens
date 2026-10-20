# Frontend App

React web app for PaperLens: search by DOI, title or abstract, result cards with BM25 and SPECTER2 scores, a
paper details sheet, PDF download, and About / Evaluation pages. It calls the API described in
[`docs/api_contract.md`](../../docs/api_contract.md). "Why this paper?" is a placeholder until MS3.

## Run

Needs Node 18+.

```bash
cd src/frontend-app
npm install
npm run dev          # http://localhost:5173, against the API at http://localhost:8000 (docker compose up)
npm run dev:mock     # no backend: mock API in src/api/mock.ts
npm test             # vitest unit tests in tests/
npm run build        # type-check and build to dist/
```

In Docker, `docker compose up --build` serves the built app with nginx at http://localhost:3000 once
`api-service` is healthy. The image is built with the repo root as context because the About and Evaluation
pages import committed results (`data/metadata/`, `artifacts/*/manifest.json`, `experiments/baseline_v1/`,
`experiments/content_v1/`) at build time.

The API URL is `VITE_API_BASE` (default `http://localhost:8000`). Locally, set it in `.env.local`; in Docker it
is a build arg taken from `PAPERLENS_API_BASE`.

Mock mode returns contract-shaped responses built from the papers in
`experiments/baseline_v1/sample_queries.json`, ranked by word overlap, with placeholder citation counts. A
banner shows when it is on.
