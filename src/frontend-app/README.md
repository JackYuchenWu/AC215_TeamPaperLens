# Frontend App

The PaperLens web app: one search box for a DOI, a title or an abstract, paper cards with
"Why this paper?" (MS3 placeholder), a details sheet, PDF download, and the About and
Evaluation pages used for the milestone presentation. It talks only to the API described in
[`docs/api_contract.md`](../../docs/api_contract.md).

## Run it

Needs Node 18+ (20 or 22 recommended).

```bash
cd src/frontend-app
npm install
npm run dev:mock     # no backend needed: demo data from experiments/baseline_v1
npm run dev          # real API at http://localhost:8000 (start it with `docker compose up`)
```

Open http://localhost:5173.

**In Docker** (service `frontend-app` in the one-command pipeline): `docker compose up --build` from the repo
root serves the built site with nginx on http://localhost:3000 once `api-service` is healthy. The image is built from
[`Dockerfile`](Dockerfile) with the repo root as context, because the About and Evaluation pages import
committed results. The browser calls the API at `VITE_API_BASE`, a build arg set from `PAPERLENS_API_BASE`
(default `http://localhost:8000`).

| Script | What it does |
|---|---|
| `npm run dev` | Dev server against the real API (`VITE_API_BASE`, default `http://localhost:8000`) |
| `npm run dev:mock` | Dev server with the built-in mock API (`src/api/mock.ts`) |
| `npm run build` | Type-check and build to `dist/` |
| `npm run preview` | Serve the built `dist/` |
| `npm test` | Unit tests in `tests/` (vitest): card scores, author line, links, file names |

The API already allows any origin (`PAPERLENS_CORS_ORIGINS=*`). Before deploying, set it to
the frontend's origin, for example `http://localhost:5173`.

To point at another API, create `.env.local` with `VITE_API_BASE=http://host:8000`.

## How it follows the contract

| Contract rule | Where |
|---|---|
| Wait for `GET /health`; on 503 show "Preparing" and retry | `src/lib/useHealth.ts`, nav status pill, home search box |
| `POST /api/v1/searches` with `page_size: 20`, then cursor pages | `src/pages/Search.tsx` (`useInfiniteQuery`, infinite scroll + Load more) |
| `404 search_not_found` / `410 search_expired`: re-run the query | `src/pages/Search.tsx` |
| Show rank first; scores only with their metric name | `src/components/PaperCard.tsx` |
| Exact match badge, "et al." from `author_count`, `null` fields hidden | `src/components/PaperCard.tsx` |
| Read paper prefers `links.open_access`, then `links.publication` | `src/lib/format.ts` |
| Download only when `download.available`; 409/502/504 offer Read paper | `src/components/DownloadButton.tsx` |
| Details keep loaded cards and scroll position | `src/components/PaperSheet.tsx` (sheet over results, `?paper=` in the URL) |
| Empty states `doi_not_in_corpus`, `no_relevant_papers` | `src/pages/Search.tsx` |

## Where the numbers come from

The About and Evaluation pages import these committed files at build time (`@repo` is the repo
root), so they update when the experiments are re-run:

- `data/metadata/openalex_nlp_v1.json`: corpus size, citation edges, cleaning, year distribution
- `artifacts/bm25_v1/manifest.json`, `artifacts/specter2_index_v1/manifest.json`: model and index details
- `experiments/baseline_v1/results.json`: metrics with 95% CIs and complementarity
- `experiments/baseline_v1/latency_*.json`: p50 / p95 latency
- `experiments/baseline_v1/sample_queries.json`: side-by-side comparison and mock data
- `experiments/content_v1/results.json`: the post-feedback benchmark (long-tail NDCG, head share, paired CIs)

## Mock mode

`npm run dev:mock` replaces the API with `src/api/mock.ts`. It returns contract-shaped responses
built from the real papers in `sample_queries.json`, ranked by simple word overlap (not SPECTER2).
Citation counts in the details sheet are placeholders in mock mode. A banner marks the mode.

## Layout

```
src/
  api/          types.ts (contract types), client.ts (fetch + errors), mock.ts
  components/   Layout, SearchBox, PaperCard, PaperSheet, PaperDetail, DownloadButton, Charts, Toast, Reveal, Icons
  pages/        Home, Search, Paper (/paper/:id), About, Evaluation, NotFound
  data/         project.ts: imports the repo's committed JSON
  lib/          format helpers, useHealth
  styles/       global.css: design tokens, light and dark
tests/          vitest unit tests (npm test)
Dockerfile      node build -> nginx; build context is the repo root (see ../../.dockerignore)
nginx.conf      single-page-app fallback to index.html
```
