# frontend-app

One-page web app for the Dish-to-Menu Matcher. Vite 6, React 19, TypeScript. No UI framework.

## Develop

```sh
npm install
npm run dev          # http://localhost:5173, /api and /health proxied to http://localhost:8000
```

## Mock mode (no backend)

```sh
VITE_MOCK=1 npm run dev
```

`src/api.ts` then answers `/api/match` with `src/mocks/sample_response.json` after a short
delay and reports mode `lite`. On PowerShell use `$env:VITE_MOCK = "1"; npm run dev`.

## Build and test

```sh
npm run build        # type-check, then bundle into dist/
npm test             # vitest (jsdom)
npm run lint         # eslint + prettier --check
```

## Container

```sh
docker build -t dishmatch-frontend .
docker run --rm -p 3000:80 dishmatch-frontend
```

nginx serves the bundle and proxies `/api/` and `/health` to `api-service:8000`, so the
container expects to run next to the backend on the same Docker network (see the root
`docker-compose.yml`). Build with `--build-arg VITE_MOCK=1` for a backend-free demo image.
