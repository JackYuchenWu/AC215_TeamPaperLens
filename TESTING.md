# Testing and continuous integration

This page explains how the Dish-to-Menu Matcher is tested, what each test layer covers, how CI
runs the tests on every push and pull request, and how to run the same checks on your own machine.

## Contents

- [At a glance](#at-a-glance)
- [Strategy](#strategy)
- [Test layers](#test-layers)
- [Continuous integration](#continuous-integration)
- [Running the tests yourself](#running-the-tests-yourself)
- [Coverage](#coverage)
- [Adding a test](#adding-a-test)

## At a glance

| | Backend (`api-service` + `dishmatch-core`) | Frontend (`frontend-app`) |
|---|---|---|
| **Tests** | 56 unit, 20 integration, 7 system (83) | 52 (component, API client, user journey) |
| **Coverage** | 80% overall; the `api` package alone is about 95% | 96% of lines |
| **CI coverage gate** | fails below 50% | fails below 70% lines and statements, 70% functions, 60% branches |
| **Tools** | pytest, pytest-asyncio, pytest-cov, httpx `MockTransport`, uvicorn, flake8 | Vitest, Testing Library, jsdom, `@vitest/coverage-v8`, ESLint, Prettier, tsc |

The fine-tuning containers (`finetune-data`, `model-finetune`) keep their own 19 tests. Run them
with `make finetune-test`. CI doesn't run them, because they need PyTorch.

## Strategy

The app can't use its real models in CI. The menu reader (Qwen3.5 in vLLM) and the matcher (a
fine-tuned SigLIP 2) each need a GPU and several GB of weights, and the CI runners have neither.

The backend was designed for this. `create_app(components)` takes its model clients as arguments,
so tests can pass in fakes (`tests/fakes.py`) that have the same async interface as the real
clients (`read_menu`, `judge`, `score`, `healthy`, and so on) and return fixed, predictable answers.
Everything else runs for real: routing, multipart validation, image preprocessing, the photo check,
menu merging and deduplication, ranking, abstention, the menu cache, error mapping, request IDs and
logging.

The real model clients are then tested on their own, one level down. Each one is pointed at an
`httpx.MockTransport` that returns exactly what vLLM, d1-server or the scorer would return,
including the failures: a 429 or an HTML 500 page while Cloud Run cold-starts a service, a refused
connection, a timeout, or a malformed answer.

Tests are layered like a pyramid. There are many fast unit tests, fewer integration tests, and a
handful of system tests that walk through complete user flows. Each layer has its own directory,
and `tests/conftest.py` tags every test with a pytest marker for its layer, so each layer can be
run on its own.

## Test layers

### Unit tests: `pytest -m unit`
One function or class in isolation, with no app and no server.

| File | What it covers |
|---|---|
| `src/api-service/tests/unit/test_clients.py` | **vLLM menu reader:** the request it sends (image as a data URL, JSON schema), parsing, rejecting an invalid document, 4xx errors becoming 503, timeouts becoming 504, the `explain` fallback sentence, normalising letter log-probabilities in `judge` (and its fallback), the 20-option limit, and `/health` reporting ready, down or starting.<br>**d1 client:** the request body (state, questions, base64 image, set size), auth header, and error mapping.<br>**Scorer client:** retrying through a Cloud Run cold start (429, then an HTML 500, then 200), no retry on the scorer's own JSON 500, and the health states.<br>**Auth:** identity tokens only for `https` services, reading the JWT expiry, caching and refreshing the token, the metadata server, and having no credentials. |
| `src/api-service/tests/unit/test_config_cache_errors.py` | Settings from environment variables, allowed origins, model-card threshold overrides (and a missing or broken card), LRU hits, misses and eviction, the HTTP status each typed error maps to, and startup wiring (`build_components` picks the right clients and auth from settings). |
| `src/dishmatch-core/tests/test_core.py`, `test_v2.py` | Shared logic: the menu parser and price stripping, candidate merging and deduplication, decision rules (ranking, abstention, confidence bands, perplexity), prompts, schemas, synthetic menus, labels, metrics, and versioning hashes. |

### Integration tests: `pytest -m integration`
The FastAPI app with its routes, pipeline, cache and error handling working together. It runs
in-process through `TestClient`, with fake model clients.

`src/api-service/tests/integration/test_api.py` covers:
- **Endpoints:** `/health`, `/api/version`, `/api/match`, `/api/menu/parse`, `/api/match/text` and
  `/openapi.json`.
- **The three decision backends:** `siglip` (the default), `qwen` (judge) and `d1`.
- **Matching:** single-pass and two-pass matching for long menus, drinks excluded from the ranking,
  and abstaining when nothing on the menu is likely.
- **Validation and errors:** the photo check rejecting a photo that isn't a menu (422), a bad image
  or too many menus (400), the reader being down (503), and validation errors using the shared
  error body.
- **Cache and logging:** a second read of the same menu is served from the cache, request IDs, and
  structured JSON logs.

### System tests: `pytest -m system`
Complete user flows over **real HTTP**. Each test starts the app with uvicorn on a free localhost
port and sends multipart requests with httpx, just as the frontend's nginx proxy does. The uploads
are the real sample photos in `docs/samples/`. Only the GPU models are replaced by fakes.

`src/api-service/tests/system/test_user_flows.py` has seven tests (the last one runs for both docs URLs):

| Flow | What the user does | What is checked |
|---|---|---|
| Match a dish | Opens the app (health and version), uploads a dish photo and a menu photo, asks for an explanation | Status `ok`. The winner, confidence level and score, and ranking order. Drinks are never ranked. The menu language and items. Timings, and the request ID in both header and body |
| Parse, then rank by name | Parses the menu, then ranks the dish names they typed | Food items are read; the right name comes first |
| Ask again | Sends the same menu twice | The menu is read once; the second response says it came from the cache |
| Mistakes | Uploads a text file, no menu, too many menus, or a photo that isn't a menu | 400 or 422, each with one readable error line and the right field or image named |
| Outage and recovery | The reader goes down, then comes back | First a 503, then the retry succeeds |
| API docs | Opens `/docs` and `/openapi.json` | Both are served (200) |

### Frontend tests: `npm test`
Vitest with Testing Library in jsdom. `fetch` is stubbed to answer with the same JSON bodies and
status codes the real API returns.

| File | What it covers |
|---|---|
| `UserJourney.test.tsx` | **The whole journey:** the badge reads "live", the user picks photos, the button shows it's busy, the API rejects the menu (422) with one error line, the user swaps the menu photo and retries, the result card appears, and the test checks the second request carried the new photo. Then the user starts over. |
| `App.test.tsx` | Page states (idle, ready, error, result, abstained), the "live" and "lite" badge, the remove buttons, and the error line. |
| `api.test.ts` | The API client: multipart layout (one `dish_image`, repeated `menu_images`), the error body becoming the error line, network failures, and `/health`. |
| `Pickers.test.tsx` | Dish and menu pickers: file input, drag and drop, non-image files ignored, the five-photo cap, and removing a photo. |
| `ResultCard.test.tsx`, `MenuSheet.test.tsx` | The result card, confidence bar and colour, "Also possible" list, abstaining, and the menu sheet. |
| `PrimaryButton.test.tsx`, `SmallParts.test.tsx`, `format.test.ts` | Progress stages, the ranking list, the status line, the object-URL hook, and the formatting helpers. |

### Build and boot smoke test (CI `build` job)
`docker compose build` builds both images. Then `docker compose up` starts the API and frontend
containers, and CI calls `/health` **through the frontend's nginx proxy** on `:3000`, then
`/api/version`, `/openapi.json` and the frontend page. This shows the images build, both
containers start, and the proxy reaches the API. The models aren't running, so `/health` reports
their stages as down, which is expected.

### Not run in CI
- **Real-model accuracy** lives in the training pipeline, not in CI. That's the W&B evaluation, and
  the export step only promotes a model that beats the one already served.
- **The live Cloud Run deployment** is checked by `make cloudrun-smoke` (`src/deployment/smoke.sh`):
  health, version and one full match on the public URL.

## Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push to `main` or `milestone4`,
on every pull request, and on demand (`workflow_dispatch`). A new push cancels the run already in
progress for the same branch. It needs no secrets and no GCP access.

| Job | Steps | Fails when |
|---|---|---|
| `lint` | `flake8 src` (config in [`.flake8`](.flake8)); in `src/frontend-app`: `npm ci`, `npm run lint` (ESLint and Prettier), `npm run typecheck` (tsc) | any lint or type error |
| `test-backend` | `uv sync` (base and dev dependencies only, no torch or OCR); one pytest step each for **unit**, **integration** and **system**, with coverage adding up across them; then the coverage gate | a test fails, or coverage is below 50% |
| `test-frontend` | `npm ci`; `npm run test:coverage` | a test fails, or a coverage threshold is missed |
| `build` (after `lint`) | `docker compose build`, `docker compose up -d`, wait for `/health` through `:3000`, probe the endpoints, print the logs, `docker compose down` | an image doesn't build, or the stack doesn't come up |

**Where to see the results:**
- **Job summary page:** the backend job shows a table of passed, failed and skipped tests per layer,
  plus the coverage table. The frontend job shows its coverage table.
- **Downloadable reports:** `backend-test-reports` holds `coverage.xml`, the HTML coverage report
  and the JUnit XML for each layer. `frontend-coverage` holds the HTML, lcov and JSON reports.
- **README badge:** the CI badge at the top of the README shows the status of `milestone4`.

## Running the tests yourself

**What you need:**
- **Docker:** for the `make` targets, which run the backend tests inside the `api-service` image.
- **Node 22:** for the frontend.

uv is optional; you only need it to run pytest directly.

The same checks as CI:

```bash
make lint              # flake8 (in a python:3.12 container) + ESLint, Prettier and tsc
make test              # all backend tests (in the api image) + frontend tests
make test-unit         # one backend layer: test-unit | test-integration | test-system
make coverage          # backend coverage (fails under 50%) + frontend coverage
make ci-local          # lint + coverage + docker compose build
```

Without make (for example on Windows without make), run the commands directly.

Backend, with uv:
```bash
cd src/api-service
uv sync                                                     # Python 3.12, base + dev dependencies
uv run pytest ../dishmatch-core/tests tests                 # everything
uv run pytest ../dishmatch-core/tests tests -m system -v    # one layer
uv run pytest ../dishmatch-core/tests tests --cov --cov-report=term-missing --cov-report=html
# open htmlcov/index.html for the line-by-line report
```

Frontend:
```bash
cd src/frontend-app
npm ci
npm run lint && npm run typecheck
npm test                    # or: npx vitest  (watch mode)
npm run test:coverage       # open coverage/index.html
```

Python lint:
```bash
pip install flake8 && flake8 src
```

## Coverage

The figures below are from the last full local run. CI recomputes them on every push.

| Area | Coverage | Notes |
|---|---|---|
| `api` (routes, pipeline, clients, config, cache) | about 95% | Lines not covered are mainly the lifespan hook that runs only in a deployed server, and a few rare error branches. |
| `dishmatch_core` | about 66% | Includes `ocr.py`, `clip_matcher.py` and `chroma_utils.py`. These are 0% because they are the MS2 local engines and need PaddleOCR, torch or Chroma, which aren't on the API's request path. They are **counted, not excluded**. |
| **Backend total** | **80%** | CI gate: 50% |
| Frontend | 96% of lines, 86% of branches | `types.ts` (type declarations only) and `main.tsx` (the bootstrap) are excluded. |

## Adding a test

| What you're testing | Where it goes | How |
|---|---|---|
| A pure function, or a client against a fake HTTP answer | `src/api-service/tests/unit/` | Use `httpx.MockTransport` for HTTP. To test a new client, give its constructor a `transport=` parameter, as the existing clients have. |
| An endpoint or pipeline behaviour | `src/api-service/tests/integration/` | Use `make_client(...)` from `tests/fakes.py`. Settings can be overridden as keyword arguments, for example `make_client(DECISION_MODEL="siglip", TAU_NONE="0.5")`. |
| A user flow over HTTP | `src/api-service/tests/system/` | Use `live_server(...)` in `test_user_flows.py`. |
| A frontend component or flow | `src/frontend-app/src/__tests__/*.test.tsx` | Stub `fetch` with the API's real response shapes; `fixtures.ts` has sample responses. |

Markers come from the directory, so a test needs no decorator. `--strict-markers` is on, so a
mistyped `-m` layer name is an error rather than a silent no-op.
