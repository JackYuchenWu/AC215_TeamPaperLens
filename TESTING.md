# Testing

## Strategy

The app's two models need GPUs, and CI has none. So the backend tests swap the model clients for
fakes (`src/api-service/tests/fakes.py`) that return fixed answers. Everything else runs for real:
the routes, image checks, pipeline, cache and error handling. The real model clients are tested
separately, against hand-written HTTP responses served by `httpx.MockTransport`.

| Layer | Location | What it tests |
|---|---|---|
| Unit (56) | `src/api-service/tests/unit/`, `src/dishmatch-core/tests/` | Model clients, auth, config, cache, errors; menu parsing, merging, decision rules |
| Integration (20) | `src/api-service/tests/integration/` | The FastAPI app end to end in-process: every endpoint, the photo check, ranking, abstaining, cache, error responses |
| System (7) | `src/api-service/tests/system/` | Full user flows over real HTTP against a running server, with the sample photos in `docs/samples/` |
| Frontend (52) | `src/frontend-app/src/__tests__/` | Components, the API client, and a full user journey in the UI |

## Tools

- **Backend:** pytest, pytest-asyncio, pytest-cov, httpx, uvicorn, flake8
- **Frontend:** Vitest, Testing Library, `@vitest/coverage-v8`, ESLint, Prettier, TypeScript

## Coverage

| Area | Coverage | Minimum enforced in CI |
|---|---|---|
| Backend (`api` + `dishmatch_core`) | 80% | 50% |
| Frontend | 96% of lines | 70% |

## Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and pull request:

- **Lint:** flake8, ESLint, Prettier and the TypeScript type check.
- **Backend tests:** the unit, integration and system layers, then the coverage check.
- **Frontend tests:** Vitest with coverage.
- **Build:** builds both Docker images, starts them, and checks that `/health` answers.

Each run's summary page shows the test counts and coverage. The reports can be downloaded from the
run's **Artifacts**.

## Running the tests manually

With Docker and make:

```bash
make lint          # all linters
make test          # all backend and frontend tests
make test-unit     # one layer: test-unit, test-integration or test-system
make coverage      # coverage reports, with the 50% check
```

Without make. Backend (needs [uv](https://docs.astral.sh/uv/)):

```bash
cd src/api-service
uv sync
uv run pytest ../dishmatch-core/tests tests              # all layers
uv run pytest ../dishmatch-core/tests tests -m system    # one layer: unit, integration or system
uv run pytest ../dishmatch-core/tests tests --cov --cov-report=html   # report in htmlcov/
```

Frontend:

```bash
cd src/frontend-app
npm ci
npm run lint && npm run typecheck
npm run test:coverage                                    # report in coverage/
```
