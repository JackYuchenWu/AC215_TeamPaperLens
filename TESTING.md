# Testing

This document explains how we test Dish Match, which tools we use, and how you can run the tests
yourself.

## Strategy

The two models need GPUs, and the CI machines have none. The backend tests therefore replace the
two model clients with fakes that return fixed answers. Everything else runs for real. This
includes the endpoints, the photo checks, the steps of a match, the cache and the error handling.
The real model clients have their own tests, which answer them with prepared HTTP responses.

The tests are split into five layers.

| Layer | Tests | Location | What it covers |
|---|---|---|---|
| Unit | 56 | `src/api-service/tests/unit` and `src/dishmatch-core/tests` | Single functions and classes. Examples are the model clients, the settings, the cache, the menu merging and the decision rules. |
| Integration | 20 | `src/api-service/tests/integration` | The whole API running inside the test process. The tests call every endpoint and check the ranking, the cache and the error responses. |
| System | 7 | `src/api-service/tests/system` | Complete user flows over real HTTP against a running server, using the sample photos. |
| Frontend | 53 | `src/frontend-app/src/__tests__` | The interface components, the API client and one complete user journey through the page. These tests run in a simulated browser. |
| Browser | 4 | `src/frontend-app/e2e` | A real browser drives the running frontend and API containers, with the fake models behind the API. The tests cover the opening screen, a full match, an error with recovery, and clearing the result. |

## Tools

| Area | Tools |
|---|---|
| Backend tests | pytest, `pytest-asyncio`, `pytest-cov`, httpx, Uvicorn |
| Backend lint | flake8 |
| Frontend tests | Vitest, Testing Library, the V8 coverage provider for Vitest |
| Browser tests | Playwright |
| Frontend lint | ESLint, Prettier, the TypeScript compiler |

## Coverage

| Area | Coverage today | Minimum that CI enforces |
|---|---|---|
| Backend | 80 percent | 50 percent |
| Frontend | 96 percent of lines | 70 percent |

The backend number covers the API code and the shared core package.

## Continuous integration

GitHub Actions runs the [CI workflow](.github/workflows/ci.yml) on every push and every pull
request. The workflow has five jobs.

1. **Lint** runs flake8, ESLint, Prettier and the TypeScript type check.
2. **Backend tests** runs the unit, integration and system layers. It fails when coverage is
   below the minimum.
3. **Frontend tests** runs Vitest with coverage.
4. **Build** builds both Docker images, starts them, and checks that the app answers.
5. **End to end tests** starts both containers with the fake models and runs the browser tests.

The summary page of each run shows the test counts for each layer and the coverage tables. You can
download the full reports from the Artifacts section of the run.

## Run the tests yourself

The simplest way needs Docker, Node.js and make.

| Command | What it runs |
|---|---|
| `make lint` | Every linter |
| `make test` | Every backend test and every frontend test |
| `make test-unit` | One backend layer. The other two commands are `make test-integration` and `make test-system`. |
| `make test-e2e` | The browser tests. The command starts both containers, runs the tests and stops the containers. |
| `make coverage` | The tests with coverage reports and the 50 percent check |

The browser tests download a test browser the first time. Set `PW_CHANNEL=chrome` before the
command to use your installed Chrome instead.

You can also run the tools directly. The backend needs [uv](https://docs.astral.sh/uv/).

```bash
cd src/api-service
uv sync
uv run pytest ../dishmatch-core/tests tests
```

Add `-m unit`, `-m integration` or `-m system` to the last command to run one layer. Add
`--cov --cov-report=html` to write a coverage report into the folder `htmlcov`.

The frontend needs Node.js.

```bash
cd src/frontend-app
npm ci
npm run lint
npm run typecheck
npm run test:coverage
```

The last command writes its report into the folder `coverage`.

## Check a running app

A smoke test script checks a running app from the outside. It calls the health endpoint and the
version endpoint, then sends the sample photos for one full match. It needs both models, so it is
not part of CI. The script needs curl and Python.

```bash
bash src/deployment/smoke.sh http://localhost:8000
```
