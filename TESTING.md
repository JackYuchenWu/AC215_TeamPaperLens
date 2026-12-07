# Testing

This document explains how we test Dish Match, which tools we use, and how you can run the tests
yourself.

## Strategy

The models need GPUs and the CI machines have none, so every test runs on a CPU without model weights.

- **API tests.** The backend tests replace the two model clients with fakes that return fixed answers.
  Everything else runs for real: the endpoints, the photo checks, the steps of a match, the cache and
  the error handling. The real model clients have their own tests, which answer them with prepared HTTP
  responses.
- **Model server tests.** These tests load tiny fake models in place of the real weights. They check
  the HTTP layer and the scoring maths, for example that the softmax over menu items sums to 1.
- **Training and data tests.** These run each step end to end on a few generated images. The
  fine-tuning tests train a tiny random SigLIP for a few steps.
- **ML workflow tests.** These compile the Vertex AI pipeline and check its structure. They also run the
  selection, promotion-gate and trigger logic against fake Cloud Storage.

Each Python container has its own tests and its own coverage gate.

| Layer | Tests | Location | What it covers |
|---|---|---|---|
| Unit | 84 | `src/api-service/tests/unit`, `src/dishmatch-core/tests` | Single functions and classes: model clients, settings, cache, menu merging, decision rules, OCR and CLIP wrappers, versioning |
| Integration | 20 | `src/api-service/tests/integration` | The whole API inside the test process: every endpoint, the ranking, the cache, the error responses |
| System | 7 | `src/api-service/tests/system` | Complete user flows over real HTTP against a running server, with the sample photos |
| Exposed API | 11 | `src/api-service/tests/http` | Black-box HTTP tests against a deployment, given only its URL. CI runs them against the running containers, and CD runs them against GKE after every deploy (see below). |
| Model servers | 53 | `src/model-server/*/tests` | Scorer and d1 servers with fake weights: auth, input errors, model loading, scoring maths |
| Data pipeline | 29 | `src/data-collector/tests`, `src/data-processor/tests`, `src/model-training/tests` | Ingestion, preprocessing, synthetic menus with fake OCR, the CLIP experiment grid, the decision-model comparison |
| Fine-tuning | 39 | `src/finetune-data/tests`, `src/model-finetune/tests` | Dataset build, shards, cloud staging, the LoRA training loop on a tiny model, the export and promotion gate |
| ML workflow | 22 | `src/ml-workflow/tests` | The compiled pipeline (steps, order, GPU settings, defaults), select-best, the thresholds passed to the pipeline, the retraining and promotion triggers |
| Frontend | 53 | `src/frontend-app/src/__tests__` | Components, the API client and one user journey, in a simulated browser |
| Browser | 4 | `src/frontend-app/e2e` | A real browser drives the frontend and API containers, with fake models behind the API |

## Tools

| Area | Tools |
|---|---|
| Python tests | pytest, `pytest-asyncio`, `pytest-cov`, httpx, Uvicorn, FastAPI `TestClient`, KFP compiler |
| Python lint | flake8 (`.flake8`, line length 130) |
| Frontend tests | Vitest, Testing Library, the V8 coverage provider for Vitest |
| Browser tests | Playwright |
| Frontend lint | ESLint, Prettier, the TypeScript compiler |
| Kubernetes | kustomize render and a kubeconform schema check of every manifest |

## Coverage

These are line coverage figures, measured on 6 December 2026. CI fails any container below 70 percent.

| Container | Lines | Coverage |
|---|---|---|
| api-service + dishmatch-core | 1542 | 96% |
| model-server/scorer | 131 | 100% |
| model-server/d1-server | 95 | 100% |
| data-collector | 88 | 99% |
| data-processor | 125 | 99% |
| model-training | 342 | 99% |
| finetune-data | 495 | 95% |
| model-finetune | 847 | 96% |
| ml-workflow | 208 | 99% |
| **All Python (backend + ML)** | **3873** | **96.5%** |
| Frontend (lines) | | 96% (gate 70%) |

The `coverage` job of each CI run prints this table from that run's reports.

### What is not tested, and why

| Code | Why it has no test |
|---|---|
| `if __name__ == "__main__":` lines in every script | They only call `main()`, which the tests call directly |
| `model-finetune/finetune/model.py` `load_base` | It downloads the real SigLIP 2 weights from Hugging Face. The tests build a tiny random model instead. |
| `model-finetune/finetune/train.py`: CUDA-only branches, the fallback when wandb is missing, the online W&B warning | No GPU in CI. W&B is always offline in tests. |
| `model-finetune/finetune/export.py` line 211 ("model still contains LoRA parameters") | A defensive check. A correct `merge_and_unload` leaves no LoRA weights, so a test would need a deliberately broken merge. |
| `finetune-data/finetune_data/prepare.py` and `sources.py` edge branches | Progress logging every 5000 images, and rare parsing cases of the original datasets |
| `dishmatch-core`: parts of `decision.py`, `metrics.py`, `preprocess.py`, `synth_menu.py`, `logging_utils.py` | Defensive branches such as empty inputs, odd image modes and JSON log formatting. Their main paths are covered. |
| `api/main.py` startup failure paths | Loading the real remote models at startup. The tests inject fake components instead. |
| Notebooks and the Cloud Run, GKE and Vertex shell scripts | Shell scripts that call `gcloud` and `kubectl` are checked by `bash -n`, the `kustomize` render and the deploy runs themselves, not by pytest |

## Continuous integration and deployment

GitHub Actions runs three workflows.

**[CI](.github/workflows/ci.yml)** runs on every push to `main` and on every pull request.

1. **Lint** runs flake8, ESLint, Prettier and the TypeScript type check. It also renders the
   Kubernetes manifests with kustomize and checks them with kubeconform.
2. **Backend tests** runs the unit, integration and system layers. The coverage gate is 70%.
3. **Tests + coverage** is a matrix with one job per Python container. Each job uses that container's
   own environment, with CPU builds of torch, and each has a 70% gate.
4. **Coverage table** combines the coverage of every container into one table.
5. **Frontend tests** runs Vitest with coverage.
6. **Build** builds both Docker images, starts them and checks that the app answers.
7. **Integration tests against the exposed API** starts both containers, with the API on fake models,
   and runs `tests/http` over HTTP: once through nginx on port 3000 and once against the API port 8000.
8. **End to end tests** runs the browser tests against the same containers.

**[CD](.github/workflows/cd.yml)** runs after CI passes on `main`. It builds and pushes both images
tagged with the commit, rolls them out to the GKE cluster and waits for the rollout. Then it runs the
read-only `tests/http` checks against the public URL
([src/deployment/k8s/README.md](src/deployment/k8s/README.md)).

**[ML pipeline](.github/workflows/ml-pipeline.yml)** validates and compiles the Vertex pipeline on
every change to the training code. It retrains when the code changes or a new data version appears,
and redeploys the scorer when a model passes the promotion gate
([src/ml-workflow/README.md](src/ml-workflow/README.md#automation-and-the-promotion-gate)).

The summary page of each run shows the test counts and coverage tables. The Artifacts section has the
full reports.

## Run the tests yourself

The simplest way needs Docker, Node.js, make and [uv](https://docs.astral.sh/uv/).

| Command | What it runs |
|---|---|
| `make lint` | Every linter |
| `make test` | Every API test and every frontend test |
| `make test-unit` | One API layer. The others are `make test-integration` and `make test-system`. |
| `make test-services` | The tests of every other Python container, each with its own 70% gate |
| `make test-http` | The exposed-API tests against the running containers, with the API on fake models |
| `make test-e2e` | The browser tests: starts both containers, runs the tests, stops the containers |
| `make coverage` | API and frontend tests with coverage reports and the 70% gate |

The browser tests download a test browser the first time. Set `PW_CHANNEL=chrome` to use your
installed Chrome instead.

You can also run one container directly.

```bash
cd src/api-service && uv sync && uv run pytest ../dishmatch-core/tests tests --cov
cd src/ml-workflow && uv sync && uv run pytest --cov
# the GPU containers pin torch to a CUDA index: point it at the CPU wheels first
export UV_INDEX="pytorch-cu128=https://download.pytorch.org/whl/cpu"
cd src/model-server/scorer && uv sync && uv run pytest --cov
```

Add `-m unit`, `-m integration` or `-m system` to the api-service command to run one layer.

The frontend needs Node.js.

```bash
cd src/frontend-app
npm ci
npm run lint
npm run typecheck
npm run test:coverage
```

## Check a running app

Run the exposed-API tests against any deployment. Without `API_FAKE_MODELS=1` they only run the
read-only checks, which never wake a GPU model.

```bash
cd src/api-service
API_BASE_URL=http://<public ip> uv run pytest tests/http -m http
```

A smoke test script runs one full match with the sample photos. It needs both models, so it is not
part of CI.

```bash
bash src/deployment/smoke.sh http://localhost:8000
```
