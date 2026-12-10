# Testing

Every test runs on CPU. The GPU models are replaced by fakes or tiny random models.

## Tests

| Layer | Location |
|---|---|
| Unit | `src/api-service/tests/unit`, `src/dishmatch-core/tests`, and `tests/` in every other container |
| Integration | `src/api-service/tests/integration` |
| System | `src/api-service/tests/system` |
| Exposed API (HTTP) | `src/api-service/tests/http` |
| Frontend | `src/frontend-app/src/__tests__`, `src/frontend-app/e2e` |

## CI

[`ci.yml`](.github/workflows/ci.yml) runs on every push to `main` and every pull request:

- lint (flake8, ESLint, Prettier, TypeScript, Kubernetes manifests)
- unit tests in every container, each with a 70% line coverage gate
- integration tests against the exposed API: the containers are started and `tests/http` calls them
  over HTTP
- Docker builds and browser end-to-end tests

[`cd.yml`](.github/workflows/cd.yml) deploys to GKE after CI passes on `main`, then runs the read-only
`tests/http` checks against the public URL.

## Coverage

| Container | Line coverage |
|---|---|
| api-service + dishmatch-core | 96% |
| model-server/scorer | 100% |
| model-server/d1-server | 100% |
| data-collector | 99% |
| data-processor | 99% |
| model-training | 99% |
| finetune-data | 95% |
| model-finetune | 96% |
| ml-workflow | 99% |
| **All Python** | **96.5%** |
| frontend | 96% |

## Not tested

| Code | Reason |
|---|---|
| `if __name__ == "__main__":` blocks | They only call `main()`, which is tested |
| `model-finetune/finetune/model.py` `load_base` | Downloads the real SigLIP 2 weights |
| `model-finetune/finetune/train.py` CUDA and W&B online branches | No GPU in CI; W&B is offline in tests |
| `model-finetune/finetune/export.py` leftover-LoRA check | Defensive check that a correct merge never triggers |
| `finetune-data/finetune_data/prepare.py`, `sources.py` edge branches | Progress logging and rare dataset parsing cases |
| `dishmatch-core` defensive branches (`decision.py`, `metrics.py`, `preprocess.py`, `synth_menu.py`, `logging_utils.py`) | Empty inputs and unusual image modes |
| `api-service/api/main.py` startup failure paths | Need the real remote models |
| Shell scripts for Cloud Run, GKE and Vertex | Checked by the deploy runs, not by pytest |

## Run

```bash
make lint
make test            # API and frontend
make test-services   # other Python containers
make test-http       # exposed-API tests against the running containers
make test-e2e
make coverage
```
