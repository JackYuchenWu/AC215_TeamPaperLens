# api-service

FastAPI backend that runs the online flow and holds no model weights (API v0.3.0; the full
specification with every JSON format is [API.md](../../API.md)):

```
preprocess -> gate (scorer) -> read menus (reader, parallel) -> merge -> decide (scorer) -> explain (reader, optional)
```

| Module | Role |
|---|---|
| `api/main.py` | app factory, routes, request ids, one error shape (`{"error", "detail", "request_id"}`), structured request and match logs |
| `api/pipeline.py` | `orchestrate()`: the flow above, timings, menu cache, partial-failure policy |
| `api/clients/vllm.py` | menu reader + explainer over vLLM's OpenAI-compatible API, JSON-schema constrained |
| `api/clients/scorer.py` | SigLIP scorer client (`POST /v1/score`); its `/health` names the fine-tuned model |
| `api/clients/auth.py` | identity tokens for the private model services on Cloud Run (`MODEL_AUTH=id-token`) |
| `api/config.py` | `Settings` from environment variables; loads calibrated thresholds from a model card if present |
| `api/cache.py` | LRU of parsed menus keyed by image hash + prompt version + model |

The logic that needs no model (schemas, prompts, candidate merge, ranking and abstention rules)
lives in `dishmatch-core` so it is unit-tested without a GPU.

## Endpoints

| Method | Path | Body (multipart form) | Returns |
|---|---|---|---|
| POST | `/api/match` | `dish_image`, `menu_images` (1..5), `top_k` (default 5), `explain` (default false) | `MatchResponse`: `request_id`, `menus`, `ranking`, `decision`, `timings_ms`, `versions`, `warnings` |
| POST | `/api/match/text` | `dish_image`, `dish_names` (comma or newline separated), `top_k` | `MatchResponse` over typed names: scorer only, about 50 ms; a test endpoint, the app does not use it |
| POST | `/api/menu/parse` | `menu_images` | `{"menus": [...]}` |
| GET | `/api/version` | | `api`, model ids (`models.scorer.model_id` is the fine-tuned model actually loaded), prompt version, thresholds, limits, cache stats |
| GET | `/health` | | `status` (`ok` / `starting` / `degraded`), `mode`, `stages`, `models` (per model: `ready`, `state`, `model`); asking also wakes the models on Cloud Run |
| GET | `/docs`, `/openapi.json` | | interactive documentation |

Every response carries `X-Request-Id` (also `request_id` in the body); send one to reuse it.
Errors: `400` bad input, `422` the gate rejected a photo or nothing to match, `503` a model
unavailable, `504` a model timed out, all as `{"error": "...", "detail": {...}, "request_id": "..."}`.

## Example requests

Against the deployed app (`make cloudrun-status` prints the URL) or `http://localhost:8000` with `make up`:

```bash
URL=https://<the dishmatch service URL>
curl -s $URL/health
curl -s -F dish_image=@docs/samples/dish_photo.jpg -F menu_images=@docs/samples/menu_photo.png \
     -F top_k=3 -F explain=true $URL/api/match | python -m json.tool
curl -s -F dish_image=@docs/samples/dish_photo.jpg -F "dish_names=Ginger Chicken and Broccoli, Mapo Tofu" $URL/api/match/text
bash src/deployment/smoke.sh $URL        # end-to-end: health, version, one full match with the sample photos
```

A real `/api/match` response, shortened to one menu item, is in [API.md](../../API.md#post-apimatch).

## Configuration

See `.env.example` at the repo root. The important ones: `VLLM_URL`, `VLLM_MODEL`, `SCORER_URL`,
`MODEL_API_KEY`, `MODEL_AUTH` (`id-token` on Cloud Run), `READ_TIMEOUT_S`, `DECIDE_TIMEOUT_S`,
`TAU_NONE`, `TAU_MATCH`, `GATE_MENU_MIN`, `GATE_FOOD_MIN`, `MAX_MENU_IMAGES`, `TOP_K`,
`LOG_FORMAT=json` (one JSON object per log line, for Cloud Logging). `GATE_ENABLED=false` skips
stage 0 (useful while calibrating). The deployed values are set by `src/deployment/cloudrun/deploy_app.sh`.

## Tests

```bash
cd src/api-service && uv sync && uv run python -m pytest -q ../dishmatch-core/tests tests
```

or `make test-backend` to run them inside the image. All tests use fake clients (`tests/fakes.py`):
no network, no weights. They are split by layer, and `-m unit|integration|system` picks one:

| Directory | Layer | What it covers |
|---|---|---|
| `tests/unit/` | unit | model clients against `httpx.MockTransport`, auth, settings, cache, errors |
| `tests/integration/` | integration | the app through `TestClient`: the flow, the partial-failure policy, request ids, the error body, per-model health |
| `tests/system/` | system | user flows over real HTTP against uvicorn, using the photos in `docs/samples/` |

`src/deployment/smoke.sh <url>` checks a live deployment. Coverage, CI and the full strategy are in
[TESTING.md](../../TESTING.md).
