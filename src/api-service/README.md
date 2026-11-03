# api-service

FastAPI backend that runs the online flow and holds no model weights:

```
preprocess -> gate (d1-server) -> read menus (vLLM, parallel) -> merge -> decide (d1-server) -> explain (vLLM, optional)
```

| Module | Role |
|---|---|
| `api/main.py` | app factory, routes, error mapping (`{"error", "detail"}` bodies) |
| `api/pipeline.py` | `orchestrate()`: the flow above, timings, cache, partial-failure policy |
| `api/clients/vllm.py` | menu reader + explainer over vLLM's OpenAI-compatible API, JSON-schema constrained |
| `api/clients/d1.py` | decision client over `d1-server` (`POST /v1/ask`) |
| `api/config.py` | `Settings` from environment variables; loads calibrated thresholds from a model card if present |
| `api/cache.py` | LRU of parsed menus keyed by image hash + prompt version + model |

The logic that needs no model (schemas, prompts, candidate merge, ranking and abstention rules)
lives in `dishmatch-core` so it is unit-tested without a GPU.

## Endpoints

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/api/match` | `dish_image`, `menu_images` (1..`MAX_MENU_IMAGES`), `top_k`, `explain` | `MatchResponse`: `menus`, `ranking`, `decision`, `timings_ms`, `versions`, `warnings` |
| POST | `/api/menu/parse` | `menu_images` | `{"menus": [...]}` |
| POST | `/api/match/text` | `dish_image`, `dish_names` | `MatchResponse` over typed names (stage 2 only) |
| GET | `/api/version` | | mode, model ids, prompt version, thresholds, limits, cache stats |
| GET | `/health` | | `status`, `mode`, `stages` (reachability of the model server, cached 10 s) |

Example through the tunnel (`make tunnel` in another terminal):

```bash
curl -s -F dish_image=@reports/ms2/sample/dish_photo.jpg -F menu_images=@reports/ms2/sample/menu_photo.png \
     -F top_k=3 -F explain=true http://localhost:8000/api/match | python -m json.tool
```

## Configuration

See `.env.example`. The important ones: `VLLM_URL`, `VLLM_MODEL`, `D1_URL`, `MODEL_API_KEY`,
`TAU_NONE`, `TAU_MATCH`, `GATE_MENU_MIN`, `GATE_FOOD_MIN`, `MAX_MENU_IMAGES`, `TOP_K`.
`GATE_ENABLED=false` skips stage 0 (useful while calibrating).

## Tests

```bash
cd src/api-service && uv sync && uv run python -m pytest -q ../dishmatch-core/tests tests
```

or `make test-backend` to run them inside the image. All tests use fake clients: no network, no weights.
