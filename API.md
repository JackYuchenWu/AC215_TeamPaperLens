# Dish-to-Menu Matcher API, v0.3.0 (spec)

The app's backend: send a photo of a dish and photos of a menu, get back which menu item the dish is.
This is the target design for the Cloud Run deployment. The **Status** column says what already
exists in v0.2.0 (the version on the VM) and what is new. Nothing that exists changes shape.

| Setting | Value |
|---|---|
| Base URL (today) | `http://136.118.16.123` (the VM); Cloud Run gives an `https://…run.app` URL |
| Interactive docs | `/docs` (Swagger UI), `/openapi.json` |
| Request body | `multipart/form-data` for photo endpoints |
| Response body | JSON, or `text/event-stream` for the streaming endpoint |
| Request limit | 32 MB in total per request (Cloud Run's limit), at most 5 menu photos |

**Implemented in v0.3.0** (`src/api-service`): `request_id` and `X-Request-Id`, one error shape
including validation errors, `versions.scorer_model`, `/health` with `starting` and `models`,
`/api/version` with `models`, `/docs` public through the web container. **Still planned:**
`/api/match/stream`, the `top_k` cap and the 413 check.

## Goals of v0.3.0

1. **Real progress.** The app shows what the server is doing, from events the server sends.
2. **Cold starts handled.** On Cloud Run the models scale to zero; a user who arrives while they are asleep sees "waking up", not a timeout.
3. **Traceable.** Every response names the fine-tuned model that produced it.
4. **One error shape and a request ID** on every response, so a response can be tied to its log lines.
5. **Additive.** Every v0.2.0 endpoint keeps its input and output. `smoke.sh` and the tests keep passing.

## Endpoints

| Method | Path | Status | Purpose |
|---|---|---|---|
| POST | `/api/match/stream` | **new** | Same input as `/api/match`; the answer arrives as a stream of events. The app uses this. |
| POST | `/api/match` | unchanged | Full match, one JSON response. For curl, scripts and tests. |
| POST | `/api/match/text` | unchanged | Scorer-only match against typed dish names. A test endpoint; the app does not use it. |
| POST | `/api/menu/parse` | unchanged | Menu reading only. |
| GET | `/health` | extended | Readiness per model; calling it wakes the models. |
| GET | `/api/version` | extended | Deployed models, prompt version, thresholds, limits. |
| GET | `/docs`, `/openapi.json` | made public | Today nginx only forwards `/api/*` and `/health`. |

## What a match does

| Stage | Model | What it does | Typical time |
|---|---|---|---|
| `warmup` | – | Only on Cloud Run when a model is still loading | 0 s to a few minutes |
| `gate` | SigLIP scorer | Checks the dish photo shows food and the menu photos show menus | 0.1–1.5 s |
| `read` | Qwen3.5-9B (vLLM) | Reads each menu photo into structured items; parallel per menu; cached per image | about 16 s per new menu, 0 s if cached |
| `decide` | SigLIP scorer + LoRA | Scores the dish photo against every menu item | under 0.1 s |
| `explain` | Qwen3.5-9B | One sentence on why the winner beat the runner-up; only with `explain=true` | about 1.7 s |

---

## POST `/api/match`

Unchanged from v0.2.0 except for the two added response fields marked below.

**Form fields**

| Field | Type | Required | Meaning |
|---|---|---|---|
| `dish_image` | file | yes | Photo of the dish |
| `menu_images` | file, repeated | yes, 1–5 | Photos of the menu |
| `top_k` | int | no, default 5, max 10 | How many ranked items to return |
| `explain` | bool | no, default false | Add the one-sentence explanation |

```bash
curl -s -F dish_image=@docs/samples/dish_photo.jpg -F menu_images=@docs/samples/menu_photo.png \
     -F top_k=2 -F explain=true http://136.118.16.123/api/match
```

**Response** `200`, `MatchResponse`. A real response from November 10, shortened to one menu item:

```json
{
  "request_id": "r_8f3a2c",
  "mode": "remote",
  "menus": [
    {
      "menu_index": 0,
      "menu_language": "en",
      "currency": "USD",
      "cuisine_hint": "Chinese",
      "items": [
        {
          "id": "m0-01",
          "section": "From the Kitchen",
          "name_original": "Makeahead Pork Dumplings",
          "name_english": "Makeahead Pork Dumplings",
          "description_visual": "Round dumplings topped with aged parmesan",
          "price": 23.0,
          "currency": "USD",
          "is_food": true
        }
      ]
    }
  ],
  "ranking": [
    {
      "id": "m0-02",
      "menu_index": 0,
      "name_original": "Ginger Chicken and Broccoli",
      "name_english": "Ginger Chicken and Broccoli",
      "description_visual": "Chicken and broccoli in ginger sauce",
      "section": "From the Kitchen",
      "price": 9.0,
      "currency": "USD",
      "p_match": 0.9957108497619629,
      "p_choice": 0.9999518394470215,
      "rank": 1
    }
  ],
  "decision": {
    "winner_id": "m0-02",
    "confidence": 0.9999518394470215,
    "abstained": false,
    "p_none": 0.004289150238037109,
    "reason": "The photo matches Ginger Chicken and Broccoli better because it shows chicken pieces in a light sauce with broccoli.",
    "perplexity": 1.0005290241254963,
    "confidence_score": 0.9994712555930513,
    "confidence_level": "high",
    "n_candidates": 10
  },
  "timings_ms": {"preprocess": 38, "gate": 102, "read": 0, "decide": 38, "explain": 1707, "total": 1887},
  "versions": {
    "mode": "remote",
    "vlm_model": "qwen3.5-9b",
    "decision_model": "google/siglip2-so400m-patch16-384 (name+desc)",
    "scorer_model": "all-vertex-v3-lora",
    "prompt_version": "2.1",
    "data_version": "v2",
    "model_version": "v2"
  },
  "warnings": ["menu_images[0] served from cache"]
}
```

| Field | Status | Meaning |
|---|---|---|
| `request_id` | **new** | Same value as the `X-Request-Id` response header and in every log line for this request |
| `menus[].items[]` | unchanged | What the reader found. `id` is `m<menu_index>-<item number>` |
| `ranking[]` | unchanged | Top `top_k` items. `p_match`: how likely the photo shows this item on its own. `p_choice`: its share among all items |
| `decision.winner_id` | unchanged | `id` of the winner, or `null` when abstained |
| `decision.abstained` | unchanged | `true` when the API refuses to pick. Off until the thresholds are calibrated (`tau_none` 1.0, `tau_match` 0.0) |
| `decision.p_none` | unchanged | Probability that the dish is not on the menu |
| `decision.confidence_level` | unchanged | `low`, `medium` or `high`; cutoffs `conf_medium` 0.4 and `conf_high` 0.75 |
| `decision.reason` | unchanged | The explanation, or `null` when `explain` is false |
| `timings_ms` | unchanged | Milliseconds per stage |
| `versions.scorer_model` | **new** | The fine-tuned model that scored this request, read from the scorer's own `/health` (its `adapter.run`), so it is always the model actually loaded |
| `warnings` | unchanged | Non-fatal notes, e.g. a menu served from cache |

---

## POST `/api/match/stream` (new)

Same form fields as `/api/match`. The response is `text/event-stream`; each event is a name and one JSON line.
The app reads it with `fetch` and a `ReadableStream` (`EventSource` cannot send multipart).

```
event: accepted
data: {"request_id": "r_8f3a2c", "menus": 2, "models_ready": false}

event: stage
data: {"stage": "warmup", "status": "running", "message": "Loading the menu reader"}

event: stage
data: {"stage": "warmup", "status": "done", "elapsed_ms": 94000}

event: stage
data: {"stage": "gate", "status": "done", "elapsed_ms": 1542}

event: stage
data: {"stage": "read", "status": "running", "done": 0, "total": 2}

event: menu
data: {"menu_index": 0, "items": 10, "menu_language": "en", "cached": false}

event: menu
data: {"menu_index": 1, "items": 7, "menu_language": "zh", "cached": true}

event: stage
data: {"stage": "read", "status": "done", "done": 2, "total": 2, "elapsed_ms": 16061}

event: stage
data: {"stage": "decide", "status": "done", "elapsed_ms": 38}

event: stage
data: {"stage": "explain", "status": "skipped"}

event: result
data: {"request_id": "r_8f3a2c", "mode": "remote", "menus": ["..."], "ranking": ["..."], "decision": {"...": "..."}, "timings_ms": {"...": 0}, "versions": {"...": "..."}, "warnings": []}
```

**Events**

| Event | Sent | Data |
|---|---|---|
| `accepted` | once, first | `request_id`, `menus` (count received), `models_ready` (false when a `warmup` stage will follow) |
| `stage` | on every stage change | `stage`: `warmup`, `gate`, `read`, `decide`, `explain`. `status`: `running`, `done`, `skipped`, `failed`. `elapsed_ms` on `done`. `read` adds `done`/`total` menus. `warmup` adds `message` |
| `menu` | as each menu finishes reading | `menu_index`, `items`, `menu_language`, `cached` |
| `result` | once, last on success | The full `MatchResponse`, identical to `/api/match` |
| `error` | once, last on failure | The error body below, plus `status` (the HTTP code `/api/match` would have returned) |

Rules:

- The HTTP status of the stream is always `200`; failures arrive as an `error` event, then the stream closes.
- Menus are read in parallel, so `menu` events come in completion order, not index order.
- A `warmup` stage is sent only when `/health` reports a model not ready at the start of the request.
- The `result` event carries exactly the `MatchResponse` schema, so the app has one result type for both endpoints.

**Why a stream and not a job to poll:** the stream is stateless, so it works on Cloud Run with any number of API
instances and needs no database. A job API would need shared state (Firestore) as soon as the API runs more than one
instance. The trade-off is that a dropped connection loses the result; the app then resubmits, which is fast because the
menus are cached. Job polling stays as the upgrade path if that ever matters.

**Deployment notes:** Cloud Run supports streamed responses. Any nginx in front of this path needs `proxy_buffering off`,
or it holds the events back until the end.

---

## POST `/api/match/text`

Unchanged. Scores the dish photo against typed names with the scorer only: no gate, no reading, no explanation,
about 50 ms. A test endpoint for the fine-tuned scorer; the app does not call it.

| Field | Type | Required | Meaning |
|---|---|---|---|
| `dish_image` | file | yes | Photo of the dish |
| `dish_names` | string | yes | Dish names separated by commas or newlines |
| `top_k` | int | no, default 5 | How many ranked items to return |

Returns a `MatchResponse`. `menus` holds a synthetic menu built from the names; `price`, `section` and `currency` are
`null`; `decision.reason` is `null`; `timings_ms` has `decide` and `total` only.

```bash
curl -s -F dish_image=@docs/samples/dish_photo.jpg \
     -F "dish_names=Ginger Chicken and Broccoli, Mapo Tofu, Beef Noodle Soup" -F top_k=3 http://136.118.16.123/api/match/text
```

## POST `/api/menu/parse`

Unchanged. `menu_images` (1–5 files) in, `{"menus": [MenuDoc, ...]}` out, with the same `MenuDoc` shape as in `MatchResponse.menus`.

---

## GET `/health`

Extended with `status: "starting"` and a `models` block. Because the API asks each model service whether it is ready,
calling `/health` also wakes a scaled-to-zero model on Cloud Run. The app polls it on page load, so the models start
loading the moment someone opens the page.

```json
{
  "status": "starting",
  "mode": "remote",
  "stages": {"gate": true, "read": false, "decide": true, "explain": false},
  "models": {
    "reader": {"ready": false, "state": "starting", "model": "qwen3.5-9b"},
    "scorer": {"ready": true, "state": "ready", "model": "all-vertex-v3-lora"}
  }
}
```

| Field | Status | Meaning |
|---|---|---|
| `status` | extended | `ok` (everything ready), `starting` (a model is loading), `degraded` (a model is down and not loading) |
| `mode` | unchanged | `remote` (models on their own services) or `lite` |
| `stages` | unchanged | Reachability per stage, cached for 10 s |
| `models.<name>.ready` | **new** | Whether that service answers its own health check |
| `models.<name>.state` | **new** | `ready`, `starting` or `down` |
| `models.<name>.model` | **new** | The model it reports: the reader's served name, the scorer's fine-tuned model id |

## GET `/api/version`

Extended with a `models` block that names the deployed models precisely. Existing keys stay.

```json
{
  "api": "0.3.0",
  "mode": "remote",
  "vlm_model": "qwen3.5-9b",
  "decision_model": "google/siglip2-so400m-patch16-384 (name+desc)",
  "prompt_version": "2.1",
  "data_version": "v2",
  "model_version": "v2",
  "models": {
    "reader": {"model": "Qwen/Qwen3.5-9B", "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "served_as": "qwen3.5-9b"},
    "scorer": {
      "model_id": "all-vertex-v3-lora",
      "uri": "gs://ac215-513523-dishmatch/models/scorer/all-vertex-v3-lora",
      "base_model": "google/siglip2-so400m-patch16-384",
      "base_revision": "dd658faac399427308559e2c3ac1e99cbe43845d"
    }
  },
  "thresholds": {"tau_none": 1.0, "tau_match": 0.0, "conf_high": 0.75, "conf_medium": 0.4, "gate_menu_min": 0.5, "gate_food_min": 0.5},
  "limits": {"top_k": 5, "top_k_max": 10, "max_menu_images": 5, "max_request_bytes": 33554432},
  "cache": {"menus": 2, "hits": 2, "misses": 3}
}
```

---

## Errors

One shape for every error, including request validation (which FastAPI formats differently in v0.2.0):

```json
{"error": "at least one menu image is required", "detail": {"field": "menu_images"}, "request_id": "r_8f3a2c"}
```

| HTTP | When | Typical `error` |
|---|---|---|
| 400 | Bad input: missing field, unreadable image, no names | `"at least one menu image is required"` |
| 413 | Request over 32 MB | `"the photos are too large (limit 32 MB in total)"` |
| 422 | The gate rejected a photo, or the menus had no food items | `"dish_image does not look like food"` |
| 503 | A model service is unavailable | `"menu reader unavailable"` |
| 504 | A model service timed out (reader 120 s, scorer 30 s) | `"menu reader timed out"` |

On `/api/match/stream`, the same body arrives as an `error` event with an added `status` field.

## Headers

| Header | Direction | Meaning |
|---|---|---|
| `X-Request-Id` | response | Same as `request_id` in the body. Send one in the request to reuse it (for tracing from the app) |
| `Content-Type: text/event-stream` | response | Only on `/api/match/stream` |

## Limits

| Limit | Value | Why |
|---|---|---|
| Request size | 32 MB in total | Cloud Run's request limit. The app resizes photos to 2048 px before upload, which is the size the reader uses anyway |
| Menu photos | 1–5 | `MAX_MENU_IMAGES` |
| `top_k` | 1–10 | More than 10 rows is not useful in the app |
| Reader timeout | 120 s | Per request to vLLM; the stream's `warmup` stage is not counted |
| Scorer timeout | 30 s | Per request to the scorer |

---

## What the app does with this

- **On load:** polls `/health` (every 5 s while not `ok`, every 30 s after). While `starting`, the header shows "Waking up the models, about 2 minutes" instead of "lite".
- **During a match:** the button label follows `stage` events: "Checking photos…", "Reading menu 1 of 2…", "Matching…". The current timer-based guess is removed.
- **On a cold start:** the `warmup` stage shows "Loading the menu reader…" for as long as it really takes.
- **On a `menu` event:** the menu sheet can render before the decision arrives.

## Implementation checklist

| Piece | Where |
|---|---|
| `request_id` generated per request, echoed in body, header and log lines | `api/main.py` middleware, `api/pipeline.py` |
| `/api/match/stream`: `orchestrate()` reports stage changes through a callback; the route turns them into events | `api/pipeline.py`, `api/main.py` |
| `warmup` stage when `/health` reports a model not ready | `api/pipeline.py` |
| `scorer_model` in `versions`, from the scorer's `/health` `adapter.run` | `api/clients/scorer.py`, `Components.versions()` |
| `models` block in `/health` and `/api/version` | `api/main.py` |
| One error shape for validation errors (`RequestValidationError` handler) and 413 | `api/main.py`, `api/errors.py` |
| `top_k` capped at 10 | `api/pipeline.py` |
| `/docs` and `/openapi.json` forwarded; `proxy_buffering off` on the stream path; 32 MB body limit | `src/frontend-app/nginx.conf` |
| Stream reader, stage-driven button, "waking up" state, photo resize before upload | `src/frontend-app/src/api.ts`, `App.tsx`, `PrimaryButton.tsx` |
| Tests: stream event order with fake clients, error shape, `scorer_model` present | `src/api-service/tests/integration/test_api.py`, frontend tests (see TESTING.md) |
| `src/api-service/README.md` updated: SigLIP scorer instead of d1-server, this file linked | docs |

Version string in `create_app()` becomes `0.3.0`.
