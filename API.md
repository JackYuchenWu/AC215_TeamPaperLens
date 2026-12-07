# Dish Match API

This document describes the API of the Dish Match backend, version 0.3.0. You send a photo of a
dish and photos of a menu. The API answers with the menu item that the dish most likely is.

The API runs at `http://localhost:8000` when you start the app with `make up`. The deployed app
serves the same API at `https://dishmatch-155769169649.us-central1.run.app`.

FastAPI generates an interactive page for trying every endpoint. You can open it at `/docs`. The
OpenAPI description is at `/openapi.json`.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| POST | `/api/match` | Matches a dish photo against one to five menu photos. The app uses this endpoint. |
| POST | `/api/match/text` | Matches a dish photo against dish names that you type. |
| POST | `/api/menu/parse` | Reads menu photos and returns the items found. |
| GET | `/health` | Reports whether each model is ready. |
| GET | `/api/version` | Reports the API version, the models in use and the current settings. |

The three POST endpoints take a multipart form. Every endpoint answers with JSON.

## How a match works

A match runs four steps in order. The response reports the time each step took.

| Step | Name in the response | What happens | Typical time |
|---|---|---|---|
| Check | `gate` | The scorer model checks that the dish photo shows food and that each menu photo shows a menu. | Under 1 second |
| Read | `read` | The reader model turns each menu photo into a list of items. Menus are read at the same time, and a menu that was read before comes from a cache. | About 16 seconds for a new menu |
| Match | `decide` | The scorer model compares the dish photo with every menu item and ranks the items. | Under 1 second |
| Explain | `explain` | The reader model writes one sentence on why the winner was chosen. This step runs only when you ask for it. | About 2 seconds |

The models sleep when nobody uses the app. The first request after a quiet period waits for them
to start, which can take several minutes.

## POST `/api/match`

| Form field | Type | Required | Meaning |
|---|---|---|---|
| `dish_image` | file | yes | The photo of the dish. |
| `menu_images` | file, repeated | yes | One to five photos of the menu. |
| `top_k` | integer | no | How many ranked items to return. The default is 5. |
| `explain` | boolean | no | Set it to true to get the one sentence explanation. The default is false. |

```bash
curl -s -F dish_image=@docs/samples/dish_photo.jpg -F menu_images=@docs/samples/menu_photo.png -F top_k=2 -F explain=true http://localhost:8000/api/match
```

The response below is a real answer from the app. The lists are shortened to one item each and
the numbers are rounded.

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
      "p_match": 0.9957,
      "p_choice": 0.9999,
      "rank": 1
    }
  ],
  "decision": {
    "winner_id": "m0-02",
    "confidence": 0.9999,
    "abstained": false,
    "p_none": 0.0043,
    "reason": "The photo matches Ginger Chicken and Broccoli better because it shows chicken pieces in a light sauce with broccoli.",
    "perplexity": 1.0005,
    "confidence_score": 0.9995,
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

| Field | Meaning |
|---|---|
| `request_id` | An identifier for this request. The same value appears in the response header and in the server logs. |
| `menus` | Everything the reader found on each menu photo. |
| `ranking` | The best items, with the best one first. |
| `p_match` | How likely the photo shows this item when the item is judged alone. |
| `p_choice` | The share of this item among all items on the menus. The shares add up to 1. |
| `decision.winner_id` | The identifier of the chosen item. It is null when the API declines to choose. |
| `decision.abstained` | True when the API declines to choose. This is switched off today, so the API always returns the best item. |
| `decision.p_none` | How likely it is that the dish is not on the menu. |
| `decision.confidence_level` | The word `low`, `medium` or `high`. The app shows this to the user. |
| `decision.reason` | The explanation sentence. It is null when you did not ask for one. |
| `timings_ms` | The time of each step in milliseconds. |
| `versions` | The models and the prompt version that produced this answer. |
| `warnings` | Notes that did not stop the match, such as a menu that came from the cache. |

When one menu photo cannot be read and another can, the match continues with the readable menus.
The failed photo is reported in `warnings`.

## POST `/api/match/text`

This endpoint skips the menu reading. It compares the dish photo with names that you type, which
makes it a fast way to test the scorer model.

| Form field | Type | Required | Meaning |
|---|---|---|---|
| `dish_image` | file | yes | The photo of the dish. |
| `dish_names` | text | yes | Dish names, separated by commas or by new lines. |
| `top_k` | integer | no | How many ranked items to return. The default is 5. |

```bash
curl -s -F dish_image=@docs/samples/dish_photo.jpg -F "dish_names=Ginger Chicken and Broccoli, Mapo Tofu" http://localhost:8000/api/match/text
```

The response has the same format as the response of `/api/match`. The `menus` list holds one menu
built from the names you typed.

## POST `/api/menu/parse`

This endpoint reads one to five menu photos, sent in the `menu_images` field. It returns an object
with one key named `menus`. Each entry has the same format as an entry of `menus` in the match
response.

## GET `/health`

```json
{
  "status": "ok",
  "mode": "remote",
  "stages": {"gate": true, "read": true, "decide": true, "explain": true},
  "models": {
    "reader": {"ready": true, "state": "ready", "model": "qwen3.5-9b"},
    "scorer": {"ready": true, "state": "ready", "model": "all-vertex-v3-lora"}
  }
}
```

| Field | Meaning |
|---|---|
| `status` | The value is `ok` when both models are ready, `starting` when a model is loading, and `degraded` when a model is down. |
| `stages` | Whether each step of a match can run right now. |
| `models` | The state of each model service and the name of the model it serves. |

A call to this endpoint also wakes a sleeping model. The app calls it when the page opens, so the
models begin to load before the user sends the first photo. The answer is cached for 10 seconds.

## GET `/api/version`

```json
{
  "api": "0.3.0",
  "mode": "remote",
  "vlm_model": "qwen3.5-9b",
  "decision_model": "google/siglip2-so400m-patch16-384 (name+desc)",
  "prompt_version": "2.1",
  "data_version": "v2",
  "model_version": "v2",
  "scorer_model": "all-vertex-v3-lora",
  "models": {
    "reader": {"model": "qwen3.5-9b"},
    "scorer": {
      "model_id": "all-vertex-v3-lora",
      "dir": "/gcs/models/scorer/all-vertex-v3-lora",
      "base_model": "google/siglip2-so400m-patch16-384",
      "base_revision": "dd658faac399427308559e2c3ac1e99cbe43845d",
      "lora": {"target": "both", "r": 16, "alpha": 32, "dropout": 0.05},
      "data_fingerprint": "431d037a270482bc71a7d7ef414a186d40e73c9b0460ce813580bf7351ec7322",
      "source": "gs://ac215-513523-dishmatch/finetune-runs/all-vertex-v3/model/lora"
    }
  },
  "thresholds": {"tau_none": 1.0, "tau_match": 0.0, "conf_high": 0.75, "conf_medium": 0.4, "gate_menu_min": 0.5, "gate_food_min": 0.5},
  "limits": {"top_k": 5, "max_menu_images": 5},
  "model_card": {},
  "cache": {"menus": 0, "hits": 0, "misses": 0}
}
```

The `models.scorer` block names the fine tuned model that is loaded. The API learns these details
from the scorer service, so they are null until the scorer has answered one health check.

## Errors

Every error has the same format.

```json
{"error": "at least one menu image is required", "detail": {"field": "menu_images"}, "request_id": "r_8f3a2c"}
```

The `error` field is a sentence that the app shows to the user. The `detail` field gives more
information for developers.

| Status | When it happens | Example of `error` |
|---|---|---|
| 400 | The input is wrong. A field is missing, a file is not an image, or there are too many menu photos. | `at least one menu image is required` |
| 422 | A photo failed the check, or the reader found no dishes on the menus. | `The dish photo doesn't look like food` |
| 503 | A model service cannot be reached. | `menu reader unavailable: APIConnectionError` |
| 504 | A model service took too long. | `menu reader timed out` |

## Request identifiers

Every response has an `X-Request-Id` header. The JSON body of a match response and of an error
carries the same value in `request_id`. The server writes this value in each log line of the
request, so you can find the logs of one response. You can send your own `X-Request-Id` header and
the API will use it.

## Limits

| Limit | Value |
|---|---|
| Menu photos in one request | 5 |
| Size of one photo | 15 MB |
| Size of one request through the web container | 32 MB |
| Time allowed for the reader | 120 seconds locally and 600 seconds on Cloud Run |
| Time allowed for the scorer | 60 seconds locally and 300 seconds on Cloud Run |

The limits are longer on Cloud Run so that a request can wait for a sleeping model to start.

## Planned

These parts are designed and not built yet.

* A streaming version of the match endpoint will send an event when each step finishes. The app
  will then show real progress. Today the app estimates the current step from the time that has
  passed.
* The API will cap `top_k` at 10.
* The API will answer a request that is too large with a JSON error and status 413. Today the web
  container rejects such a request before it reaches the API.
