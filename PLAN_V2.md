# Dish-to-Menu Matcher — Complete Plan (v2)

Status: approved design, 2026-11-02. This document is the single plan for the next phase. It
replaces the model section of [PLAN.md](PLAN.md) (MS2); the MS2 data containers, manifests and
versioning scheme are kept and extended. Anyone on the team should be able to pick a milestone
from section 8 and build it from this document alone.

## 0. Summary

- **Product.** The user uploads one dish photo and one or more menu photos (any language). The app
  returns the menu item the photo shows, with a probability per candidate, an optional one-line
  explanation, and an explicit "not on these menus" outcome. No Google Maps or other external data
  in this version.
- **Two models.** `Qwen/Qwen3.5-9B` reads menus. SigLIP 2 So400m (`google/siglip2-so400m-patch16-384`)
  gates the inputs and matches the dish photo against the menu items. Nothing else runs in the
  serving path. d1-2B was the first decider; the comparison in section 12 replaced it.
- **Two app containers.** `frontend-app` (nginx serving a Vite/React build) and `api-service`
  (FastAPI orchestration, no model weights) in the root `docker-compose.yml`.
- **One GPU VM.** `g2-standard-4` with one NVIDIA L4 on GCP project `ac215-513523` hosts the two
  models behind a small model server. It is started for development sessions and grading, and
  stopped otherwise. Development runs locally and reaches the models through an SSH tunnel; the
  demo runs entirely on the VM.
- **Conventions.** Commits carry the author's name only (no co-author trailers, no tool
  attribution anywhere in the repo). Pydantic models are the single source of truth for every
  schema. Secrets live in `.env`, never in git.

## 1. Architecture

### 1.1 Development (daily)

```
 laptop                                              GCP, us-east1-b, VM "dishmatch-gpu" (L4)
 ┌──────────────────────────────────────────┐        ┌──────────────────────────────────────┐
 │ docker compose up                        │        │ docker compose up (src/model-server) │
 │                                          │  SSH   │                                      │
 │  frontend-app :3000 ──► api-service :8000│ tunnel │  vllm      :8001  Qwen3.5-4B         │
 │  (nginx, /api proxy)   (FastAPI)  ───────┼───────►│  scorer    :8003  SigLIP 2 So400m    │
 │                                          │        │  (both bound to 127.0.0.1 on the VM) │
 └──────────────────────────────────────────┘        └──────────────────────────────────────┘
```

`make tunnel` opens `localhost:8001` and `localhost:8002` on the laptop; the backend container
reaches them as `host.docker.internal`. No model port is ever exposed to the internet.

### 1.2 Demo and grading

```
 GCP VM "dishmatch-gpu" (public static IP, port 80 only)
 ┌───────────────────────────────────────────────────────────────┐
 │ docker network "dishmatch"                                    │
 │  frontend-app :80 ──► api-service :8000 ──► vllm :8000        │
 │                                        └──► scorer :8000      │
 └───────────────────────────────────────────────────────────────┘
```

Same two compose files, started on the VM with `MODEL_BACKEND=remote` and the in-network URLs.

### 1.3 Offline pipeline (data, evaluation, calibration)

`docker-compose.pipeline.yml` keeps the MS2 stages `data-collector -> data-processor ->
model-training`, now producing data/model version `v2` (section 6). It runs on the GPU VM when
evaluation needs the models, and on a laptop for the data stages.

## 2. Models and request flow

### 2.1 Models

| Model | Size | Used for | License | Served by |
|---|---|---|---|---|
| `Qwen/Qwen3.5-9B` (native vision, Mar 2026) | 9B | Stage 1 menu reading: one call per menu image (up to 2048 px), JSON output constrained to the Pydantic `MenuDoc` schema. Optional one-sentence explanation (off in the app). Replaced Qwen3.5-4B on 2026-11-05 for translation quality, at about twice the read time. | Apache 2.0 | vLLM, OpenAI-compatible API, FP8, n-gram speculation, 16k context |
| `google/siglip2-so400m-patch16-384` (SigLIP 2, Feb 2025) | 1.1B | Stage 0 gate (each photo vs "menu" / "food" / "other" prompts) and Stage 2 match: cosine similarity between the dish photo and one text per menu item; the learned sigmoid gives P(match), a softmax gives P(choice). | Apache 2.0 | `scorer` (FastAPI + Transformers), fp16 on the GPU |

Not in the product: d1-2B (kept behind the Compose profile `experiments` for the comparison
harness), the Qwen log-probability judge (`DECISION_MODEL=qwen`, ablation), rerankers, ChromaDB.

VRAM on the L4 (24 GB): vLLM with Qwen3.5-4B in FP8 at `--gpu-memory-utilization 0.75` (18 GB
including KV cache); the SigLIP 2 scorer about 2.5 GB.

### 2.2 Request flow

```
POST /api/match (dish_image, menu_images[1..N], top_k=5, explain=false)
  │
  ├─ preprocess        EXIF transpose, RGB; menus ≤ 1536 px long side, dish ≤ 512 px;
  │                    sha256 per image (cache key for stage 1)
  │
  ├─ stage 0  gate     SigLIP 2 scorer, one call per image against three prompts
  │                    (menu / food / other), softmax; menu images → P(menu), dish → P(food)
  │                    below GATE_MENU_MIN / GATE_FOOD_MIN → 422 with the probabilities
  │
  ├─ stage 1  read     Qwen3.5-4B via vLLM, one call per menu image, all menus in parallel,
  │                    response_format = MenuDoc JSON schema, cached by image hash
  │
  ├─ merge             items from all menus → candidates[]; drop is_food=false; dedupe by
  │                    normalized name (casefold, strip punctuation/prices); keep menu_id + line
  │
  ├─ stage 2  match    SigLIP 2 scorer: dish photo vs one text per candidate, one call for any N
  │                    cosine → P(match) = sigmoid, P(choice) = softmax (see 2.4)
  │                    → ranking, winner, P(none) = 1 - max P(match)
  │
  ├─ explain (opt.)    Qwen3.5-4B, one sentence on winner vs runner-up; never changes the ranking
  │
  └─ response          MatchResponse (section 2.5)
```

### 2.3 Stage 1 schema and prompt

```python
class MenuItem(BaseModel):
    id: str                      # "m{menu_index}-{line:02d}", assigned by the backend after parsing
    section: str | None
    name_original: str           # exact spelling on the menu
    name_english: str            # translation or transliteration
    description_visual: str      # one line: what the dish looks like on a plate
    price: float | None
    currency: str | None
    is_food: bool                # false for drinks, headers mistaken as items, etc.

class MenuDoc(BaseModel):
    menu_language: str           # ISO 639-1
    currency: str | None         # ISO 4217 if printed or inferable
    cuisine_hint: str | None     # e.g. "Thai", "Sichuan", "Italian"
    items: list[MenuItem]
```

Prompt (system): "You read restaurant menus. Return every dish line as an item. Do not include
drinks, section headers, addresses, phone numbers or marketing text as items. Keep
`name_original` exactly as printed. Write `description_visual` as one short English sentence
describing how the dish looks when served: main ingredients, colour, shape, sauce, garnish."
User turn: the menu image plus "Extract the menu." Decoding is constrained with
`response_format={"type": "json_schema", "json_schema": MenuDoc.model_json_schema()}`
(vLLM structured outputs). The reply is parsed with `MenuDoc.model_validate_json`; validators
normalize prices ("12,50" → 12.5), drop items with empty `name_original`, and cap
`description_visual` at 200 characters. The backend assigns `id`s.

### 2.4 Stage 2 matching and decision rule

The backend builds one text per candidate and sends them with the dish photo to the scorer:

```python
FOOD_TEMPLATE = "a photo of {}, a type of food."
def scorer_text(c, variant="name+desc"):          # dishmatch_core/prompts.py
    core = c.name_english if variant == "name" else f"{c.name_english}, {c.description_visual}"
    return FOOD_TEMPLATE.format(core.lower())      # SigLIP expects lower-cased captions
```

The scorer (SigLIP 2 So400m, section 4.3) embeds the photo once and every text, and returns per
item the cosine, `p_match = sigmoid(scale * cosine + bias)` with the learned scale and bias of
the model (an independent "this text matches this photo" probability), and
`p_choice = softmax(scale * cosine)` over the items. One call covers any number of items.

Decision (pure function in `dishmatch_core/decision.py`, unit-tested):

```
ranking    = candidates sorted by P(choice) desc, ties by P(match) desc
winner     = argmax P(choice)
confidence = P(choice=winner)
P(none)    = 1 - max P(match)
abstain    = P(none) > TAU_NONE  or  P(match_winner) < TAU_MATCH
```

Abstention is off until calibrated (`TAU_NONE=1.0`, `TAU_MATCH=0.0`, see section 11): the app
always returns the top dish. On abstention the response would still carry the ranking as
"closest items".

**Confidence (one indicator).** The perplexity of the match distribution, `exp(entropy(P(choice)))`,
is the number of dishes the model is effectively torn between; `confidence_score = 1 / perplexity`
is shown as a bar with three bands and a label, no percentages on the result card:

| Band | Colour | `confidence_score` | Perplexity |
|---|---|---|---|
| high | green | >= `CONF_HIGH` (0.75) | <= 1.33, one clear dish |
| medium | orange | >= `CONF_MEDIUM` (0.40) | <= 2.5, torn between about two |
| low | red | below | three or more plausible dishes |

Unlike the top probability it does not depend on the menu length, and unlike a length-normalised
entropy it cannot be fooled by a long tail: a two-way tie scores 0.5 on any menu. The two cut-offs
are calibrated in M5 (green band right >= 90% of the time) and stored in the model card. The
per-item percentages (`p_choice`) appear only in the "See what we read" sheet.

Alternative deciders stay selectable for experiments: `DECISION_MODEL=qwen` (the menu-reading VLM
chooses a lettered option, first-token log-probabilities) and `DECISION_MODEL=d1` (d1-2B through
`d1-server`, Compose profile `experiments`).

Explanation (`explain=true`, off in the app): Qwen3.5-4B gets the dish image, the winner and the
runner-up and answers with one plain sentence, at most 40 words.

### 2.5 API contract

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/api/match` | multipart: `dish_image` (1), `menu_images` (1..`MAX_MENU_IMAGES`), `top_k` (int, default 5), `explain` (bool, default false) | `MatchResponse` |
| POST | `/api/menu/parse` | `menu_images` (1..N) | `{"menus": [MenuDoc]}` |
| POST | `/api/match/text` | `dish_image`, `dish_names` (comma or newline separated) | `{"ranking": [...], "decision": {...}}` (stage 2 on typed names; for tests and the frontend) |
| GET | `/api/version` | | mode, model ids, prompt versions, thresholds, `DATA_VERSION`, `MODEL_VERSION`, model card excerpt |
| GET | `/health` | | `{"status", "mode", "stages": {"gate", "read", "decide", "explain"}}` with per-dependency reachability |

```python
class RankedItem(BaseModel):
    id: str; menu_index: int; name_original: str; name_english: str
    description_visual: str; section: str | None; price: float | None; currency: str | None
    p_match: float; p_choice: float; rank: int

class Decision(BaseModel):
    winner_id: str | None; confidence: float; abstained: bool; p_none: float; reason: str | None

class MatchResponse(BaseModel):
    menus: list[MenuDoc]; ranking: list[RankedItem]; decision: Decision
    timings_ms: dict[str, int]; versions: dict[str, str]; mode: str
```

Errors: `400` unreadable image or too many menus; `422` gate rejected (body carries the
probabilities and which image) or no food items found; `503` a model dependency is down
(body names it); `504` model timeout. All error bodies are `{"error": str, "detail": {...}}`.

## 3. Repository layout (target)

```
.
├── docker-compose.yml              frontend-app + api-service (the only two services)
├── docker-compose.pipeline.yml     data-collector -> data-processor -> model-training (offline)
├── Makefile                        up | down | test | tunnel | models-up | vm-start | vm-stop | pipeline | demo
├── .env.example                    every variable with a comment
├── PLAN.md                         MS2 plan (history)
├── PLAN_V2.md                      this document
├── README.md                       quick start (rewritten for v2)
├── reports/                        milestone evidence
└── src/
    ├── dishmatch-core/             shared package (pure logic, no model weights)
    │   └── dishmatch_core/
    │       ├── schemas.py          MenuDoc, MenuItem, Candidate, RankedItem, Decision, MatchResponse, GateResult, Explanation
    │       ├── prompts.py          stage-1 system prompt, scorer texts and gate prompts, judge/d1 question builders, PROMPT_VERSION
    │       ├── preprocess.py       load, EXIF, resize, hash
    │       ├── merge.py            candidates from MenuDocs, dedupe
    │       ├── decision.py         rank/abstain rules, two-pass selection
    │       ├── versioning.py       manifests (from MS2)
    │       ├── metrics.py          top-k, MRR, ECE, abstention P/R
    │       ├── ocr.py, menu_parser.py, synth_menu.py   MS2 lite engines (kept for lite mode + baselines)
    │       └── siglip.py           SigLIP 2 base scorer (lite mode + baseline only)
    ├── api-service/                backend
    │   ├── Dockerfile              thin image (no torch) unless LITE=1 build arg
    │   ├── pyproject.toml
    │   ├── api/
    │   │   ├── main.py             app factory, routes, error handlers
    │   │   ├── config.py           Settings (pydantic-settings) from env
    │   │   ├── pipeline.py         orchestrate(): the flow in 2.2
    │   │   ├── clients/vllm.py     AsyncOpenAI client wrapper: read_menu(), explain()
    │   │   ├── clients/scorer.py   httpx wrapper: score(image, texts) -> cosine, p_match, p_choice
    │   │   ├── clients/d1.py       httpx wrapper for d1-server (experiments)
    │   │   ├── cache.py            LRU (size 256) MenuDoc by image hash
    │   │   └── lite/               optional local engines when MODEL_BACKEND=lite
    │   └── tests/                  contract tests with fake clients; decision/merge unit tests
    ├── frontend-app/               frontend
    │   ├── Dockerfile              node:22 build -> nginx:alpine
    │   ├── nginx.conf              static + /api proxy to api-service:8000, client_max_body_size 40m
    │   ├── package.json, vite.config.ts, tsconfig.json, index.html
    │   └── src/
    │       ├── main.tsx, App.tsx
    │       ├── api.ts              fetch wrapper, typed by types.ts
    │       ├── types.ts            mirrors schemas.py (checked by a test against /openapi.json)
    │       ├── styles.css          design tokens (section 4.2)
    │       └── components/         DishPicker, MenuPicker, PrimaryButton, ResultCard, RankingList, MenuSheet, StatusLine
    ├── model-server/               runs on the GPU VM only
    │   ├── docker-compose.yml      vllm + scorer (+ d1-server behind profile experiments)
    │   ├── .env.example            MODEL_API_KEY, model ids, vLLM flags
    │   ├── scorer/                 FastAPI + Transformers: SigLIP 2 So400m, /v1/score
    │   └── d1-server/
    │       ├── Dockerfile          python 3.12 + torch (CUDA) + transformers>=5.19 + fastapi
    │       ├── pyproject.toml
    │       └── server.py           /health, /v1/ask
    ├── data-collector/, data-processor/, model-training/     offline pipeline (section 6)
    └── deployment/
        ├── README.md               the GCP runbook (section 7, kept in sync)
        ├── create_vm.sh            quota check, static IP, VM, firewall, schedule
        ├── startup.sh              VM startup script: NVIDIA driver, Docker, container toolkit
        ├── tunnel.sh               SSH port forwarding
        └── demo_up.sh              start model server + app on the VM
```

## 4. Component specifications

### 4.1 Backend (`src/api-service`)

- **Stack.** Python 3.12, FastAPI, uvicorn, Pydantic v2, `openai` (async client for vLLM),
  `httpx`, Pillow. The default image has no torch; `docker build --build-arg LITE=1` adds
  PaddleOCR, SigLIP 2 and torch-cpu for `MODEL_BACKEND=lite`.
- **Config (env, via `Settings`).** `MODEL_BACKEND=remote|lite`, `VLLM_URL`, `VLLM_MODEL`
  (served name, `qwen3.5-4b`), `D1_URL`, `MODEL_API_KEY`, `TOP_K=5`, `MAX_MENU_IMAGES=5`,
  `MENU_MAX_SIDE=1536`, `DISH_MAX_SIDE=512`, `TAU_NONE`, `TAU_MATCH`, `GATE_MENU_MIN=0.5`,
  `GATE_FOOD_MIN=0.5`, `EXPLAIN_DEFAULT=false`, `REQUEST_TIMEOUT_S=90`, `ALLOWED_ORIGINS`,
  `DATA_VERSION`, `MODEL_VERSION`, `MODEL_CARD_PATH` (optional; overrides thresholds when present).
- **Orchestration (`pipeline.py`).** `async def orchestrate(dish, menus, top_k, explain)`:
  preprocess → `asyncio.gather` of gate calls → `asyncio.gather` of stage-1 calls (cache first) →
  merge → stage 2 (one scorer call) → optional explain → `MatchResponse`. Every stage records
  `timings_ms`. Partial failure policy: if one menu fails stage 1, the response includes the
  others and lists the failed menu index in `detail.warnings`; if all fail, `503`.
- **Clients.** `clients/vllm.py` uses `AsyncOpenAI(base_url=VLLM_URL, api_key=MODEL_API_KEY)` and
  `chat.completions.create(..., response_format=<MenuDoc schema>)` with the image as a data URL.
  `clients/scorer.py` posts JSON `{image_b64, texts}` with `Authorization: Bearer`.
  Both have timeouts, one retry on connection errors, and raise typed exceptions mapped to
  `503`/`504`.
- **Caching.** `cache.py`: in-memory LRU keyed by `sha256(image bytes) + PROMPT_VERSION +
  VLLM_MODEL`. Re-uploading the same menu skips stage 1.
- **Tests (`make test`, no network, no weights).** Contract tests use `create_app(components)`
  with fake vLLM, scorer and d1 clients; unit tests for `merge`, `decision` (ranking and
  abstention), schema validators, and the `types.ts` mirror check.

### 4.2 Frontend (`src/frontend-app`)

- **Stack.** Vite 6, React 19, TypeScript (strict). No UI framework, no state library; one page.
  Built into `nginx:alpine`; nginx proxies `/api/*` to `api-service:8000` so the browser never
  needs CORS. Google Fonts allowed for Inter; no other external requests, no analytics.
- **Screen (one).** Phone-first, max content width 480 px centred on desktop, 16 px gutters.
  1. Header: product name and a small mode badge ("live" or "lite").
  2. **Dish picker**: one large card, "Your dish", tap or drop to add; shows the photo once chosen
     with a small "×" to clear. Uses `<input type="file" accept="image/*" capture="environment">`.
  3. **Menu picker**: one card, "Menu photos", accepts several; thumbnails in a row with "×".
  4. **One primary button**: "Find my dish". Disabled until both pickers are filled. While
     working it shows the current stage ("Reading 2 menus…", "Matching…") instead of a spinner.
  5. **Result**: a card with the winner's English name, original name underneath, the
     probability as a thin bar and a number, the section and price, and the explanation line when
     present. Then "Also possible" with the next two items (name + probability). If abstained:
     "This dish doesn't seem to be on these menus" with "closest items" below.
  6. **Menus sheet**: a collapsed row "See what we read" that expands the parsed menus with the
     winning line highlighted.
  There are no other buttons, menus or settings on the page.
- **Design tokens (`styles.css`).** `--bg`, `--surface`, `--text`, `--muted`, `--accent`
  (one deep green), `--danger`; light and dark via `prefers-color-scheme`; Inter, 16 px base,
  1.5 line height, 12 px radius, soft 1 px borders, no drop shadows, 44 px minimum tap targets,
  transitions of 150 ms only. Contrast at least 4.5:1 for text.
- **States.** idle → ready → gating → reading → matching → result | abstained | error. Errors
  render as a single line under the button in `--danger` with a plain sentence from the API
  (e.g. "The second photo doesn't look like a menu").
- **Tests.** `vitest` for the result/abstain rendering and the API wrapper against a mocked
  `MatchResponse`.

### 4.3 Model server (`src/model-server`, GPU VM only)

- **`vllm` service.** Image `vllm/vllm-openai:<pinned tag that lists Qwen3.5 support>`.
  Command: `--model Qwen/Qwen3.5-4B --served-model-name qwen3.5-4b --api-key ${MODEL_API_KEY}
  --quantization fp8 --max-model-len 12288 --max-num-seqs 4 --gpu-memory-utilization 0.75
  --limit-mm-per-prompt '{"image": 1}'`. Port `127.0.0.1:8001 -> 8000`. Volume `hf_cache`
  for weights. Health: `GET /health`.
- **`scorer` service.** FastAPI on `127.0.0.1:8003 -> 8000`. Loads `google/siglip2-so400m-patch16-384`
  (pinned revision) in fp16 with `AutoModel` / `AutoProcessor`. Endpoints:
  - `GET /health` → `{"model", "revision", "device", "ready", "scale", "bias"}`.
  - `POST /v1/score` (Bearer `MODEL_API_KEY`): `{"image_b64": str, "texts": [str, ...]}` →
    `{"cosine": [...], "p_match": [...], "p_choice": [...], "scale", "bias", "timing_ms"}`. The
    server is generic: the backend composes the texts (gate prompts, menu items), so the matching
    logic is tested without a GPU.
  - A `threading.Lock` serializes GPU calls; a call with ten texts takes well under 100 ms.
- **`d1-server` service** (Compose profile `experiments`): the first decider, kept only for the
  comparison harness. Not started by default.
- **Network.** Both services join the external Docker network `dishmatch` so the app compose can
  reach them as `http://vllm:8000` and `http://scorer:8000` in demo mode. Ports are bound to
  loopback for the tunnel; nothing is published to the internet.
- **Startup time.** First boot downloads about 12 GB of weights (one-off, cached on disk); later
  starts take a few minutes for vLLM (compile caches warm) and about 30 s for the scorer.

### 4.4 Shared package (`src/dishmatch-core`)

Pure Python, no model weights, installed into the backend, the pipeline containers and the tests.
`schemas.py` is the only place a field is defined; `prompts.py` carries `PROMPT_VERSION` which is
reported by `/api/version` and used in cache keys and manifests.

## 5. Compose, Makefile, environment

### 5.1 `docker-compose.yml` (root, exactly two services)

```yaml
services:
  api-service:
    build: { context: ./src, dockerfile: api-service/Dockerfile, args: { LITE: "${LITE:-0}" } }
    env_file: .env
    environment:
      VLLM_URL: ${VLLM_URL:-http://host.docker.internal:8001/v1}
      D1_URL: ${D1_URL:-http://host.docker.internal:8002}
    extra_hosts: ["host.docker.internal:host-gateway"]
    ports: ["${API_PORT:-8000}:8000"]
    networks: [dishmatch]
  frontend-app:
    build: ./src/frontend-app
    ports: ["${FRONTEND_PORT:-3000}:80"]
    depends_on: [api-service]
    networks: [dishmatch]
networks:
  dishmatch:
    name: dishmatch
    external: ${DISHMATCH_NET_EXTERNAL:-false}   # true on the VM so the app joins the model-server network
```

### 5.2 Makefile targets

| Target | Does |
|---|---|
| `make up` / `make down` | `docker compose up --build -d` / `down` |
| `make test` | backend pytest in the image + frontend vitest |
| `make tunnel` | plain OpenSSH with the gcloud key: `-L 8001:localhost:8001 -L 8003:localhost:8003` (`src/deployment/tunnel.sh`) |
| `make vm-start` / `make vm-stop` | start / stop the GPU VM |
| `make models-up` / `make models-down` | on the VM: `docker compose -f src/model-server/docker-compose.yml up -d` / `down` |
| `make demo` | on the VM: models-up, then the app compose with `FRONTEND_PORT=80`, `VLLM_URL=http://vllm:8000/v1`, `SCORER_URL=http://scorer:8000`, `DISHMATCH_NET_EXTERNAL=true` |
| `make pipeline` | `docker compose -f docker-compose.pipeline.yml up --build` |

### 5.3 `.env.example` (complete)

```
# app
MODEL_BACKEND=remote            # remote | lite
API_PORT=8000
FRONTEND_PORT=3000
ALLOWED_ORIGINS=http://localhost:3000
TOP_K=5
MAX_MENU_IMAGES=5
EXPLAIN_DEFAULT=false
TAU_NONE=0.5
TAU_MATCH=0.3
GATE_MENU_MIN=0.5
GATE_FOOD_MIN=0.5
DATA_VERSION=v2
MODEL_VERSION=v2
# models (dev: through the SSH tunnel; demo on the VM: http://vllm:8000/v1 and http://scorer:8000)
DECISION_MODEL=siglip            # siglip | qwen | d1
SCORER_TEXT=name+desc            # name | name+desc
VLLM_URL=http://host.docker.internal:8001/v1
VLLM_MODEL=qwen3.5-4b
SCORER_URL=http://host.docker.internal:8003
D1_URL=http://host.docker.internal:8002      # experiments only
MODEL_API_KEY=change-me          # generate: openssl rand -hex 32 ; same value in src/model-server/.env
# gcp
GCP_PROJECT=ac215-513523
GCP_ZONE=us-east1-b
VM_NAME=dishmatch-gpu
```

## 6. Offline pipeline, evaluation, calibration (`docker-compose.pipeline.yml`)

### 6.1 data-collector → `data/raw/v2/`

| Source | What | Use | License |
|---|---|---|---|
| `zmao/chinese_food_caption` | 720 captioned dish photos | eval (from MS2) | as in MS2 |
| `worldcuisines/vqa` | 500 dishes, 30 languages; images are Wikimedia URLs | multilingual eval | CC-BY-SA 4.0, keep attribution |
| MOTBench (`gitwzl/MOTBench`) | 130 real menu photos (65 zh, 65 en) with item/price labels | stage-1 eval | no license file: evaluation only, never redistributed |

Cap 20 images per WorldCuisines dish; record HF revision, URL and SHA-256 per file; skip
unavailable images. Manifest as in MS2.

### 6.2 data-processor → `data/processed/v2/`

1. Dish images → 512 px long side. Menus untouched except EXIF.
2. Synthetic menus v2: MS2 renderer + Noto fonts (CJK, Thai, Devanagari, Arabic, Cyrillic),
   WorldCuisines names in the menu's language, local currencies, ground truth. About 2,000.
3. Matching eval sets: per (dish, language), a menu of 10 / 20 / 40 / 80 items from the same
   cuisine (hard negatives); 10% "not on the menu" samples for abstention. Per-language splits;
   `validation` (calibration) and `test`.
4. Stage-1 eval set: MOTBench + 300 held-out synthetic menus.
5. Stage 1 is run on every menu (Qwen and the lite engine) and stored, so stage 2 is evaluated on
   real extracted candidates as well as oracle names.

### 6.3 model-training → `data/models/v2/` (evaluate, calibrate, model card)

No weights are trained in this phase. Runs against the model server; every run is appended to
`experiment_log.json` with config, timings and worked examples.

- Stage 1: item recall / precision (fuzzy), price accuracy, per language; Qwen3.5-4B vs
  PaddleOCR + rules.
- Stage 2: top-1 / top-3 / top-5, MRR, abstention precision / recall, expected calibration error,
  latency p50 / p95; per language group and per menu size. Ablations: candidate text (original
  only, + English, + description); yes/no only vs choice only vs combined; single vs two-pass.
- Baseline rows: MS2 CLIP B/32 pipeline; SigLIP 2 base zero-shot; "direct VLM" (Qwen shown the
  menu photos and the dish, no stages).
- Calibration: grid over `TAU_NONE`, `TAU_MATCH` on `validation`, optimizing accuracy subject to
  abstention precision ≥ 0.8; the chosen values, prompt version, model ids and the processed-data
  fingerprint go to `model_card.json`, which the API loads at startup.
- Outputs: `experiment_log.json`, `metrics.md`, `model_card.json`.

Fine-tuning comes after this table exists. Stage 2 first: contrastive fine-tuning of SigLIP 2 with
the sigmoid loss on dish photos paired with multilingual menu names (WorldCuisines), where the
other items of the same menu are the negatives; one or two hours on the L4. Stage 1 LoRA SFT on
Qwen3.5-4B with synthetic menus (standard TRL) only if item recall on real menus is the bottleneck.

## 7. GCP runbook (`src/deployment/README.md` mirrors this)

### 7.1 Device and cost

Recommendation: **`g2-standard-4` with one NVIDIA L4 (24 GB), on-demand, Ubuntu 24.04 (Deep Learning VM
image with the NVIDIA driver preinstalled), 150 GB pd-balanced boot disk, one static external IP.**
The zone is decided by L4 stock: `create_vm.sh` tries the us-east1 zones first, then the other US
zones. The VM currently lives in `us-west1-c` (all us-east1 zones were sold out on 2026-11-03);
`GCP_ZONE` in `.env` records where it is. Rates from the Cloud
Billing catalog for us-east1 (November 2026):

| Item | Rate | Note |
|---|---|---|
| g2-standard-4 + 1 L4, on-demand | $0.71 / hour | 4 vCPU, 16 GB RAM, 24 GB VRAM |
| Same, Spot | $0.42 / hour | can be stopped by Google at any time; not for demos |
| Boot disk 150 GB pd-balanced | $15 / month | charged also while the VM is stopped |
| Static external IPv4 | about $4 / month | keeps the demo URL stable (currently 136.118.16.123) |

Budget at the planned usage (VM on only during work sessions and grading):

| Usage | GPU hours / month | Monthly cost |
|---|---|---|
| Light development: 3 h/day, 5 days/week | 60 | about $57 |
| Heavy development + evaluation runs | 120 | about $99 |
| Left running 24/7 (what the nightly auto-stop prevents) | 730 | about $530 |

Why not a T4 (`n1-standard-4` + T4, $0.54 / hour): 16 GB VRAM forces Qwen3.5-4B into 4-bit, no
bf16, slower generation, and the saving is $0.17 / hour. Why not an A100 ($3.67 / hour): nothing
in this stack needs it.

### 7.2 One-time setup (infra owner, about one hour plus quota wait)

1. **GPU quota** (the project currently has `GPUS_ALL_REGIONS = 0`; `NVIDIA_L4_GPUS` in
   us-east1 is already 1). Console: IAM & Admin → Quotas & System Limits → filter
   "GPUs (all regions)" → Edit → 1 → justification "Harvard AC215 course project, one L4 for model
   serving". Or:
   ```bash
   gcloud services enable cloudquotas.googleapis.com --project ac215-513523
   gcloud beta quotas preferences create --project ac215-513523 --service compute.googleapis.com \
     --quota-id GPUS-ALL-REGIONS-per-project --preferred-value 1 --email rlu@g.harvard.edu \
     --justification "Harvard AC215 course project: one NVIDIA L4 for model serving"
   ```
   Approval usually arrives within minutes to two days. Nothing below works until it does.
2. **Static IP, firewall, VM** (`src/deployment/create_vm.sh`):
   ```bash
   gcloud compute addresses create dishmatch-ip --region us-east1
   gcloud compute firewall-rules create dishmatch-web --allow tcp:80 --target-tags dishmatch \
     --source-ranges 0.0.0.0/0 --description "demo frontend"
   gcloud compute instances create dishmatch-gpu --zone us-east1-b --machine-type g2-standard-4 \
     --accelerator type=nvidia-l4,count=1 --maintenance-policy TERMINATE \
     --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
     --boot-disk-size 100GB --boot-disk-type pd-balanced --address dishmatch-ip --tags dishmatch \
     --metadata-from-file startup-script=src/deployment/startup.sh
   ```
   SSH stays on the default rule (port 22 via `gcloud compute ssh`, which uses OS Login keys).
3. **Startup script** (`startup.sh`, runs on every boot, idempotent): install the NVIDIA driver
   (`ubuntu-drivers install --gpgpu`, reboot once), Docker (`get.docker.com`), the NVIDIA
   container toolkit (`nvidia-ctk runtime configure --runtime=docker`), create the `dishmatch`
   Docker network, clone or pull the repo into `/opt/dishmatch`. Verify with `nvidia-smi` and
   `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi`.
4. **Nightly auto-stop** (cost guard):
   ```bash
   gcloud compute resource-policies create instance-schedule dishmatch-nightly-stop \
     --region us-east1 --vm-stop-schedule "0 2 * * *" --timezone America/New_York
   gcloud compute instances add-resource-policies dishmatch-gpu --zone us-east1-b \
     --resource-policies dishmatch-nightly-stop
   ```
5. **Model server**: on the VM, copy `src/model-server/.env.example` to `.env`, set
   `MODEL_API_KEY`, run `make models-up`, wait for both `/health` endpoints. First run downloads
   the weights.

### 7.3 Daily use

```bash
make vm-start      # about 1 minute to boot; containers restart automatically (restart: unless-stopped)
make tunnel        # keep this terminal open
make up            # local frontend on http://localhost:3000
make vm-stop       # at the end of the session (the schedule also stops it at 02:00)
```

### 7.4 Demo / grading

On the VM: `make demo`. The app is at `http://<static IP>/`. Afterwards `make vm-stop`. Keep the
grading window in mind: starting the VM and the models takes about 4 minutes end to end.

## 8. Milestones

Roles: **BE** backend owner, **FE** frontend owner, **ML** evaluation owner, **INF** infra owner.
Order matters only where stated; M1 and M2 run in parallel with M3.

| # | Milestone | Owner | Tasks | Done when |
|---|---|---|---|---|
| M0 | Repo reshaped (0.5 day) | BE | Move pipeline services to `docker-compose.pipeline.yml`; root compose has only the two app services; remove ChromaDB; add `.env.example`, Makefile targets, CI running `make test`; rewrite README quick start | `make up` starts two containers; `make test` passes in CI |
| M1 | GPU VM + model server (1 day + quota wait) | INF | Quota request (first); `create_vm.sh`, `startup.sh`; `src/model-server` compose, `d1-server`; tunnel script | From a laptop through the tunnel: `curl localhost:8001/v1/models` lists `qwen3.5-4b`; `POST localhost:8002/v1/ask` answers a yes/no question about a sample image |
| M2 | Backend remote mode (2 days) | BE | `schemas.py`, `prompts.py`, `merge.py`, `decision.py`; vLLM + d1 clients; `pipeline.py`; routes; cache; tests with fakes | `make test` green; a real `/api/match` through the tunnel with `reports/ms2/sample` images returns a ranking and timings |
| M3 | Frontend (2 days) | FE | Vite/React app per 4.2; nginx; `types.ts` mirror test; vitest | Full flow works on a phone on the same Wi-Fi against the local backend; abstained and error states render |
| M4 | Lite mode (1 day, optional) | BE | `LITE=1` build; PaddleOCR + rules + SigLIP 2 behind `MODEL_BACKEND=lite` | `/api/match` works with the VM off; mode badge shows "lite" |
| M5 | Data v2 + evaluation + calibration (3 days) | ML | Collector and processor per 6.1–6.2; eval harness per 6.3 on the VM; model card with thresholds; baseline rows | `metrics.md` has the stage-1 and stage-2 tables per language and menu size, the baseline rows, and the calibrated thresholds; API loads the model card |
| M6 | Demo deployment + report (1 day) | INF + all | `make demo`; smoke test from a phone; `reports/<milestone>/` with logs, sample request/response, metrics; README final | Graders can open `http://<static IP>/` and match a dish within 30 s; report folder complete |

Day-1 checklist: INF files the quota request (M1 step 1) before anything else; BE starts M0;
FE starts M3 against the fake backend (`make up` with `MODEL_BACKEND=lite` is not required: the
contract tests ship a sample `MatchResponse` JSON the frontend can use as a mock).

## 9. Conventions

- **Git.** Commit messages describe the change in one line plus an optional body; the author is
  the team member; no co-author trailers and no tool attributions in commits, code, comments or
  docs. Branch per milestone (`m2-backend`), PR into `main`, one approval.
- **Python.** 3.12, `uv`, `ruff` (format + lint), type hints everywhere, Pydantic v2 models for
  every external shape. Tests with `pytest`; no test downloads weights or calls the network.
- **TypeScript.** strict mode, `eslint`, `prettier`; `types.ts` must match `/openapi.json`
  (test).
- **Secrets.** `.env` and `src/model-server/.env` are git-ignored; `MODEL_API_KEY` is generated
  with `openssl rand -hex 32` and shared through the team's password manager, never in chat or
  docs.
- **Versions.** Pin the vLLM image tag, `transformers`, `torch` and the two model revisions
  (HF commit hashes) in the model server; record them in `/api/version` and the model card.
- **Images in transit.** Development traffic goes through the SSH tunnel (encrypted). The demo
  serves plain HTTP on port 80; if a domain becomes available, add Caddy with automatic TLS in
  front of `frontend-app`.

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| GPU quota denied or slow | File on day 1; fallback is a T4 request (separate quota) or the hosted Gemini variant for stages 1 and 2 |
| Qwen3.5 / SigLIP 2 need recent vLLM / transformers | Pin tags and model revisions; keep the model server isolated from the app image |
| SigLIP 2 measured on English synthetic menus only | M5 multilingual evaluation (WorldCuisines) before trusting it on non-Latin menus |
| Menu with 80+ items across several menus | one scorer call handles any N; `MAX_MENU_IMAGES=5` |
| Cost overrun | nightly auto-stop; `make vm-stop` in the daily routine; billing alert at $50 and $100 on the project |
| Real multilingual menus score below MS2 synthetic numbers | report top-3 in the UI; per-language table in the report |

## 11. Status (2026-11-05)

Deployed on the VM and verified through the public URL (http://136.118.16.123/): the
redesigned frontend, the backend with perplexity-based confidence, the SigLIP 2 scorer and the
Qwen3.5-9B reader (FP8, 16k context, menus at 2048 px). Milestones M0 to M3 and the model
switch are done on branch `v2`; M4 (lite mode), M5 (data v2 + evaluation + calibration) and M6
(report) remain. The demo stack runs on the VM with `src/deployment/demo_up.sh`; the VM is
stopped between sessions (`make vm-stop`, nightly schedule at 02:00 ET).

Measurements on the VM, no tunnel (MS2 sample dish and 10-item synthetic menu):

| Stage | Qwen3.5-4B, 1536 px (2026-11-04) | Qwen3.5-9B, 2048 px (2026-11-05) |
|---|---|---|
| gate (2 images), SigLIP 2 | 0.09 s | 0.10 s |
| read (1 menu) | 11.0 s | 17.9 s |
| match (10 items), SigLIP 2 | 0.04 s | 0.06 s |
| total, cold | 12.2 s | 19.4 s (0.17 s when the menu is cached) |

Both readers extract the sample menu completely; the 9B was chosen after the 4B mistranslated
藤椒鸡 on a real Sichuan menu. The 9B read is the latency to work on next: the parallel-tile
read (two halves at once, measured 7.6 s with the 4B) and 1536 px instead of 2048 px are the
two levers, both configuration-level.

Confidence in the app: `confidence_score = 1 / perplexity` of the match distribution, bands
high >= 0.75 / medium >= 0.40 / low, shown as a coloured bar with a label; no percentages on the
result card; per-item percentages only in the "See what we read" sheet. The sample dish scores
0.996 (perplexity 1.004, high). Abstention stays off (`TAU_NONE=1.0`, `TAU_MATCH=0.0`): on 120
samples the true item's sigmoid P(match) had a 25th percentile of 0.09, so no threshold keeps
most true matches; the perplexity bands are the signal to calibrate on "not on the menu" samples
in M5. With the 9B descriptions the sample's P(match) rose from 0.46 to 0.66.

Known issues and next steps:

1. **Read latency with the 9B**: parallel tiles or 1536 px (above).
2. **Calibrate the confidence bands and abstention** with "not on the menu" samples (M5).
3. **Multilingual evaluation** (MOTBench, WorldCuisines) for stage 1 translation quality and the
   scorer on non-Latin names; try the original-script name as a second SigLIP text.
4. **Operations**: gcloud login expires daily; L4 stock in us-west1-c ran out two nights running
   (`stage_disks.sh` + `claim_vm.sh` move the VM from snapshot `dishmatch-gpu-20261103`);
   vLLM needs 80% of the GPU for the 9B (60% left 0.4 GB of KV cache); the `transformers` 5 API
   returns output objects from `get_*_features` (handled in the scorer).
5. **Probe script quirk**: the toy structured-output question in `probe_models.py` returns empty
   strings from vLLM while real menu reads work; informational only.

## 12. Decision-model comparison (2026-11-03)

20 synthetic menus x 10 dishes from the 720-photo dataset, read by the real stage 1 (3 of 200 true
dishes lost), every dish photo ranked against the extracted items. Chance top-1 = 0.10. English
only, rendered menus, recipe-site photos: good for ordering the deciders, not a real-world number.

| Decider | Params | Top-1 | Top-3 | MRR | Latency |
|---|---|---|---|---|---|
| SigLIP 2 So400m 384, names + descriptions | 1.1B | 0.843 | 0.934 | 0.899 | 2.1 s CPU, about 0.1 s GPU |
| SigLIP So400m 384 (2024) | 1.1B | 0.838 | 0.934 | 0.894 | 2.6 s CPU |
| SigLIP 2 base 256, names | 0.4B | 0.817 | 0.944 | 0.883 | 0.26 s CPU |
| CLIP ViT-B/16 | 0.15B | 0.756 | 0.924 | 0.845 | 0.33 s CPU |
| CLIP ViT-B/32 (the MS2 model) | 0.15B | 0.726 | 0.904 | 0.824 | 0.22 s CPU |
| Qwen3.5-4B judge (log-probabilities) | 4B | 0.701 | 0.853 | 0.796 | 0.27 s GPU |
| d1-2B (choice question) | 2B | 0.579 | 0.822 | 0.722 | 0.27 s GPU |

Decision: SigLIP 2 So400m on the GPU is the stage-0 gate and the stage-2 matcher. Contrastive
matchers beat both question-answering deciders by a wide margin: the task is perception, not
reasoning. SigLIP texts must be lower-cased (Title Case names scored near chance). Reports:
`reports/v2/decision_comparison_*.md`; harness: `src/model-training/eval_decision.py`.

## 13. Fine-tuning the matcher (MS3, 2026-11-07)

Replaces the "fine-tuning comes after this table" note of section 6.3 for the matcher. Stage 1
(Qwen) is not fine-tuned.

| Item | Decision |
|---|---|
| Data | BD-Food33 (33 classes, 1,236 web photos) + CNFOOD-241 (241 classes): 300 train / 15 val photos per class from the official train split, 40 test photos per class from the official val split; BD 70/15/15 per class; the 720 MS2 photos as a test-only regression set. Perceptual-hash dedupe, no test photo in training. `src/finetune-data`, shards on GCS. |
| Model | SigLIP 2 So400m at the scorer's pinned revision; LoRA r=16 on q/k/v/out projections of both towers; learned logit scale and bias |
| Loss | sigmoid loss with several positives per text; batches of 32 dishes x 2 photos from one cuisine (menu-like negatives); 15% BD batches |
| Texts | the serving template, lower case; CNFOOD names in English or Chinese (50/50) |
| Runs | zero-shot baseline, LoRA both towers (main), LoRA text tower (ablation); W&B project `dishmatch-siglip` |
| Compute | Planned: Vertex AI custom job (1 L4). The Vertex GPU quota request was rejected (2026-11-07), so the same container runs locally (RTX 5070 Laptop, 8 GB) or on the project's L4 VM (`run_on_vm.sh`, no registry or bucket needed) |
| Selection | best validation step by mean 10-item menu top-1 (CNFOOD, BD); reported once on test |
| Serving | `SCORER_ADAPTER` merges the adapter at startup; switch only if test menu top-1 beats zero-shot without losing on the MS2 photos; then recalibrate the confidence bands (scale and bias change) |

Status (2026-11-07): data built (`data/finetune/v1`: 68,231 train / 3,753 val / 9,408 test photos,
992 classes, fingerprint `431d037a2704`); 15 tests pass in the two containers; verified on the
laptop GPU: SigLIP 2 base (60 steps) and So400m (20 steps, batch 8) train, evaluate and write
adapters, and the scorer serves an adapter (`/health` names the run, scores change). Not yet done:
GCP setup, upload, Cloud Build image and the three Vertex runs (needs gcloud, the Vertex L4 quota
and a W&B key).
