# Serverless deployment on Cloud Run: verification transcript (MS3)

Recorded on 2026-11-11 against the deployed services (project `ac215-513523`, region `us-central1`).
How to redeploy and what is monitored: [src/deployment/README.md](../../src/deployment/README.md).

| Service | Region | Public | Notes |
|---|---|---|---|
| `dishmatch` | us-central1 | yes, https://dishmatch-155769169649.us-central1.run.app | web (nginx + frontend) and api containers in one instance, 0–3 instances |
| `dishmatch-scorer` | us-east4, 1× L4 | no (api's service account only) | SigLIP 2 + the fine-tuned LoRA from `gs://ac215-513523-dishmatch/models/scorer/all-vertex-v3-lora/` |
| `dishmatch-reader` | us-east4, 1× L4 | no (api's service account only) | vLLM 0.33, Qwen3.5-9B FP8, weights streamed from `models/reader/qwen3.5-9b/c2022362…/` (18.0 GiB) with the Run:ai loader |

Cloud Run L4 quota: refused in us-central1, granted (2 GPUs) in us-east4 and europe-west1 on
2026-11-11, which is why the model services run in us-east4 while the app and the bucket stay in
us-central1. Before the grant the scorer ran on 8 vCPU (about 5 s per match); the transcript
below was recorded in that state and the full match on the GPUs follows at the end.

## The scorer serves the fine-tuned model

`GET /health` of the scorer (called with an identity token): the model id, its training source
and the trained scale and bias, which the scorer verified against `model_card.json` at startup.
Copying the folder from the bucket mount and loading it took 5.1 s.

```json
{"ready": true, "model_id": "all-vertex-v3-lora", "model_dir": "/gcs/models/scorer/all-vertex-v3-lora",
 "base_model": "google/siglip2-so400m-patch16-384", "base_revision": "dd658faac399427308559e2c3ac1e99cbe43845d",
 "lora": {"target": "both", "r": 16, "alpha": 32, "dropout": 0.05},
 "source": "gs://ac215-513523-dishmatch/finetune-runs/all-vertex-v3/model/lora",
 "data": "431d037a270482bc71a7d7ef414a186d40e73c9b0460ce813580bf7351ec7322",
 "device": "cpu", "scale": 109.43299865722656, "bias": -15.9296875, "load_s": 5.1}
```

## The public API

```
$ curl -s https://dishmatch-asdihlneja-uc.a.run.app/health
{"status":"degraded","mode":"remote","stages":{"gate":true,"read":false,"decide":true,"explain":false},
 "models":{"reader":{"ready":false,"state":"down","model":"qwen3.5-9b"},
           "scorer":{"ready":true,"state":"ready","model":"all-vertex-v3-lora"}}}
```

`degraded` because the reader is not deployed; the scorer stages (`gate`, `decide`) are up.

```
$ curl -s https://dishmatch-asdihlneja-uc.a.run.app/api/version
{"api":"0.3.0", "scorer_model":"all-vertex-v3-lora", "models":{"reader":{"model":"qwen3.5-9b"},
 "scorer":{"model_id":"all-vertex-v3-lora", ...}}, "thresholds":{...}, "limits":{...}, ...}
```

The fine-tuned model's predictions through the public API (`/api/match/text`: the dish photo
against typed names; the api calls the private scorer with an identity token):

```
$ curl -s -F dish_image=@reports/ms2/sample/dish_photo.jpg \
       -F "dish_names=Ginger Chicken and Broccoli, Mapo Tofu, Beef Noodle Soup" -F top_k=3 \
       https://dishmatch-asdihlneja-uc.a.run.app/api/match/text
request_id: r_e9fba9b6 | scorer_model: all-vertex-v3-lora | timings_ms: {'decide': 11999, 'total': 11999}
  1. 'Ginger Chicken and Broccoli' p_match=0.992 p_choice=1.000
  2. 'Mapo Tofu'                   p_match=0.000 p_choice=0.000
  3. 'Beef Noodle Soup'            p_match=0.000 p_choice=0.000
HTTP 200 in 12.3s      (first call: the scorer instance started from zero)
HTTP 200 in 5.0s       (warm, CPU)
HTTP 200 in 5.0s
```

`GET /docs` serves the interactive documentation (OpenAPI 0.3.0 with `/`, `/api/match`,
`/api/match/text`, `/api/menu/parse`, `/api/version`, `/health`); `GET /` serves the frontend.

The end-to-end smoke test (`make cloudrun-smoke`) passes its health and version steps and fails
at the match step as expected while there is no reader, with the documented error body:

```
== match (dish + 1 menu, explain)
ERROR {'error': 'menu reader unavailable: APIConnectionError', 'detail': {'model': 'qwen3.5-9b'}, 'request_id': 'r_ccaeeaec'}
```

## Monitoring

Structured request lines in Cloud Logging (`make cloudrun-logs`), one per request, with the same
request id the response carried:

```
TIMESTAMP                 EVENT    REQUEST_ID  METHOD  PATH             STATUS  LATENCY_MS
2026-11-11T03:16:34.529Z  request  r_b1170954  GET     /api/version     200     1
2026-11-11T03:16:34.012Z  request  r_c502e49f  GET     /openapi.json    200     42.6
2026-11-11T03:16:33.812Z  request  r_b8f9c100  GET     /docs            200     0.5
2026-11-11T03:16:33.562Z  request  r_bbd9cc4c  POST    /api/match/text  200     4751.3
2026-11-11T03:16:28.627Z  request  r_2c87ed72  POST    /api/match/text  200     4790.7
2026-11-11T03:16:05.305Z  request  r_e9fba9b6  POST    /api/match/text  200     12031.2
```

Created by `ALERT_EMAIL=... make cloudrun-alerts`:

| Resource | Name |
|---|---|
| Notification channel (e-mail) | `projects/ac215-513523/notificationChannels/1830706540483198647` |
| Uptime check, `GET /api/version` every 5 min | `dishmatch app` |
| Alert policy | `dishmatch: server errors on Cloud Run` (more than 5 responses with 5xx in 5 min) |
| Alert policy | `dishmatch: slow matches` (p95 latency over 60 s for 10 min) |
| Alert policy | `dishmatch: app unreachable` (uptime check failing for 10 min) |
| Dashboard | `dishmatch (Cloud Run)`: requests and 5xx per minute, p95 latency, running instances per service, the uptime check |

Console: https://console.cloud.google.com/monitoring/alerting?project=ac215-513523 and
https://console.cloud.google.com/monitoring/dashboards/builder/3a597b0b-cbfa-43c5-9caf-1274c7c873a7?project=ac215-513523

## The full match on the GPUs

After the L4 grant (scorer and reader in us-east4), `/health` on the public URL:

```
{"status":"ok","mode":"remote","stages":{"gate":true,"read":true,"decide":true,"explain":true},
 "models":{"reader":{"ready":true,"state":"ready","model":"qwen3.5-9b"},
           "scorer":{"ready":true,"state":"ready","model":"all-vertex-v3-lora"}}}
```

A full match, dish photo plus menu photo with the explanation, against the public URL:

```
$ curl -s -F dish_image=@reports/ms2/sample/dish_photo.jpg -F menu_images=@reports/ms2/sample/menu_photo.png \
       -F top_k=3 -F explain=true https://dishmatch-asdihlneja-uc.a.run.app/api/match
request_id: r_f2788d9f
items read: [10] | lang: en | cuisine: Chinese
  1. 'Ginger Chicken and Broccoli'              p_match=0.995 p_choice=1.000
  2. 'Chinese Fivespice Noodles with Broccoli'  p_match=0.011 p_choice=0.000
  3. 'Asian Lettuce Wraps'                      p_match=0.000 p_choice=0.000
decision: m0-02 confidence=1.000 high
reason: The photo shows chicken pieces and broccoli in a light sauce, matching the description of Ginger Chicken and Broccoli ...
timings_ms: {'preprocess': 75, 'gate': 17805, 'read': 18498, 'decide': 111, 'explain': 1609, 'total': 38101}
HTTP 200 in 38.3s        (the scorer was still finishing its cold start during the gate)

$ ... the same request again
timings_ms: {'preprocess': 138, 'gate': 238, 'read': 15829, 'decide': 96, 'explain': 0, 'total': 16302}
HTTP 200 in 16.6s        (both services warm: the scorer stages take 0.3 s; reading a menu takes 16 s)
```

The call before these two, made while the scorer's single instance was still starting, failed
with `{"error": "scorer returned 429", "detail": {"body": "Rate exceeded."}}`: Cloud Run sheds
requests queued at a starting instance. The api now retries the scorer with backoff within its
decide timeout (`api/clients/scorer.py`), so a match waits for the cold start instead of failing.

## What is left

- **Cold starts.** The reader takes about 11 minutes from zero: 45 s container start, 5 min 40 s
  of weight streaming, then about 3.5 min of CUDA graph capture and compilation. A copy of the
  weights in a us-east4 bucket changed nothing (5 min 39 s versus 5 min 42 s cross-region): vLLM's
  streamer spends five minutes on the shard with hundreds of small tensors, so the limit is
  per-tensor request latency, not bandwidth. The bucket-mount variant with Cloud Run's file cache
  fails to mount (the `cache-dir` option), so the copy was deleted again. For a demo or grading
  window, `MIN_INSTANCES=1 make cloudrun-reader` keeps an instance warm (about $0.70 per hour);
  set it back to 0 afterwards.
- The former GPU VM, its disk, snapshots, static IP, schedule and firewall rule are deleted; the
  project has no Compute Engine resources. The CPU-only scorer that served in us-central1 before
  the GPU grant is deleted too.
