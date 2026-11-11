# Serverless deployment on Cloud Run: verification transcript (MS3)

Recorded on 2026-11-11 against the deployed services (project `ac215-513523`, region `us-central1`).
How to redeploy and what is monitored: [src/deployment/README.md](../../src/deployment/README.md).

| Service | Revision | Public | Notes |
|---|---|---|---|
| `dishmatch` | `dishmatch-00002-mnr` | yes, https://dishmatch-155769169649.us-central1.run.app | web (nginx + frontend) and api containers in one instance, 0–3 instances |
| `dishmatch-scorer` | `dishmatch-scorer-00002-wmh` | no (api's service account only) | SigLIP 2 + the fine-tuned LoRA from `gs://ac215-513523-dishmatch/models/scorer/all-vertex-v3-lora/`; on 8 vCPU until the project has Cloud Run L4 quota |
| `dishmatch-reader` | not deployed | – | needs the L4 quota `NvidiaL4GpuAllocNoZonalRedundancyPerProjectRegion`; weights are staged in `models/reader/qwen3.5-9b/c2022362…/` (18.0 GiB) |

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

Console: https://console.cloud.google.com/monitoring/alerting?project=ac215-513523

## What is left

- **Cloud Run GPU quota.** Request `NvidiaL4GpuAllocNoZonalRedundancyPerProjectRegion` = 2 for
  `us-central1` (IAM & Admin → Quotas and system limits, service *Cloud Run Admin API*). Then
  `make cloudrun-reader` and `make cloudrun-scorer` (GPU) and `make cloudrun-smoke` runs the full match.
- The former GPU VM, its disk, snapshots, static IP, schedule and firewall rule are deleted; the
  project has no Compute Engine resources.
