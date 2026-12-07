# model-server (the two model containers)

The app's two model services. In production they run as Cloud Run services
(`src/deployment/cloudrun/deploy_scorer.sh`, `deploy_reader.sh`); this folder also lets a machine
with an NVIDIA GPU run them with Docker Compose for development.

| Service | Port (local) | Model | API |
|---|---|---|---|
| `scorer` | 127.0.0.1:8003 | `models/scorer/<model_id>/` from the bucket: SigLIP 2 So400m with the fine-tuned LoRA merged in (`SCORER_MODEL_DIR`) | `POST /v1/score` `{image_b64, texts}` → `{cosine, p_match, p_choice, scale, bias, timing_ms}`; `GET /health` names the model |
| `vllm` | 127.0.0.1:8001 | `Qwen/Qwen3.5-9B` (pinned commit), FP8, served as `qwen3.5-9b` | OpenAI-compatible: `/v1/chat/completions` with `response_format` JSON schema, `/v1/models`, `/health` |
| `d1-server` (profile `experiments`) | 127.0.0.1:8002 | `LiquidAI/d1-2B` | `POST /v1/ask`; only for the comparison harness |

All require `Authorization: Bearer <MODEL_API_KEY>` (`.env` here, same value as the app's `.env`;
on Cloud Run the secret `model-api-key`). The scorer is deliberately generic: the app backend
composes the texts (gate prompts, menu items), so the matching logic stays testable without a GPU.

## The scorer's model folder

The scorer loads one finished folder and downloads nothing (`scorer/server.py`): `config.json`,
`model.safetensors` (float16, LoRA merged, trained scale and bias inside), the processor files and
`model_card.json`. The pipeline's export step writes such folders to `models/scorer/<model_id>/`
in the bucket (STORAGE.md). At startup the scorer checks that the scale and bias in the weights
match `model_card.json` and refuses to serve otherwise.

```bash
# local GPU machine
gcloud storage rsync -r gs://ac215-513523-dishmatch/models/scorer/all-vertex-v3-lora ../../data/models/scorer/all-vertex-v3-lora
cp .env.example .env            # set MODEL_API_KEY, SCORER_MODEL_ID
docker network create dishmatch  # once
docker compose up -d --build     # first start downloads about 19 GB of Qwen weights into the hf_cache volume
docker compose logs -f
curl -s localhost:8001/health; curl -s localhost:8003/health
```

Sizing for one L4 (24 GB) shared by both: vLLM takes 80% of the GPU memory
(`VLLM_GPU_MEMORY_UTILIZATION`), the scorer about 2.5 GB. On Cloud Run each service has its own GPU.
