# model-server (GPU VM only)

Two containers on one NVIDIA L4, both bound to the VM's loopback and joined to the Docker
network `dishmatch`:

| Service | Port on the VM | Model | API |
|---|---|---|---|
| `vllm` | 127.0.0.1:8001 | `Qwen/Qwen3.5-4B` (pinned commit), served as `qwen3.5-4b` | OpenAI-compatible: `/v1/chat/completions` with `response_format` JSON schema, `/v1/models`, `/health` |
| `scorer` | 127.0.0.1:8003 | `google/siglip2-so400m-patch16-384` (pinned commit), fp16 | `POST /v1/score` `{image_b64, texts}` → `{cosine, p_match, p_choice, scale, bias, timing_ms}`; `GET /health` |
| `d1-server` (profile `experiments`) | 127.0.0.1:8002 | `LiquidAI/d1-2B` | `POST /v1/ask`; only for the comparison harness |

All require `Authorization: Bearer <MODEL_API_KEY>` (set in `.env`, same value as the app `.env`).
The scorer is deliberately generic: the app backend composes the texts (gate prompts, menu
items), so the matching logic stays testable without a GPU.

```bash
cp .env.example .env            # set MODEL_API_KEY
docker network create dishmatch  # once
docker compose up -d --build     # first start downloads about 12 GB of weights into the hf_cache volume
docker compose logs -f           # watch the download / startup
curl -s localhost:8001/health; curl -s localhost:8003/health
```

Sizing for the L4 (24 GB): vLLM takes 75% of the GPU memory (`VLLM_GPU_MEMORY_UTILIZATION`),
the scorer about 2.5 GB. Lower the utilization if the scorer fails to allocate.

From a laptop, reach both through the SSH tunnel (`make tunnel` at the repo root) and check them
with `python src/deployment/probe_models.py`.
