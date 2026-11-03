# model-server (GPU VM only)

Two containers on one NVIDIA L4, both bound to the VM's loopback and joined to the Docker
network `dishmatch`:

| Service | Port on the VM | Model | API |
|---|---|---|---|
| `vllm` | 127.0.0.1:8001 | `Qwen/Qwen3.5-4B` (pinned commit), served as `qwen3.5-4b` | OpenAI-compatible: `/v1/chat/completions` with `response_format` JSON schema, `/v1/models`, `/health` |
| `d1-server` | 127.0.0.1:8002 | `LiquidAI/d1-2B` (pinned commit) | `POST /v1/ask` `{state, questions, image_b64, set_size}` → `{answers, usage, timing_ms}`; `GET /health` |

Both require `Authorization: Bearer <MODEL_API_KEY>` (set in `.env`, same value as the app's `.env`).
`d1-server` is deliberately generic: the app backend decides which questions to ask, so the
decision logic stays testable without a GPU.

```bash
cp .env.example .env            # set MODEL_API_KEY
docker network create dishmatch  # once
docker compose up -d --build     # first start downloads about 12 GB of weights into the hf_cache volume
docker compose logs -f           # watch the download / startup
curl -s localhost:8001/health; curl -s localhost:8002/health
```

Sizing for the L4 (24 GB): vLLM takes 60% of the GPU memory (`VLLM_GPU_MEMORY_UTILIZATION`),
`d1-server` about 4 GB. Lower the utilization if `d1-server` fails to allocate.

From a laptop, reach both through the SSH tunnel (`make tunnel` at the repo root) and check them
with `python src/deployment/probe_models.py`.
