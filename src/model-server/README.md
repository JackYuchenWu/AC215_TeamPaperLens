# model-server

The two GPU model services. In production they run on Cloud Run (see `src/deployment`).

| Service | Model | Endpoint |
|---|---|---|
| `scorer` | SigLIP 2 with the fine-tuned LoRA | `POST /v1/score` |
| `vllm` | Qwen 3.5 9B, the menu reader | OpenAI-compatible `/v1/chat/completions` |

Run on a local NVIDIA GPU: `cp .env.example .env` (set `MODEL_API_KEY`), then `docker compose up -d --build`.
Test: `cd src/model-server/scorer && uv run pytest --cov`
