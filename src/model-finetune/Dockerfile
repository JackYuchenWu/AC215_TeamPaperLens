# SigLIP 2 LoRA fine-tuning. The same image runs as a Vertex AI custom job, on the GPU VM and
# locally (docker compose -f docker-compose.pipeline.yml --profile finetune run model-finetune).
# Build context is ./src so the shared dishmatch-core package can be copied in.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    # Vertex AI mounts the host's NVIDIA driver at /usr/local/nvidia and expects the image to look
    # there (NVIDIA's CUDA base images do; this slim image must say so, or torch finds no GPU)
    LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib \
    PATH="/opt/venv/bin:/usr/local/nvidia/bin:$PATH"

WORKDIR /app/model-finetune

COPY dishmatch-core /app/dishmatch-core
COPY model-finetune/pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync

COPY model-finetune/ ./

# Recorded in the model card so every adapter can be traced to the code that trained it.
ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA}

ENTRYPOINT ["python", "-m", "finetune.train"]
