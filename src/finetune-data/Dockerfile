# Build context is ./src so the shared dishmatch-core package can be copied in.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app/finetune-data

COPY dishmatch-core /app/dishmatch-core
COPY finetune-data/pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync

COPY finetune-data/ ./

CMD ["python", "-m", "finetune_data.prepare"]
