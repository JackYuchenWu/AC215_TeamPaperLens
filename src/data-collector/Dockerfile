# Build context is ./src so the shared dishmatch-core package can be copied in.
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app/data-collector

# Dependencies first (cached layer), then the service code.
COPY dishmatch-core /app/dishmatch-core
COPY data-collector/pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --no-dev

COPY data-collector/ ./

CMD ["python", "collect.py"]
