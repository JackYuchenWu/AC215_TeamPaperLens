# data-collector: OpenAlex -> data/raw/<version>/ (resumable, idempotent)
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.24 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# dependency layer first (cached unless pyproject/uv.lock change)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

# mounted volumes; OPENALEX_API_KEY (required for a fresh pull) and OPENALEX_MAILTO come from .env
ENV PAPERLENS_DATA_DIR=/data \
    PAPERLENS_LOG_DIR=/logs

ENTRYPOINT ["python", "-m", "paperlens_data"]
# skips the download if data/raw/<version> is already complete
CMD ["ingest"]
