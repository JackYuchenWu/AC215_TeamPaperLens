# PaperLens API: FastAPI over the retrieval core (implements docs/api_contract.md).
# Build context is ./services because the API depends on ../retrieval as a uv path dependency:
#   docker build -f services/api/Dockerfile services
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.24 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app/api

# dependency layer (torch, faiss, fastapi, ...): cached unless a pyproject or uv.lock changes
COPY retrieval/pyproject.toml /app/retrieval/pyproject.toml
COPY api/pyproject.toml api/uv.lock ./
RUN uv sync --frozen --no-dev --extra cpu --no-install-project --no-install-package paperlens-retrieval

# our code: the retrieval core + the API
COPY retrieval/src /app/retrieval/src
COPY api/src ./src
RUN uv sync --frozen --no-dev --extra cpu

ENV PAPERLENS_DATA_DIR=/data \
    PAPERLENS_ARTIFACTS_DIR=/artifacts \
    PAPERLENS_MODEL_DIR=/models \
    PAPERLENS_LOG_DIR=/logs \
    PAPERLENS_DEVICE=cpu

EXPOSE 8000
# one worker: the indexes and the search store live in this process's memory
CMD ["uvicorn", "paperlens_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
