# api-service: FastAPI over the retrieval library (implements docs/api_contract.md); SPECTER2 vectors in ChromaDB.
# Build context is ./src because it depends on ../data-processor and ../data-collector (uv path dependencies):
#   docker build -f src/api-service/Dockerfile src
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.24 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app/api-service

# dependency layer (torch, fastapi, chromadb-client, ...): cached unless a pyproject or uv.lock changes
COPY data-collector/pyproject.toml /app/data-collector/pyproject.toml
COPY data-processor/pyproject.toml /app/data-processor/pyproject.toml
COPY api-service/pyproject.toml api-service/uv.lock ./
RUN uv sync --frozen --no-dev --extra cpu --no-install-project \
        --no-install-package paperlens-data --no-install-package paperlens-data-processor

# our code: the retrieval library + the API
COPY data-collector/src /app/data-collector/src
COPY data-processor/src /app/data-processor/src
COPY api-service/src ./src
RUN uv sync --frozen --no-dev --extra cpu

ENV PAPERLENS_DATA_DIR=/data \
    PAPERLENS_ARTIFACTS_DIR=/artifacts \
    PAPERLENS_MODEL_DIR=/models \
    PAPERLENS_LOG_DIR=/logs \
    PAPERLENS_DEVICE=cpu \
    PAPERLENS_VECTOR_STORE=chroma

EXPOSE 8000
# one worker: BM25, the query encoder and the search store live in this process's memory
CMD ["uvicorn", "paperlens_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
