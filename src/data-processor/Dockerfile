# data-processor: raw OpenAlex pages -> versioned corpus -> BM25 index + SPECTER2 vectors -> ChromaDB.
# Build context is ./src because it depends on ../data-collector (uv path dependency):
#   docker build -f src/data-processor/Dockerfile src
# CPU-only torch keeps the image small; encode on a GPU locally and share artifacts/ to save ~14 min.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.24 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app/data-processor

# dependency layer (torch, transformers, chromadb-client, ...): cached unless a pyproject or uv.lock changes
COPY data-collector/pyproject.toml /app/data-collector/pyproject.toml
COPY data-processor/pyproject.toml data-processor/uv.lock ./
RUN uv sync --frozen --no-dev --extra cpu --no-install-project --no-install-package paperlens-data

COPY data-collector/src /app/data-collector/src
COPY data-processor/src ./src
RUN uv sync --frozen --no-dev --extra cpu

ENV PAPERLENS_DATA_DIR=/data \
    PAPERLENS_ARTIFACTS_DIR=/artifacts \
    PAPERLENS_MODEL_DIR=/models \
    PAPERLENS_LOG_DIR=/logs \
    PAPERLENS_VECTOR_STORE=chroma

ENTRYPOINT ["python", "-m", "paperlens_processor"]
# idempotent: preprocess, index and load-vectors each skip outputs that match their manifests
CMD ["all"]
