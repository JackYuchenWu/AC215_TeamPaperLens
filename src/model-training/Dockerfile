# model-training: offline evaluation of the retrieval models (baseline_v1, bias_v1, content_v1).
# Build context is ./src because it depends on ../data-processor and ../data-collector (uv path dependencies):
#   docker build -f src/model-training/Dockerfile src
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.24 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app/model-training

COPY data-collector/pyproject.toml /app/data-collector/pyproject.toml
COPY data-processor/pyproject.toml /app/data-processor/pyproject.toml
COPY model-training/pyproject.toml model-training/uv.lock ./
RUN uv sync --frozen --no-dev --extra cpu --no-install-project \
        --no-install-package paperlens-data --no-install-package paperlens-data-processor

COPY data-collector/src /app/data-collector/src
COPY data-processor/src /app/data-processor/src
COPY model-training/src ./src
RUN uv sync --frozen --no-dev --extra cpu

ENV PAPERLENS_DATA_DIR=/data \
    PAPERLENS_ARTIFACTS_DIR=/artifacts \
    PAPERLENS_MODEL_DIR=/models \
    PAPERLENS_EXPERIMENTS_DIR=/experiments \
    PAPERLENS_LOG_DIR=/logs \
    PAPERLENS_VECTOR_STORE=chroma

ENTRYPOINT ["python", "-m", "paperlens_eval"]
CMD ["evaluate"]
