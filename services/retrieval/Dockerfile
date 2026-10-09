# PaperLens retrieval core: builds BM25 + SPECTER2/FAISS indexes, runs evaluation,
# and provides the `paperlens_retrieval` package (search_bm25 / search_specter2).
# CPU-only torch keeps the image small (~2 GB instead of ~8 GB with CUDA).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra cpu --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --extra cpu

ENV PAPERLENS_DATA_DIR=/data \
    PAPERLENS_ARTIFACTS_DIR=/artifacts \
    PAPERLENS_MODEL_DIR=/models \
    PAPERLENS_EXPERIMENTS_DIR=/experiments \
    PAPERLENS_LOG_DIR=/logs

ENTRYPOINT ["python", "-m", "paperlens_retrieval"]
# idempotent: skips indexes already built from the current dataset hash
CMD ["build"]
