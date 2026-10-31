# Build context is ./src so the shared dishmatch-core package can be copied in.
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# PaddleOCR / OpenCV runtime libs, Tesseract fallback, fonts for the synthetic menus.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libglib2.0-0 libgl1 libsm6 libxext6 libxrender1 \
        tesseract-ocr tesseract-ocr-eng fonts-dejavu-core fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/data-processor

COPY dishmatch-core /app/dishmatch-core
COPY data-processor/pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --no-dev

COPY data-processor/ ./

CMD ["python", "process.py"]
