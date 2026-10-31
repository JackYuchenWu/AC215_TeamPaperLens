# Build context is ./src so the shared dishmatch-core package can be copied in.
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# PaddleOCR / OpenCV runtime libs + Tesseract fallback.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libglib2.0-0 libgl1 libsm6 libxext6 libxrender1 \
        tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/api-service

COPY dishmatch-core /app/dishmatch-core
COPY api-service/pyproject.toml ./
# dev group (pytest, httpx) is included so `make test` can run inside this image.
RUN --mount=type=cache,target=/root/.cache/uv uv sync

COPY api-service/ ./

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
