# Build context is ./src so the shared dishmatch-core package can be copied in.
# Thin image: no torch, no OCR. (Milestone M4 adds a LITE=1 build argument for local engines.)
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app/api-service

COPY dishmatch-core /app/dishmatch-core
COPY api-service/pyproject.toml ./
# dev group (pytest, httpx) is included so `make test` can run inside this image.
RUN --mount=type=cache,target=/root/.cache/uv uv sync

COPY api-service/ ./

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

# access lines come from the app's own request log (structured JSON on Cloud Run), not uvicorn
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
