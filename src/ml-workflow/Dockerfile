# Compiles and submits the Vertex AI pipeline (src/ml-workflow/pipeline.py). Nothing runs locally
# except the submission; every step executes on Vertex AI.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV PYTHONUNBUFFERED=1 UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"
WORKDIR /app/ml-workflow
COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --no-dev
COPY pipeline.py run_pipeline.py trigger.py thresholds.json ./
ENTRYPOINT ["python", "run_pipeline.py"]
