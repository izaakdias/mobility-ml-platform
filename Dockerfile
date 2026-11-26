# One image for api, simulator, monitor and trainer; the command differs per service.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU-only torch keeps the image ~1.5 GB smaller than the default CUDA wheel.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4"
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve]"
COPY configs ./configs

ENV MOBILITY_ROOT=/app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "mobility.serving.app:factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
