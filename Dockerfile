# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# Agri-RAG API image (CPU). Multi-stage: build wheels, then a slim runtime as non-root.
# Build:  docker build -t agri-rag:latest .
# Optional: bake models into the image (bigger image, no download at first start):
#         docker build --build-arg PRELOAD_MODELS=1 -t agri-rag:models .
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY requirements.txt .
# CPU-only torch keeps the image ~2 GB smaller than the default CUDA build.
RUN pip wheel --wheel-dir /wheels --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

FROM python:3.12-slim AS runtime

ARG PRELOAD_MODELS=0
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    APP__LOG_JSON=true \
    PATHS__DATA_DIR=/app/data \
    PATHS__INDEX_DIR=/app/indexes \
    PATHS__UPLOAD_DIR=/app/data/uploads \
    PATHS__LLM_PROVIDERS_FILE=/app/config/llm_providers.yaml

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl postgresql-client \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app && useradd --system --gid app --home /app app

WORKDIR /app
COPY --from=builder /wheels /wheels
RUN pip install --no-index --find-links=/wheels /wheels/* && rm -rf /wheels

COPY --chown=app:app app ./app
COPY --chown=app:app migrations ./migrations
COPY --chown=app:app config ./config
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app alembic.ini pyproject.toml ./
COPY --chown=app:app docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh && mkdir -p /app/data /app/indexes /app/.cache && chown -R app:app /app

USER app
RUN if [ "$PRELOAD_MODELS" = "1" ]; then \
      python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-m3'); CrossEncoder('BAAI/bge-reranker-v2-m3')"; \
    fi

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS http://localhost:8000/api/v1/health || exit 1
ENTRYPOINT ["/entrypoint.sh"]
CMD ["api"]
