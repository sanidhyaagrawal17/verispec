# Stage 1: Build React/Vite frontend bundle
FROM node:22-alpine AS frontend-builder

WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Production Python 3.12 runtime serving FastAPI + built SPA
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VERISPEC_MOCK_LLM=true \
    VERISPEC_LLM_MODEL=verispec-gemma4:e4b \
    VERISPEC_DB_PATH=/app/data/verispec_audit.db \
    VERISPEC_RESULTS_DIR=/app/results \
    VERISPEC_STATIC_DIR=/app/frontend/dist

WORKDIR /app

# Create unprivileged runtime user
RUN groupadd --system --gid 10001 verispec \
    && useradd --system --uid 10001 --gid verispec --create-home verispec

COPY pyproject.toml ./
COPY src/ ./src/
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

RUN pip install --no-cache-dir . \
    && mkdir -p /app/data /app/results \
    && chown -R verispec:verispec /app

USER verispec

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()"

CMD ["uvicorn", "verispec.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
