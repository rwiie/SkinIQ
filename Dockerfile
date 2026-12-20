# SkinIQ web app (FastAPI + the React UI) for Render, or any Docker host.
#   docker build -t skiniq . && docker run -p 8000:8000 -e OPENWEATHER_API_KEY=... skiniq

# 1. Build the React UI (web/ -> web/dist)
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# 2. The Python server, which also serves web/dist
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MALLOC_ARENA_MAX=2
WORKDIR /srv
COPY requirements-server.txt .
# CPU-only PyTorch: the server has no GPU, and the CUDA build is several GB larger
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-server.txt
COPY . .
COPY --from=web /web/dist web/dist
# Download the skin-concern model and the photo-check models now (checked against their SHA-256),
# so the first visitor does not wait for them and a restart does not download them again
RUN python -c "from skiniq.vision.weights import ensure_model; from skiniq.vision import face_models; ensure_model(); [face_models.model_path(n) for n in face_models.MODELS]"
EXPOSE 8000
# Render sets PORT; elsewhere it defaults to 8000
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
