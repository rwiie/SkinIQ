# SkinIQ web app (FastAPI + the React UI) for Hugging Face Spaces, Render or any Docker host.
#   docker build -t skiniq . && docker run -p 8000:8000 -e OPENWEATHER_API_KEY=... skiniq

# 1. Build the React UI (web/ -> web/dist)
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# 2. Export the skin-concern model from PyTorch to ONNX (only this stage has PyTorch)
FROM python:3.12-slim AS model
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.4" "torchvision>=0.19" "timm>=1.0" "onnx>=1.16" "onnxruntime>=1.18" numpy pillow requests
COPY skiniq/ skiniq/
COPY tools/export_onnx.py tools/
# Downloads model.pt (checked against its SHA-256), exports it and checks the export matches PyTorch
RUN python tools/export_onnx.py

# 3. The server: ONNX Runtime only, no PyTorch or pandas, which keeps it to a few hundred MB
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MALLOC_ARENA_MAX=2
WORKDIR /srv
COPY requirements-server.txt .
RUN pip install -r requirements-server.txt
COPY . .
COPY --from=web /web/dist web/dist
# the browser's 11 MB ONNX Runtime engine, pre-gzipped (about 2 MB) for /static/facedetect/*.wasm
RUN gzip -9 -k api/static/facedetect/*.wasm
COPY --from=model /srv/models/skin_concerns/model.onnx /srv/models/skin_concerns/model.onnx.json models/skin_concerns/
# The photo-check models (face parts, hands), checked against their SHA-256
RUN python -c "from skiniq.vision import face_models; [face_models.model_path(n) for n in face_models.MODELS]"
EXPOSE 8000
# Hugging Face Spaces uses app_port (8000, see the Space's README); Render sets PORT
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
