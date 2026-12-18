# CPU-compatible Docker image for the Explainable Chest X-Ray FastAPI + Grad-CAM service.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/artifacts/checkpoints/resnet50/best.pt \
    DEVICE=cpu

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch wheels so the container runs cleanly on Linux without CUDA/MPS.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY configs/ ./configs/
COPY models/ ./models/
COPY src/ ./src/
COPY api/ ./api/
COPY cxr/ ./cxr/

RUN mkdir -p /app/artifacts && useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD curl -fs http://localhost:8000/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
