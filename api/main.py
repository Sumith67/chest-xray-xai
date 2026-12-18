"""FastAPI inference and Grad-CAM explainability service.

Endpoints:
    GET  /                Interactive web UI
    GET  /health          Liveness + model load status
    GET  /model/info      Architecture, labels, thresholds, checkpoint, dataset & config
    GET  /model           Alias for /model/info
    POST /predict         Uploaded X-ray -> all 14 class scores, thresholds, positive flags
    POST /explain         Uploaded X-ray + target disease -> predictions + Grad-CAM base64 PNG
    POST /explain/image   Uploaded X-ray + target disease -> raw image/png Grad-CAM overlay
"""
from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from api.inference import InferenceService
from api.schemas import ExplainResponse, HealthResponse, ModelInfoResponse, PredictResponse
from src.data.preprocessing import DISCLAIMER

log = logging.getLogger("cxr.api")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024
ALLOWED_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/bmp",
    "image/tiff",
    "application/octet-stream",
}
DEFAULT_MODEL_PATH = "artifacts/checkpoints/resnet50/best.pt"
_INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)
    app.state.predictor = None
    app.state.model_error = None
    try:
        app.state.predictor = InferenceService(path, device=os.getenv("DEVICE") or None)
        log.info("Loaded %s from %s", app.state.predictor.arch, path)
    except Exception as exc:
        app.state.model_error = f"{type(exc).__name__}: {exc}"
        log.error("Could not load model from %s: %s", path, exc)
    app.state.lock = asyncio.Lock()
    yield


app = FastAPI(
    title="Explainable Chest X-Ray Classifier",
    description=f"Multi-label NIH ChestX-ray14 classifier with Grad-CAM. {DISCLAIMER}",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Explained-Label", "X-Probability"],
)


def _predictor(request: Request) -> InferenceService:
    p = request.app.state.predictor
    if p is None:
        raise HTTPException(503, f"Model not loaded: {request.app.state.model_error}")
    return p


async def _read_image(file: UploadFile) -> bytes:
    if file.content_type and file.content_type.lower() not in ALLOWED_TYPES:
        raise HTTPException(415, f"Unsupported content type '{file.content_type}'")
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File larger than {MAX_UPLOAD_BYTES // 2**20} MB")
    return data


def _run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(_INDEX_HTML)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> dict:
    loaded = request.app.state.predictor is not None
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "error": request.app.state.model_error,
    }


@app.get("/model/info", response_model=ModelInfoResponse)
@app.get("/model", response_model=ModelInfoResponse)
def model_info(request: Request) -> dict:
    return _predictor(request).info()


@app.post("/predict", response_model=PredictResponse)
async def predict(request: Request, file: Annotated[UploadFile, File(...)]) -> dict:
    predictor = _predictor(request)
    data = await _read_image(file)
    return await asyncio.to_thread(_run, predictor.predict, data)


@app.post("/explain", response_model=ExplainResponse)
async def explain(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    label: Annotated[str | None, Query(description="Single disease class to explain")] = None,
    labels: Annotated[list[str] | None, Query(description="One or more classes to explain")] = None,
    top_k: Annotated[int, Query(ge=1, le=14)] = 3,
    alpha: Annotated[float, Query(ge=0.0, le=1.0)] = 0.4,
) -> dict:
    predictor = _predictor(request)
    data = await _read_image(file)
    target_labels = list(labels) if labels else ([label] if label else None)
    async with request.app.state.lock:
        return await asyncio.to_thread(_run, predictor.explain, data, target_labels, top_k, alpha)


@app.post(
    "/explain/image",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
async def explain_image(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    label: Annotated[str | None, Query(description="Class to explain (default: top-1)")] = None,
    alpha: Annotated[float, Query(ge=0.0, le=1.0)] = 0.4,
) -> Response:
    predictor = _predictor(request)
    data = await _read_image(file)
    async with request.app.state.lock:
        png, lbl, prob = await asyncio.to_thread(_run, predictor.explain_png, data, label, alpha)
    return Response(
        png,
        media_type="image/png",
        headers={"X-Explained-Label": lbl, "X-Probability": f"{prob:.4f}"},
    )
