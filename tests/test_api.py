"""Automated tests for FastAPI endpoints (/health, /model/info, /predict, /explain)."""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from models import build_model
from src.data.preprocessing import LABELS, NUM_CLASSES
from src.utils.checkpoint import save_checkpoint


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch):
    model = build_model("custom_cnn", num_classes=NUM_CLASSES, pretrained=False)
    ckpt = tmp_path / "best.pt"
    save_checkpoint(
        ckpt,
        model,
        arch="custom_cnn",
        labels=LABELS,
        image_size=128,
        clahe=True,
        dropout=0.3,
        thresholds=[0.5] * NUM_CLASSES,
        dataset_name="NIH ChestX-ray14 (unit test)",
        config={"arch": "custom_cnn", "image_size": 128},
    )
    monkeypatch.setenv("MODEL_PATH", str(ckpt))
    from api.main import app

    with TestClient(app) as client:
        yield client


@pytest.fixture()
def sample_png_bytes() -> bytes:
    img = np.random.randint(20, 230, size=(128, 128), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health_and_model_info(api_client: TestClient):
    h = api_client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["model_loaded"] is True

    info = api_client.get("/model/info")
    assert info.status_code == 200
    body = info.json()
    assert body["arch"] == "custom_cnn"
    assert body["num_classes"] == NUM_CLASSES
    assert body["labels"] == LABELS


def test_predict_valid_image(api_client: TestClient, sample_png_bytes: bytes):
    r = api_client.post("/predict", files={"file": ("xray.png", sample_png_bytes, "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["predictions"]) == NUM_CLASSES
    assert set(body["probabilities"].keys()) == set(LABELS)
    for item in body["predictions"]:
        assert 0.0 <= item["confidence"] <= 1.0
        assert isinstance(item["predicted_positive"], bool)


def test_explain_endpoint(api_client: TestClient, sample_png_bytes: bytes):
    r = api_client.post(
        "/explain",
        params={"label": "Cardiomegaly"},
        files={"file": ("xray.png", sample_png_bytes, "image/png")},
    )
    assert r.status_code == 200, r.text
    exps = r.json()["explanations"]
    assert len(exps) == 1
    assert exps[0]["label"] == "Cardiomegaly"
    raw = base64.b64decode(exps[0]["heatmap_png_base64"])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.shape[2] == 3


def test_invalid_file_handling(api_client: TestClient, sample_png_bytes: bytes):
    bad_type = api_client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert bad_type.status_code == 415

    corrupt = api_client.post("/predict", files={"file": ("bad.png", b"not-an-image", "image/png")})
    assert corrupt.status_code == 422

    bad_label = api_client.post(
        "/explain",
        params={"label": "UnknownDisease"},
        files={"file": ("xray.png", sample_png_bytes, "image/png")},
    )
    assert bad_label.status_code == 422
