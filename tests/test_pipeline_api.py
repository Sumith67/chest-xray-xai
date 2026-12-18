"""End-to-end: train -> checkpoint -> benchmark -> FastAPI inference + Grad-CAM."""
import base64
import json

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from cxr.constants import LABELS


def test_training_outputs(trained_run):
    d = trained_run["dir"]
    for f in ("best.pt", "history.csv", "test_metrics.csv", "summary.json", "config.json"):
        assert (d / f).exists(), f
    ckpt = torch.load(d / "best.pt", weights_only=False)
    assert ckpt["arch"] == "custom_cnn" and len(ckpt["thresholds"]) == len(LABELS)
    summary = json.loads((d / "summary.json").read_text())
    assert 0 <= summary["test_roc_auc"] <= 1


def test_benchmark(trained_run, synthetic_data, tmp_path):
    from cxr.benchmark import benchmark

    summary = benchmark([str(trained_run["dir"])], str(synthetic_data["splits"]),
                        str(synthetic_data["raw"]), str(tmp_path), num_workers=0)
    assert "roc_auc" in summary.columns
    for f in ("report.md", "roc_curves.png", "pr_curves.png", "per_class_roc_auc.csv"):
        assert (tmp_path / f).exists(), f


@pytest.fixture()
def client(trained_run, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(trained_run["dir"] / "best.pt"))
    from api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def xray_png(synthetic_data):
    path = next((synthetic_data["raw"]).rglob("*.png"))
    return path.read_bytes()


def test_health_and_info(client):
    assert client.get("/health").json()["model_loaded"] is True
    info = client.get("/model").json()
    assert info["arch"] == "custom_cnn" and info["labels"] == LABELS


def test_predict(client, xray_png):
    r = client.post("/predict", files={"file": ("x.png", xray_png, "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body["probabilities"]) == set(LABELS)
    assert all(0 <= v <= 1 for v in body["probabilities"].values())


def test_explain_json(client, xray_png):
    r = client.post("/explain", params={"labels": ["Effusion", "Mass"]},
                    files={"file": ("x.png", xray_png, "image/png")})
    assert r.status_code == 200, r.text
    exps = r.json()["explanations"]
    assert [e["label"] for e in exps] == ["Effusion", "Mass"]
    img = cv2.imdecode(np.frombuffer(base64.b64decode(exps[0]["heatmap_png_base64"]), np.uint8), 1)
    assert img is not None and img.shape[2] == 3


def test_explain_image(client, xray_png):
    r = client.post("/explain/image", files={"file": ("x.png", xray_png, "image/png")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert r.headers["x-explained-label"] in LABELS


def test_bad_inputs(client):
    r = client.post("/predict", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 422
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415
    png = cv2.imencode(".png", np.zeros((32, 32), np.uint8))[1].tobytes()
    r = client.post("/explain", params={"labels": ["NotADisease"]},
                    files={"file": ("x.png", png, "image/png")})
    assert r.status_code == 422


def test_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nope.pt"))
    from api.main import app

    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.get("/model").status_code == 503
