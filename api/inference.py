"""Inference & Grad-CAM wrapper used by the FastAPI service."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from models import get_gradcam_target_layer
from src.data.preprocessing import (
    DISCLAIMER,
    LABELS,
    build_transforms,
    decode_image_bytes,
    preprocess_xray,
)
from src.explainability.gradcam import GradCAM, overlay_heatmap
from src.utils.checkpoint import load_checkpoint
from src.utils.seed import get_device


def encode_png(image_rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


class InferenceService:
    """Loads a trained checkpoint (src/models or legacy cxr format) for prediction & Grad-CAM."""

    def __init__(self, checkpoint_path: str | Path, device: str | None = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = get_device(device)
        try:
            self.model, self.meta = load_checkpoint(self.checkpoint_path, self.device)
            self._is_legacy = False
        except Exception:
            # Fallback for legacy cxr checkpoints (e.g., CustomCNN with different channel widths)
            from cxr.utils import load_checkpoint as load_legacy_checkpoint
            self.model, self.meta = load_legacy_checkpoint(self.checkpoint_path, self.device)
            self._is_legacy = True

        self.arch: str = str(self.meta["arch"])
        self.labels: list[str] = list(self.meta.get("labels", LABELS))
        raw_thr = self.meta.get("thresholds")
        if raw_thr is None:
            self.thresholds = np.full(len(self.labels), 0.5, dtype=np.float64)
        else:
            self.thresholds = np.asarray(raw_thr, dtype=np.float64)
        self.image_size: int = int(self.meta.get("image_size", 224))
        self.clahe: bool = bool(self.meta.get("clahe", True))
        self.transform = build_transforms(train=False, image_size=self.image_size)

    def _target_layer(self) -> torch.nn.Module:
        if self._is_legacy:
            from cxr.models import gradcam_target_layer as legacy_target
            return legacy_target(self.model, self.arch)
        return get_gradcam_target_layer(self.model, self.arch)

    def info(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "num_classes": len(self.labels),
            "labels": self.labels,
            "thresholds": {lbl: round(float(t), 4) for lbl, t in zip(self.labels, self.thresholds)},
            "image_size": self.image_size,
            "device": str(self.device),
            "checkpoint_path": str(self.checkpoint_path.as_posix()),
            "dataset": str(self.meta.get("dataset_name", "NIH ChestX-ray14")),
            "val_macro_auc": self.meta.get("best_val_macro_auc", self.meta.get("val_macro_auc")),
            "training_config": self.meta.get("config", {}),
        }

    def _prepare(self, data: bytes) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
        gray = decode_image_bytes(data)
        orig_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        proc_rgb = preprocess_xray(gray, image_size=self.image_size, clahe=self.clahe)
        x = self.transform(proc_rgb).unsqueeze(0).to(self.device)
        return x, proc_rgb, orig_rgb

    def _label_index(self, label: str) -> int:
        if label not in self.labels:
            raise ValueError(f"Unknown disease label '{label}'. Valid labels: {self.labels}")
        return self.labels.index(label)

    def _format_predictions(self, probs: np.ndarray) -> dict[str, Any]:
        predictions = []
        positive_findings = []
        for lbl, p, t in zip(self.labels, probs, self.thresholds):
            pf = round(float(p), 4)
            tf = round(float(t), 4)
            is_pos = bool(p >= t)
            predictions.append({
                "disease": lbl,
                "confidence": pf,
                "threshold": tf,
                "predicted_positive": is_pos,
            })
            if is_pos:
                positive_findings.append({"label": lbl, "probability": pf, "threshold": tf})

        predictions.sort(key=lambda r: r["confidence"], reverse=True)
        positive_findings.sort(key=lambda r: r["probability"], reverse=True)
        return {
            "predictions": predictions,
            "probabilities": {lbl: round(float(p), 4) for lbl, p in zip(self.labels, probs)},
            "positive_findings": positive_findings,
            "predicted_labels": [f["label"] for f in positive_findings],
            "no_finding": len(positive_findings) == 0,
            "disclaimer": DISCLAIMER,
        }

    @torch.no_grad()
    def predict(self, data: bytes) -> dict[str, Any]:
        x, _, _ = self._prepare(data)
        probs = torch.sigmoid(self.model(x))[0].cpu().numpy()
        return self._format_predictions(probs)

    def explain(
        self,
        data: bytes,
        labels: list[str] | None = None,
        top_k: int = 3,
        alpha: float = 0.4,
    ) -> dict[str, Any]:
        x, proc_rgb, _ = self._prepare(data)
        with torch.no_grad():
            probs = torch.sigmoid(self.model(x))[0].cpu().numpy()

        if labels:
            idxs = [self._label_index(lbl) for lbl in labels]
        else:
            idxs = np.argsort(-probs)[: max(1, top_k)].tolist()

        explanations = []
        with GradCAM(self.model, self._target_layer()) as cam_gen:
            for c in idxs:
                cam, prob = cam_gen.generate(x, class_idx=c, output_size=proc_rgb.shape[:2])
                overlay = overlay_heatmap(proc_rgb, cam, alpha=alpha)
                explanations.append({
                    "label": self.labels[c],
                    "probability": round(float(prob), 4),
                    "threshold": round(float(self.thresholds[c]), 4),
                    "predicted_positive": bool(prob >= self.thresholds[c]),
                    "heatmap_png_base64": base64.b64encode(encode_png(overlay)).decode("ascii"),
                })

        result = self._format_predictions(probs)
        result["explanations"] = explanations
        return result

    def explain_png(
        self,
        data: bytes,
        label: str | None = None,
        alpha: float = 0.4,
    ) -> tuple[bytes, str, float]:
        x, proc_rgb, _ = self._prepare(data)
        if label is None:
            with torch.no_grad():
                probs = torch.sigmoid(self.model(x))[0]
            c = int(torch.argmax(probs).item())
        else:
            c = self._label_index(label)

        with GradCAM(self.model, self._target_layer()) as cam_gen:
            cam, prob = cam_gen.generate(x, class_idx=c, output_size=proc_rgb.shape[:2])
        overlay = overlay_heatmap(proc_rgb, cam, alpha=alpha)
        return encode_png(overlay), self.labels[c], float(prob)
