"""High-level predictor used by the API and the CLI."""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import torch

from cxr.constants import DISCLAIMER
from cxr.data.transforms import build_transforms, decode_image, preprocess_xray
from cxr.gradcam import GradCAM, overlay_heatmap
from cxr.models import gradcam_target_layer
from cxr.utils import get_device, load_checkpoint


def encode_png(image_rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


class Predictor:
    def __init__(self, checkpoint: str | Path, device: str | None = None):
        self.device = get_device(device)
        self.model, self.meta = load_checkpoint(checkpoint, self.device)
        self.arch: str = self.meta["arch"]
        self.labels: list[str] = list(self.meta["labels"])
        self.thresholds = np.asarray(self.meta["thresholds"], dtype=np.float64)
        self.image_size: int = int(self.meta["image_size"])
        self.clahe: bool = bool(self.meta["clahe"])
        self.transform = build_transforms(train=False, size=self.image_size)

    # ------------------------------------------------------------------ utils
    def info(self) -> dict:
        return {
            "arch": self.arch,
            "labels": self.labels,
            "thresholds": dict(zip(self.labels, self.thresholds.round(4).tolist())),
            "image_size": self.image_size,
            "val_macro_auc": self.meta.get("val_macro_auc"),
            "device": str(self.device),
        }

    def _prepare(self, image: bytes | np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
        gray = decode_image(image) if isinstance(image, (bytes, bytearray)) else image
        rgb = preprocess_xray(gray, self.image_size, self.clahe)
        x = self.transform(rgb).unsqueeze(0).to(self.device)
        return x, rgb

    def _label_index(self, label: str) -> int:
        try:
            return self.labels.index(label)
        except ValueError:
            raise ValueError(f"Unknown label '{label}'. Valid labels: {self.labels}") from None

    def _format(self, probs: np.ndarray) -> dict:
        findings = [
            {"label": lbl, "probability": round(float(p), 4), "threshold": round(float(t), 4)}
            for lbl, p, t in zip(self.labels, probs, self.thresholds)
            if p >= t
        ]
        findings.sort(key=lambda f: f["probability"], reverse=True)
        return {
            "probabilities": {lbl: round(float(p), 4) for lbl, p in zip(self.labels, probs)},
            "positive_findings": findings,
            "no_finding": not findings,
            "disclaimer": DISCLAIMER,
        }

    # ------------------------------------------------------------- inference
    @torch.no_grad()
    def predict(self, image: bytes | np.ndarray) -> dict:
        x, _ = self._prepare(image)
        probs = torch.sigmoid(self.model(x))[0].cpu().numpy()
        return self._format(probs)

    def explain(
        self,
        image: bytes | np.ndarray,
        labels: list[str] | None = None,
        top_k: int = 3,
        alpha: float = 0.4,
    ) -> dict:
        """Predictions plus Grad-CAM overlays (base64 PNG) for selected classes.

        If ``labels`` is None, explains the ``top_k`` most probable classes.
        """
        x, rgb = self._prepare(image)
        with torch.no_grad():
            probs = torch.sigmoid(self.model(x))[0].cpu().numpy()
        if labels:
            idxs = [self._label_index(lbl) for lbl in labels]
        else:
            idxs = np.argsort(-probs)[: max(1, top_k)].tolist()

        with GradCAM(self.model, gradcam_target_layer(self.model, self.arch)) as cam_fn:
            cams, _ = cam_fn(x, idxs)

        result = self._format(probs)
        result["explanations"] = [
            {
                "label": self.labels[c],
                "probability": round(float(probs[c]), 4),
                "heatmap_png_base64": base64.b64encode(
                    encode_png(overlay_heatmap(rgb, cams[c], alpha))
                ).decode("ascii"),
            }
            for c in idxs
        ]
        return result

    def explain_png(self, image: bytes | np.ndarray, label: str | None = None,
                    alpha: float = 0.4) -> tuple[bytes, str, float]:
        """Single Grad-CAM overlay as raw PNG bytes (for direct image responses)."""
        x, rgb = self._prepare(image)
        with GradCAM(self.model, gradcam_target_layer(self.model, self.arch)) as cam_fn:
            if label is None:
                with torch.no_grad():
                    probs = torch.sigmoid(self.model(x))[0]
                c = int(torch.argmax(probs))
            else:
                c = self._label_index(label)
            cams, probs = cam_fn(x, c)
        return encode_png(overlay_heatmap(rgb, cams[c], alpha)), self.labels[c], float(probs[c])
