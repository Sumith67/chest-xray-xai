"""Grad-CAM explainability for multi-label chest X-ray classifiers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import get_gradcam_target_layer
from src.data.dataset import index_images
from src.data.preprocessing import (
    COL_IMAGE,
    COL_LABELS,
    LABELS,
    build_transforms,
    load_image_file,
    preprocess_xray,
)
from src.utils.checkpoint import load_checkpoint
from src.utils.seed import get_device


class GradCAM:
    """Gradient-weighted Class Activation Mapping using forward and gradient hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
        self._activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_grad)

    def _save_grad(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int,
        output_size: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, float]:
        """Compute normalized [0, 1] Grad-CAM heatmap and sigmoid probability for class_idx."""
        self.model.eval()
        with torch.enable_grad():
            logits = self.model(input_tensor)
            probs = torch.sigmoid(logits.detach())[0]
            self.model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not fire; check target_layer.")

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        target_hw = output_size or (input_tensor.shape[-2], input_tensor.shape[-1])
        cam = F.interpolate(cam, size=target_hw, mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        cam_np -= cam_np.min()
        peak = float(cam_np.max())
        cam_norm = cam_np / peak if peak > 1e-8 else np.zeros_like(cam_np)
        return cam_norm.astype(np.float32), float(probs[class_idx].item())

    def remove(self) -> None:
        self._handle.remove()

    def __enter__(self) -> GradCAM:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.remove()


def render_heatmap_rgb(cam: np.ndarray) -> np.ndarray:
    """Convert normalized [0, 1] CAM to a uint8 RGB JET heatmap."""
    heat_bgr = cv2.applyColorMap(np.uint8(np.clip(cam, 0.0, 1.0) * 255), cv2.COLORMAP_JET)
    return cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)


def overlay_heatmap(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Resize CAM to match original RGB image dimensions and blend with JET colormap."""
    h, w = image_rgb.shape[:2]
    if cam.shape != (h, w):
        cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heat_rgb = render_heatmap_rgb(cam)
    return cv2.addWeighted(image_rgb, 1.0 - alpha, heat_rgb, alpha, 0)


class GradCAMExplainer:
    """Reusable interface accepting an image (path, bytes, or array) and disease class."""

    def __init__(self, checkpoint_path: str | Path, device: str | None = None):
        self.device = get_device(device)
        self.model, self.meta = load_checkpoint(checkpoint_path, self.device)
        self.arch: str = self.meta["arch"]
        self.labels: list[str] = list(self.meta["labels"])
        self.image_size: int = int(self.meta.get("image_size", 224))
        self.clahe: bool = bool(self.meta.get("clahe", True))
        self.transform = build_transforms(train=False, image_size=self.image_size)
        self.target_layer = get_gradcam_target_layer(self.model, self.arch)

    def explain(
        self,
        image: str | Path | np.ndarray,
        disease_class: str,
        alpha: float = 0.4,
    ) -> dict[str, Any]:
        """Generate original RGB, pure heatmap RGB, and blended overlay at original dimensions."""
        if disease_class not in self.labels:
            raise ValueError(f"Unknown disease '{disease_class}'. Valid: {self.labels}")
        class_idx = self.labels.index(disease_class)

        gray_orig = load_image_file(str(image)) if isinstance(image, (str, Path)) else image
        orig_rgb = cv2.cvtColor(gray_orig, cv2.COLOR_GRAY2RGB) if gray_orig.ndim == 2 else gray_orig
        orig_h, orig_w = orig_rgb.shape[:2]

        proc_rgb = preprocess_xray(gray_orig, image_size=self.image_size, clahe=self.clahe)
        x = self.transform(proc_rgb).unsqueeze(0).to(self.device)

        with GradCAM(self.model, self.target_layer) as cam_gen:
            cam, prob = cam_gen.generate(x, class_idx=class_idx, output_size=(orig_h, orig_w))

        heatmap_rgb = render_heatmap_rgb(cam)
        overlay_rgb = overlay_heatmap(orig_rgb, cam, alpha=alpha)
        return {
            "disease": disease_class,
            "probability": prob,
            "original_rgb": orig_rgb,
            "heatmap_rgb": heatmap_rgb,
            "overlay_rgb": overlay_rgb,
            "cam": cam,
        }


def save_triptych(result: dict[str, Any], out_dir: Path, prefix: str, gt_labels: str = "") -> dict[str, str]:
    """Save original, heatmap, overlay, and side-by-side composite PNGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_p = out_dir / f"{prefix}_original.png"
    heat_p = out_dir / f"{prefix}_heatmap.png"
    over_p = out_dir / f"{prefix}_overlay.png"
    panel_p = out_dir / f"{prefix}_panel.png"

    cv2.imwrite(str(orig_p), cv2.cvtColor(result["original_rgb"], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(heat_p), cv2.cvtColor(result["heatmap_rgb"], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(over_p), cv2.cvtColor(result["overlay_rgb"], cv2.COLOR_RGB2BGR))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    axes[0].imshow(result["original_rgb"])
    axes[0].set_title(f"Original X-Ray\nGT: {gt_labels}" if gt_labels else "Original X-Ray", fontsize=10)
    axes[1].imshow(result["heatmap_rgb"])
    axes[1].set_title(f"Grad-CAM Heatmap\n({result['disease']})", fontsize=10)
    axes[2].imshow(result["overlay_rgb"])
    axes[2].set_title(
        f"Overlay ({result['disease']})\nPred Prob: {result['probability']:.3f}", fontsize=10
    )
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(panel_p, dpi=150)
    plt.close(fig)
    return {
        "original": str(orig_p.as_posix()),
        "heatmap": str(heat_p.as_posix()),
        "overlay": str(over_p.as_posix()),
        "panel": str(panel_p.as_posix()),
    }


def generate_test_explanations(
    checkpoint_path: str | Path = "artifacts/checkpoints/resnet50/best.pt",
    test_csv: str | Path = "data/splits/test.csv",
    image_root: str | Path = "data/raw",
    out_dir: str | Path = "artifacts/gradcam",
    target_diseases: tuple[str, ...] = ("Cardiomegaly", "Effusion", "Atelectasis"),
    alpha: float = 0.4,
) -> list[dict[str, Any]]:
    """Generate Grad-CAM explanations for real positive test images across distinct pathologies."""
    explainer = GradCAMExplainer(checkpoint_path)
    test_df = pd.read_csv(test_csv)
    img_index = index_images(image_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load test predictions if available to pick informative high-confidence positive cases
    preds_path = Path("artifacts/metrics/resnet50_test_predictions.npz")
    probs_map: dict[int, np.ndarray] = {}
    if preds_path.exists():
        npz = np.load(preds_path)
        y_prob = npz["y_prob"]
        if len(y_prob) == len(test_df):
            for i in range(len(test_df)):
                probs_map[i] = y_prob[i]

    used_images: set[str] = set()
    records: list[dict[str, Any]] = []

    fallback_order = list(target_diseases) + [d for d in LABELS if d not in target_diseases]
    selected_diseases: list[tuple[str, str | None]] = []
    for desired in target_diseases:
        pos_df = test_df[test_df[desired] == 1]
        if len(pos_df) > 0:
            selected_diseases.append((desired, None))
        else:
            for alt in fallback_order:
                if alt not in [d for d, _ in selected_diseases] and len(test_df[test_df[alt] == 1]) > 0:
                    selected_diseases.append((alt, f"Substituted for {desired} (0 positives in test split)"))
                    break

    for disease, note in selected_diseases:
        pos_df = test_df[(test_df[disease] == 1) & (~test_df[COL_IMAGE].isin(used_images))]
        if len(pos_df) == 0:
            pos_df = test_df[test_df[disease] == 1]
        c_idx = LABELS.index(disease)
        if probs_map:
            best_row_idx = max(pos_df.index, key=lambda idx: float(probs_map[idx][c_idx]))
        else:
            best_row_idx = pos_df.index[0]

        row = test_df.loc[best_row_idx]
        img_name = str(row[COL_IMAGE])
        used_images.add(img_name)
        img_path = img_index[img_name]

        res = explainer.explain(img_path, disease, alpha=alpha)
        prefix = f"{Path(img_name).stem}_{disease}"
        files = save_triptych(res, out, prefix=prefix, gt_labels=str(row[COL_LABELS]))
        rec = {
            "image": img_name,
            "patient_id": int(row["Patient ID"]),
            "ground_truth_labels": str(row[COL_LABELS]),
            "explained_disease": disease,
            "predicted_probability": round(float(res["probability"]), 4),
            "substitution_note": note,
            "files": files,
        }
        records.append(rec)
        print(f"[gradcam] {disease}: {img_name} (prob={res['probability']:.4f}) -> {files['panel']}")

    (out / "gradcam_manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM explanations on real test X-rays.")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/resnet50/best.pt")
    parser.add_argument("--test_csv", default="data/splits/test.csv")
    parser.add_argument("--image_root", default="data/raw")
    parser.add_argument("--out_dir", default="artifacts/gradcam")
    parser.add_argument("--alpha", type=float, default=0.4)
    args = parser.parse_args()
    generate_test_explanations(args.checkpoint, args.test_csv, args.image_root, args.out_dir, alpha=args.alpha)


if __name__ == "__main__":
    main()
