"""Grad-CAM (Selvaraju et al., 2017) implemented with forward/tensor hooks.

For a target class c and feature maps A^k of the chosen conv layer:
    alpha_k = mean_{i,j}( d y_c / d A^k_ij )
    CAM     = ReLU( sum_k alpha_k * A^k )
upsampled to the input resolution and normalised to [0, 1].
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inp, output: torch.Tensor) -> None:
        self._activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_grad)

    def _save_grad(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def __call__(
        self, x: torch.Tensor, class_idx: int | list[int]
    ) -> tuple[dict[int, np.ndarray], torch.Tensor]:
        """Compute CAMs for one image ``x`` of shape (1, 3, H, W).

        Returns ``({class_idx: cam(H, W) in [0,1]}, probabilities)``. A single
        forward pass is shared across all requested classes.
        """
        idxs = [class_idx] if isinstance(class_idx, int) else list(class_idx)
        self.model.eval()
        cams: dict[int, np.ndarray] = {}
        with torch.enable_grad():
            logits = self.model(x)
            probs = torch.sigmoid(logits.detach())[0]
            for n, c in enumerate(idxs):
                self.model.zero_grad(set_to_none=True)
                logits[0, c].backward(retain_graph=n < len(idxs) - 1)
                cams[c] = self._compute_cam(x.shape[-2:])
        return cams, probs

    def _compute_cam(self, size) -> np.ndarray:
        if self._gradients is None or self._activations is None:
            raise RuntimeError("Hooks did not fire - is the target layer part of the model?")
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, K, 1, 1)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=tuple(size), mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam -= cam.min()
        peak = cam.max()
        return cam / peak if peak > 1e-8 else np.zeros_like(cam)

    def remove(self) -> None:
        self._handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()


def overlay_heatmap(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a [0,1] CAM onto a uint8 RGB image using the JET colormap."""
    if cam.shape != image_rgb.shape[:2]:
        cam = cv2.resize(cam, (image_rgb.shape[1], image_rgb.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image_rgb, 1 - alpha, heat, alpha, 0)
