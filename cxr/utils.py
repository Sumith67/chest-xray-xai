"""Shared helpers: device selection, seeding, batched inference, checkpoints."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cxr.constants import LABELS
from cxr.models import build_model


def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_loader(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a loader; returns (y_true, y_prob) as (N, C) arrays."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def save_checkpoint(path: str | Path, model: nn.Module, **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), **meta}, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu"):
    """Rebuild the model described by a checkpoint and load its weights.

    Returns ``(model, meta)`` where ``meta`` contains arch, labels, image_size,
    clahe and the validation-tuned per-class thresholds.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    labels = ckpt.get("labels", LABELS)
    model = build_model(arch, len(labels), pretrained=False, dropout=ckpt.get("dropout", 0.2))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    meta.setdefault("labels", labels)
    meta.setdefault("thresholds", [0.5] * len(labels))
    meta.setdefault("image_size", 224)
    meta.setdefault("clahe", True)
    return model, meta
