"""Model checkpoint saving and loading utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from models import build_model


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    arch: str,
    labels: list[str],
    **metadata: Any,
) -> Path:
    """Save model state dict along with architecture and experiment metadata."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": arch,
        "labels": list(labels),
        "state_dict": model.state_dict(),
        **metadata,
    }
    torch.save(payload, out)
    return out


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Restore model weights and metadata from a checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    labels = ckpt["labels"]
    dropout = float(ckpt.get("dropout", 0.2))
    model = build_model(arch, num_classes=len(labels), pretrained=False, dropout=dropout)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta
