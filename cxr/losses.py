"""Class-imbalance-aware losses for multi-label classification.

ChestX-ray14 is heavily imbalanced (e.g. Hernia ~0.2% vs Infiltration ~18%).
``WeightedBCE`` sets ``pos_weight = #neg / #pos`` per class so that rare
positives contribute as much to the gradient as the abundant negatives.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_pos_weight(labels: np.ndarray, max_weight: float = 50.0) -> torch.Tensor:
    """Per-class negative/positive ratio from a (N, C) binary label matrix."""
    pos = labels.sum(axis=0)
    neg = labels.shape[0] - pos
    w = neg / np.clip(pos, 1, None)
    return torch.tensor(np.clip(w, 1.0, max_weight), dtype=torch.float32)


class WeightedBCE(nn.Module):
    def __init__(self, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)


class FocalLoss(nn.Module):
    """Multi-label focal loss (Lin et al., 2017) with optional per-class alpha."""

    def __init__(self, gamma: float = 2.0, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        return ((1 - p_t) ** self.gamma * bce).mean()


def build_loss(name: str, pos_weight: torch.Tensor | None) -> nn.Module:
    name = name.lower()
    if name == "bce":
        return WeightedBCE(None)
    if name == "weighted_bce":
        return WeightedBCE(pos_weight)
    if name == "focal":
        return FocalLoss(pos_weight=pos_weight)
    raise ValueError(f"Unknown loss '{name}' (bce | weighted_bce | focal)")
