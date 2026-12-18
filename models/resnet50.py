"""Pretrained ResNet50 primary model for multi-label chest X-ray classification."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_resnet50(
    num_classes: int = 14,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Build ImageNet-pretrained ResNet50 with a 14-class classification head."""
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def head_parameters(model: nn.Module) -> list[nn.Parameter]:
    return list(model.fc.parameters())


def gradcam_target_layer(model: nn.Module) -> nn.Module:
    return model.layer4[-1]
