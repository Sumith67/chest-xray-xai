"""Pretrained DenseNet121 benchmark model for multi-label chest X-ray classification."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_densenet121(
    num_classes: int = 14,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Build ImageNet-pretrained DenseNet121 with a 14-class classification head."""
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def head_parameters(model: nn.Module) -> list[nn.Parameter]:
    return list(model.classifier.parameters())


def gradcam_target_layer(model: nn.Module) -> nn.Module:
    # Target denseblock4 (avoid norm5 which precedes an in-place ReLU in torchvision DenseNet)
    return model.features.denseblock4
