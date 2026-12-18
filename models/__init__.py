"""Unified model registry for Custom CNN, ResNet50, and DenseNet121."""
from __future__ import annotations

import torch.nn as nn

from models import custom_cnn, densenet121, resnet50

ARCHITECTURES = ("custom_cnn", "resnet50", "densenet121")


def build_model(
    arch: str,
    num_classes: int = 14,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    key = arch.lower()
    if key == "custom_cnn":
        return custom_cnn.build_custom_cnn(num_classes=num_classes, dropout=max(dropout, 0.3))
    if key == "resnet50":
        return resnet50.build_resnet50(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    if key == "densenet121":
        return densenet121.build_densenet121(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    raise ValueError(f"Unknown architecture '{arch}'. Expected one of {ARCHITECTURES}.")


def get_head_parameters(model: nn.Module, arch: str) -> list[nn.Parameter]:
    key = arch.lower()
    if key == "custom_cnn":
        return custom_cnn.head_parameters(model)
    if key == "resnet50":
        return resnet50.head_parameters(model)
    if key == "densenet121":
        return densenet121.head_parameters(model)
    raise ValueError(f"Unknown architecture '{arch}'.")


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    head_ids = {id(p) for p in get_head_parameters(model, arch)}
    for param in model.parameters():
        if id(param) not in head_ids:
            param.requires_grad = trainable


def get_gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    key = arch.lower()
    if key == "custom_cnn":
        return custom_cnn.gradcam_target_layer(model)
    if key == "resnet50":
        return resnet50.gradcam_target_layer(model)
    if key == "densenet121":
        return densenet121.gradcam_target_layer(model)
    raise ValueError(f"Unknown architecture '{arch}'.")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


__all__ = [
    "ARCHITECTURES",
    "build_model",
    "get_head_parameters",
    "set_backbone_trainable",
    "get_gradcam_target_layer",
    "count_parameters",
]
