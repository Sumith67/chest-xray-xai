"""Model factory: ResNet50, DenseNet121 (ImageNet transfer learning) and a custom CNN."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

ARCHITECTURES = ("resnet50", "densenet121", "custom_cnn")


def _conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class CustomCNN(nn.Module):
    """Baseline VGG-style CNN trained from scratch (~4.7M params).

    224px input -> 14x14 final feature map, the same spatial resolution as
    ResNet50's layer4, so Grad-CAM maps are directly comparable.
    """

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )  # 112
        self.block1 = _conv_block(32, 64)
        self.block2 = _conv_block(64, 128)
        self.block3 = _conv_block(128, 256)
        self.block4 = _conv_block(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.pool(self.block1(x))  # 56
        x = self.pool(self.block2(x))  # 28
        x = self.pool(self.block3(x))  # 14
        x = self.block4(x)  # 14 (Grad-CAM target)
        return self.head(x)


def build_model(
    name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.2
) -> nn.Module:
    name = name.lower()
    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    elif name == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(model.classifier.in_features, num_classes)
        )
    elif name == "custom_cnn":
        model = CustomCNN(num_classes, dropout=max(dropout, 0.3))
    else:
        raise ValueError(f"Unknown architecture '{name}'. Choose from {ARCHITECTURES}.")
    return model


def head_parameters(model: nn.Module, name: str) -> list[nn.Parameter]:
    """Parameters of the newly initialised classification head."""
    head = {"resnet50": "fc", "densenet121": "classifier", "custom_cnn": "head"}[name]
    return list(getattr(model, head).parameters())


def set_backbone_trainable(model: nn.Module, name: str, trainable: bool) -> None:
    """Freeze/unfreeze everything except the head (used for head warm-up)."""
    head_ids = {id(p) for p in head_parameters(model, name)}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad = trainable


def gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Last convolutional stage, used as the Grad-CAM target."""
    if name == "resnet50":
        return model.layer4[-1]
    if name == "densenet121":
        # denseblock4 (not norm5): DenseNet applies an in-place ReLU after norm5,
        # which would corrupt hooked activations.
        return model.features.denseblock4
    if name == "custom_cnn":
        return model.block4
    raise ValueError(name)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
