"""Custom CNN baseline trained from scratch for 14-class chest X-ray classification."""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Double Conv2d -> BatchNorm2d -> ReLU block followed by MaxPool2d."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = True):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomCNN(nn.Module):
    """Lightweight from-scratch CNN baseline outputting 14 pathology logits."""

    def __init__(self, num_classes: int = 14, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block1 = ConvBlock(32, 64, pool=True)
        self.block2 = ConvBlock(64, 128, pool=True)
        self.block3 = ConvBlock(128, 256, pool=True)
        self.block4 = ConvBlock(256, 256, pool=False)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.head(x)


def build_custom_cnn(num_classes: int = 14, dropout: float = 0.3, **_kwargs) -> CustomCNN:
    return CustomCNN(num_classes=num_classes, dropout=dropout)


def head_parameters(model: CustomCNN) -> list[nn.Parameter]:
    return list(model.head.parameters())


def gradcam_target_layer(model: CustomCNN) -> nn.Module:
    return model.block4
