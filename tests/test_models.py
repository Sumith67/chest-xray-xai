"""Automated tests for Custom CNN, ResNet50, DenseNet121, and Grad-CAM hooks."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from models import ARCHITECTURES, build_model, get_gradcam_target_layer
from src.data.preprocessing import NUM_CLASSES
from src.explainability.gradcam import GradCAM


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_model_forward_loss_and_backward(arch: str):
    model = build_model(arch, num_classes=NUM_CLASSES, pretrained=False, dropout=0.2)
    model.train()
    x = torch.randn(2, 3, 128, 128)
    y = torch.randint(0, 2, (2, NUM_CLASSES)).float()

    logits = model(x)
    assert logits.shape == (2, NUM_CLASSES)
    assert torch.isfinite(logits).all()

    criterion = nn.BCEWithLogitsLoss()
    loss = criterion(logits, y)
    assert torch.isfinite(loss)

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_gradcam_hook_produces_valid_heatmap(arch: str):
    model = build_model(arch, num_classes=NUM_CLASSES, pretrained=False)
    model.eval()
    target_layer = get_gradcam_target_layer(model, arch)
    x = torch.randn(1, 3, 128, 128)

    with GradCAM(model, target_layer) as cam_gen:
        cam, prob = cam_gen.generate(x, class_idx=1, output_size=(128, 128))
    assert cam.shape == (128, 128)
    assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0 + 1e-5
    assert 0.0 <= prob <= 1.0
