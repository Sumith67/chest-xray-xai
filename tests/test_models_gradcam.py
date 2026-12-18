import numpy as np
import pytest
import torch

from cxr.data.transforms import build_transforms, preprocess_xray
from cxr.gradcam import GradCAM, overlay_heatmap
from cxr.models import ARCHITECTURES, build_model, gradcam_target_layer, set_backbone_trainable


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_forward_and_gradcam(arch):
    torch.manual_seed(0)
    model = build_model(arch, 14, pretrained=False).eval()
    x = torch.randn(1, 3, 128, 128)
    assert model(x).shape == (1, 14)
    with GradCAM(model, gradcam_target_layer(model, arch)) as cam_fn:
        cams, probs = cam_fn(x, [0, 5])
    assert set(cams) == {0, 5} and probs.shape == (14,)
    for cam in cams.values():
        assert cam.shape == (128, 128)
        assert cam.min() >= 0 and cam.max() <= 1 + 1e-6


def test_freeze_backbone():
    model = build_model("resnet50", 14, pretrained=False)
    set_backbone_trainable(model, "resnet50", False)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("fc") for n in trainable)


def test_preprocess_and_transforms():
    img16 = (np.random.default_rng(0).random((300, 260)) * 65535).astype(np.uint16)
    out = preprocess_xray(img16, size=96)
    assert out.shape == (96, 96, 3) and out.dtype == np.uint8
    for train in (True, False):
        x = build_transforms(train, 96)(out)
        assert x.shape == (3, 96, 96) and x.dtype == torch.float32


def test_overlay():
    img = np.zeros((64, 64, 3), np.uint8)
    cam = np.random.default_rng(0).random((32, 32)).astype(np.float32)
    assert overlay_heatmap(img, cam).shape == (64, 64, 3)
