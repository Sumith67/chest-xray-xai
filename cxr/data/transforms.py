"""Image preprocessing (OpenCV) and augmentation (torchvision v2).

The same ``preprocess_xray`` function is used for training, evaluation and the
API, so inference sees exactly the pixel distribution the model was trained on.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torchvision.transforms import v2

from cxr.constants import IMAGENET_MEAN, IMAGENET_STD


def decode_image(data: bytes) -> np.ndarray:
    """Decode encoded image bytes (PNG/JPEG/...) into a grayscale uint8 array."""
    buf = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not decode image (unsupported or corrupt file).")
    return img


def read_image(path: str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def preprocess_xray(img: np.ndarray, size: int = 224, clahe: bool = True) -> np.ndarray:
    """Grayscale X-ray -> resized, contrast-enhanced, 3-channel uint8 image.

    * converts any input (16-bit, RGB, RGBA) to 8-bit grayscale
    * resizes with area interpolation (best for downsampling 1024px scans)
    * optional CLAHE to normalise contrast across scanners/exposures
    * replicates to 3 channels for ImageNet-pretrained backbones
    """
    if img.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if clahe:
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return np.repeat(img[:, :, None], 3, axis=2)


def build_transforms(train: bool, size: int = 224, hflip: bool = False) -> v2.Compose:
    """Tensor transforms applied after ``preprocess_xray``.

    Horizontal flips are off by default: they swap the anatomical side of the
    heart, which matters for e.g. Cardiomegaly. Enable with ``hflip=True``.
    """
    ops: list = [v2.ToImage()]
    if train:
        ops += [
            v2.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.9, 1.1), antialias=True),
            v2.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            v2.ColorJitter(brightness=0.15, contrast=0.15),
        ]
        if hflip:
            ops.append(v2.RandomHorizontalFlip())
    ops += [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    return v2.Compose(ops)
