"""Preprocessing, label encoding, and image transforms for NIH ChestX-ray14."""
from __future__ import annotations

import cv2
import numpy as np
from torchvision import transforms

LABELS: list[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]
NUM_CLASSES = len(LABELS)
LABEL_TO_INDEX = {lbl: i for i, lbl in enumerate(LABELS)}
NO_FINDING = "No Finding"

COL_IMAGE = "Image Index"
COL_LABELS = "Finding Labels"
COL_PATIENT = "Patient ID"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DISCLAIMER = (
    "This project is developed for educational and research purposes only. "
    "It is not clinically validated and must not be used for medical diagnosis "
    "or treatment decisions."
)


def encode_labels(finding_labels: str) -> np.ndarray:
    """Convert pipe-separated NIH Finding Labels string to a 14-d multi-hot float32 vector."""
    vec = np.zeros(NUM_CLASSES, dtype=np.float32)
    if not isinstance(finding_labels, str):
        return vec
    for token in finding_labels.split("|"):
        token = token.strip()
        if token in LABEL_TO_INDEX:
            vec[LABEL_TO_INDEX[token]] = 1.0
    return vec


def parse_label_tokens(finding_labels: str) -> list[str]:
    """Return raw pipe-separated tokens stripped of whitespace."""
    if not isinstance(finding_labels, str) or not finding_labels.strip():
        return []
    return [tok.strip() for tok in finding_labels.split("|") if tok.strip()]


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode raw image bytes to a uint8 grayscale numpy array."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Unable to decode image bytes; file may be corrupted or unsupported.")
    return to_grayscale_uint8(img)


def load_image_file(path: str) -> np.ndarray:
    """Load an image from disk as a uint8 grayscale numpy array."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Unable to read image at '{path}'.")
    return to_grayscale_uint8(img)


def to_grayscale_uint8(img: np.ndarray) -> np.ndarray:
    """Normalize 8-bit/16-bit grayscale, RGB, or RGBA image to uint8 grayscale (H, W)."""
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img = img[:, :, 0]
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def preprocess_xray(gray: np.ndarray, image_size: int = 224, clahe: bool = True) -> np.ndarray:
    """Resize grayscale X-ray, optionally apply CLAHE, and convert to 3-channel RGB uint8."""
    gray = to_grayscale_uint8(gray)
    interp = cv2.INTER_AREA if min(gray.shape[:2]) >= image_size else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (image_size, image_size), interpolation=interp)
    if clahe:
        clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        resized = clahe_op.apply(resized)
    return cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)


def build_transforms(
    train: bool = False,
    image_size: int = 224,
    horizontal_flip: bool = False,
) -> transforms.Compose:
    """Build deterministic evaluation or medical-safe training torchvision transforms."""
    ops: list = [transforms.ToPILImage()]
    if train:
        ops.extend([
            transforms.RandomResizedCrop(image_size, scale=(0.88, 1.0), ratio=(0.92, 1.08)),
            transforms.RandomAffine(degrees=7, translate=(0.04, 0.04)),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
        ])
        if horizontal_flip:
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(ops)
