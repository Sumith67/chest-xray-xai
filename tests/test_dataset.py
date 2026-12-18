"""Automated tests for dataset loading, label encoding, transforms, and invalid image handling."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from src.data.dataset import ChestXrayDataset, index_images
from src.data.preprocessing import (
    COL_IMAGE,
    COL_LABELS,
    COL_PATIENT,
    LABELS,
    NUM_CLASSES,
    build_transforms,
    decode_image_bytes,
    encode_labels,
    preprocess_xray,
)
from src.data.splitting import assert_no_patient_overlap, patient_level_multilabel_split


def _write_png(path: Path, shape=(128, 128)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.random.randint(0, 255, size=shape, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_label_encoding():
    vec = encode_labels("Cardiomegaly|Effusion")
    assert vec.shape == (NUM_CLASSES,)
    assert vec.dtype == np.float32
    assert vec[LABELS.index("Cardiomegaly")] == 1.0
    assert vec[LABELS.index("Effusion")] == 1.0
    assert vec.sum() == 2.0

    nf = encode_labels("No Finding")
    assert nf.shape == (NUM_CLASSES,)
    assert nf.sum() == 0.0


def test_dataset_loading_and_transform_consistency(tmp_path):
    img_dir = tmp_path / "images"
    _write_png(img_dir / "img_001.png", (160, 140))
    _write_png(img_dir / "img_002.png", (200, 200))

    df = pd.DataFrame([
        {COL_IMAGE: "img_001.png", COL_LABELS: "Atelectasis|Effusion", COL_PATIENT: 1},
        {COL_IMAGE: "img_002.png", COL_LABELS: "No Finding", COL_PATIENT: 2},
    ])
    idx = index_images(img_dir)
    ds = ChestXrayDataset(df, idx, image_size=224, clahe=True, train=False)
    assert len(ds) == 2

    x1, y1 = ds[0]
    x2, y2 = ds[0]
    assert x1.shape == (3, 224, 224)
    assert y1.shape == (NUM_CLASSES,)
    assert torch.allclose(x1, x2), "Deterministic eval transforms must be consistent"
    assert y1.sum().item() == 2.0


def test_missing_image_handling(tmp_path):
    img_dir = tmp_path / "images"
    _write_png(img_dir / "present.png")
    df = pd.DataFrame([
        {COL_IMAGE: "present.png", COL_LABELS: "Mass", COL_PATIENT: 1},
        {COL_IMAGE: "missing.png", COL_LABELS: "Nodule", COL_PATIENT: 2},
    ])
    idx = index_images(img_dir)
    with pytest.raises(FileNotFoundError):
        ChestXrayDataset(df, idx, skip_missing=False)

    ds_skip = ChestXrayDataset(df, idx, skip_missing=True)
    assert len(ds_skip) == 1


def test_invalid_image_handling(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True)
    bad = img_dir / "corrupt.png"
    bad.write_bytes(b"not a valid png file")

    df = pd.DataFrame([{COL_IMAGE: "corrupt.png", COL_LABELS: "Edema", COL_PATIENT: 1}])
    idx = index_images(img_dir)
    ds = ChestXrayDataset(df, idx)
    with pytest.raises(ValueError):
        _ = ds[0]

    with pytest.raises(ValueError):
        decode_image_bytes(b"corrupted bytes")


def test_patient_level_split_zero_overlap():
    rows = []
    for pid in range(1, 61):
        for k in range(2):
            lbl = LABELS[pid % NUM_CLASSES] if pid % 3 != 0 else "No Finding"
            row = {COL_IMAGE: f"{pid:04d}_{k:03d}.png", COL_LABELS: lbl, COL_PATIENT: pid}
            vec = encode_labels(lbl)
            for j, name in enumerate(LABELS):
                row[name] = int(vec[j])
            rows.append(row)
    df = pd.DataFrame(rows)
    tr, va, te = patient_level_multilabel_split(df, 0.70, 0.15, 0.15, seed=42)
    assert_no_patient_overlap(tr, va, te)
    assert len(tr) + len(va) + len(te) == len(df)
