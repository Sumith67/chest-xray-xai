"""PyTorch dataset for NIH ChestX-ray14."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from cxr.constants import COL_IMAGE
from cxr.data.split import label_matrix
from cxr.data.transforms import build_transforms, preprocess_xray, read_image


def index_images(image_root: str | Path) -> dict[str, Path]:
    """Map file name -> path for every PNG under ``image_root``.

    Works with both the flat NIH layout (``images/*.png``) and the Kaggle layout
    (``images_001/images/*.png`` ... ``images_012/images/*.png``).
    """
    root = Path(image_root)
    index = {p.name: p for p in root.rglob("*.png")}
    if not index:
        raise FileNotFoundError(f"No .png images found under {root}")
    return index


class ChestXrayDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        image_index: dict[str, Path],
        train: bool = False,
        image_size: int = 224,
        clahe: bool = True,
        hflip: bool = False,
    ):
        present = df[COL_IMAGE].isin(image_index.keys())
        if not present.all():
            print(f"[dataset] skipping {(~present).sum()} rows with missing images")
        self.df = df[present].reset_index(drop=True)
        self.paths = [image_index[n] for n in self.df[COL_IMAGE]]
        self.labels = label_matrix(self.df)
        self.image_size = image_size
        self.clahe = clahe
        self.transform = build_transforms(train, image_size, hflip)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = preprocess_xray(read_image(self.paths[idx]), self.image_size, self.clahe)
        x = self.transform(img)
        y = torch.from_numpy(self.labels[idx])
        return x, y

    @property
    def positive_counts(self) -> np.ndarray:
        return self.labels.sum(axis=0)
