"""PyTorch Dataset and comprehensive NIH ChestX-ray14 dataset validator."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import (
    COL_IMAGE,
    COL_LABELS,
    COL_PATIENT,
    LABELS,
    NO_FINDING,
    build_transforms,
    encode_labels,
    load_image_file,
    parse_label_tokens,
    preprocess_xray,
)

VALID_TOKENS = set(LABELS) | {NO_FINDING}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def index_images(image_root: str | Path) -> dict[str, Path]:
    """Recursively index image filenames under image_root."""
    root = Path(image_root)
    index: dict[str, Path] = {}
    if not root.exists():
        return index
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            index[p.name] = p
    return index


class ChestXrayDataset(Dataset):
    """Multi-label PyTorch Dataset for NIH ChestX-ray14 radiographs."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_index: dict[str, Path],
        image_size: int = 224,
        clahe: bool = True,
        train: bool = False,
        horizontal_flip: bool = False,
        skip_missing: bool = False,
    ):
        self.image_size = image_size
        self.clahe = clahe
        self.transform = build_transforms(
            train=train, image_size=image_size, horizontal_flip=horizontal_flip
        )

        rows = df.reset_index(drop=True)
        valid_mask = rows[COL_IMAGE].isin(image_index)
        if not valid_mask.all():
            missing = int((~valid_mask).sum())
            if not skip_missing:
                sample = rows.loc[~valid_mask, COL_IMAGE].head(5).tolist()
                raise FileNotFoundError(
                    f"{missing} images missing from image_index (examples: {sample})"
                )
            rows = rows.loc[valid_mask].reset_index(drop=True)

        self.df = rows
        self.paths: list[Path] = [image_index[name] for name in self.df[COL_IMAGE]]
        if all(lbl in self.df.columns for lbl in LABELS):
            self.labels = self.df[LABELS].to_numpy(dtype=np.float32)
        else:
            self.labels = np.stack(
                [encode_labels(s) for s in self.df[COL_LABELS]], axis=0
            ).astype(np.float32)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.paths[idx]
        try:
            gray = load_image_file(str(path))
        except Exception as exc:
            raise ValueError(f"Failed to load image '{path}': {exc}") from exc
        rgb = preprocess_xray(gray, image_size=self.image_size, clahe=self.clahe)
        tensor = self.transform(rgb)
        target = torch.from_numpy(self.labels[idx])
        return tensor, target


def validate_dataset(
    metadata_csv: str | Path,
    image_root: str | Path,
    out_filtered_csv: str | Path = "data/processed/filtered_metadata.csv",
    out_report_json: str | Path = "data/processed/dataset_validation.json",
) -> dict[str, Any]:
    """Validate real NIH metadata and extracted image files; save filtered CSV & JSON report."""
    meta_path = Path(metadata_csv)
    root_path = Path(image_root)
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {meta_path}")

    df_full = pd.read_csv(meta_path)
    total_metadata_rows = len(df_full)
    image_index = index_images(root_path)
    extracted_image_files = len(image_index)

    # Storage size in MB of raw directory
    storage_bytes = sum(p.stat().st_size for p in root_path.rglob("*") if p.is_file())

    # Check missing metadata values in essential columns
    essential_cols = [COL_IMAGE, COL_LABELS, COL_PATIENT]
    missing_meta_mask = df_full[essential_cols].isna().any(axis=1)
    missing_metadata_rows = int(missing_meta_mask.sum())

    # Filter strictly to extracted images
    in_disk_mask = df_full[COL_IMAGE].isin(image_index)
    missing_image_files_count = int((~in_disk_mask).sum())
    df_subset = df_full.loc[in_disk_mask & (~missing_meta_mask)].copy()

    # Check duplicate image identifiers within subset
    dup_image_mask = df_subset.duplicated(subset=[COL_IMAGE], keep="first")
    duplicate_image_ids = int(dup_image_mask.sum())
    df_subset = df_subset.loc[~dup_image_mask].reset_index(drop=True)

    # Check invalid labels and corrupted images
    invalid_label_rows: list[str] = []
    corrupted_files: list[str] = []
    dim_counter: Counter[str] = Counter()
    widths: list[int] = []
    heights: list[int] = []
    valid_indices: list[int] = []

    for i, row in df_subset.iterrows():
        img_name = str(row[COL_IMAGE])
        tokens = parse_label_tokens(str(row[COL_LABELS]))
        if not tokens or any(tok not in VALID_TOKENS for tok in tokens):
            invalid_label_rows.append(img_name)
            continue

        img_path = image_index[img_name]
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0 or img.ndim < 2:
            corrupted_files.append(img_name)
            continue

        h, w = int(img.shape[0]), int(img.shape[1])
        widths.append(w)
        heights.append(h)
        dim_counter[f"{w}x{h}"] += 1
        valid_indices.append(i)

    df_valid = df_subset.loc[valid_indices].reset_index(drop=True)

    # Append 14 multi-hot label columns + num_labels + image_path
    label_mat = np.stack([encode_labels(s) for s in df_valid[COL_LABELS]], axis=0)
    for j, lbl in enumerate(LABELS):
        df_valid[lbl] = label_mat[:, j].astype(int)
    df_valid["num_labels"] = label_mat.sum(axis=1).astype(int)
    df_valid["is_no_finding"] = (df_valid["num_labels"] == 0).astype(int)
    df_valid["image_width"] = widths
    df_valid["image_height"] = heights
    df_valid["image_relpath"] = [
        str(image_index[name].as_posix()) for name in df_valid[COL_IMAGE]
    ]

    # Patient-level duplicate / repeat-scan stats
    patient_counts = df_valid[COL_PATIENT].value_counts()
    unique_patients = int(df_valid[COL_PATIENT].nunique())
    patients_with_multiple_scans = int((patient_counts > 1).sum())

    # Orphan images on disk not listed in metadata
    listed_set = set(df_full[COL_IMAGE].astype(str))
    orphan_images = sorted(set(image_index.keys()) - listed_set)

    # Class distribution
    class_distribution = {
        lbl: {
            "count": int(df_valid[lbl].sum()),
            "prevalence_pct": round(100.0 * float(df_valid[lbl].mean()), 3),
        }
        for lbl in LABELS
    }
    no_finding_count = int(df_valid["is_no_finding"].sum())

    removed_during_validation = (
        duplicate_image_ids + len(invalid_label_rows) + len(corrupted_files)
    )

    report: dict[str, Any] = {
        "metadata_csv": str(meta_path.as_posix()),
        "image_root": str(root_path.as_posix()),
        "official_metadata_total_rows": total_metadata_rows,
        "extracted_image_files_on_disk": extracted_image_files,
        "orphan_images_not_in_metadata": len(orphan_images),
        "metadata_rows_without_local_image": missing_image_files_count,
        "missing_metadata_rows": missing_metadata_rows,
        "duplicate_image_ids_removed": duplicate_image_ids,
        "invalid_label_rows_removed": len(invalid_label_rows),
        "corrupted_image_files_removed": len(corrupted_files),
        "corrupted_files": corrupted_files[:50],
        "invalid_label_files": invalid_label_rows[:50],
        "total_removed_from_local_subset": removed_during_validation,
        "valid_images": len(df_valid),
        "unique_patients": unique_patients,
        "patients_with_multiple_images": patients_with_multiple_scans,
        "avg_images_per_patient": round(len(df_valid) / max(unique_patients, 1), 3),
        "max_images_per_patient": int(patient_counts.max()) if len(patient_counts) else 0,
        "storage_size_mb": round(storage_bytes / (1024 * 1024), 2),
        "storage_size_gb": round(storage_bytes / (1024 ** 3), 3),
        "image_dimensions": {
            "unique_dimensions": dict(dim_counter.most_common(10)),
            "width_min": min(widths) if widths else 0,
            "width_max": max(widths) if widths else 0,
            "height_min": min(heights) if heights else 0,
            "height_max": max(heights) if heights else 0,
        },
        "no_finding": {
            "count": no_finding_count,
            "prevalence_pct": round(100.0 * no_finding_count / max(len(df_valid), 1), 3),
        },
        "class_distribution": class_distribution,
    }

    out_csv = Path(out_filtered_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_valid.to_csv(out_csv, index=False)

    out_json = Path(out_report_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate NIH ChestX-ray14 local subset.")
    parser.add_argument("--metadata", default="data/raw/Data_Entry_2017_v2020.csv")
    parser.add_argument("--image_root", default="data/raw")
    parser.add_argument("--out_csv", default="data/processed/filtered_metadata.csv")
    parser.add_argument("--out_report", default="data/processed/dataset_validation.json")
    args = parser.parse_args()
    report = validate_dataset(args.metadata, args.image_root, args.out_csv, args.out_report)
    print(json.dumps({
        "valid_images": report["valid_images"],
        "unique_patients": report["unique_patients"],
        "corrupted_removed": report["corrupted_image_files_removed"],
        "storage_gb": report["storage_size_gb"],
    }, indent=2))


if __name__ == "__main__":
    main()
