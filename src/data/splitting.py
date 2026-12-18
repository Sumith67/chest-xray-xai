"""Patient-level multi-label stratified data splitting with leakage assertions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.preprocessing import COL_PATIENT, LABELS


def assert_no_patient_overlap(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Strictly assert zero patient overlap across train, val, and test splits."""
    train_p = set(train_df[COL_PATIENT].unique())
    val_p = set(val_df[COL_PATIENT].unique())
    test_p = set(test_df[COL_PATIENT].unique())

    tv = train_p & val_p
    tt = train_p & test_p
    vt = val_p & test_p
    assert len(tv) == 0, f"Patient leakage between train and val: {len(tv)} patients"
    assert len(tt) == 0, f"Patient leakage between train and test: {len(tt)} patients"
    assert len(vt) == 0, f"Patient leakage between val and test: {len(vt)} patients"


def patient_level_multilabel_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Greedy iterative multi-label stratification at the Patient ID level.

    Assigns whole patients (never individual images) to train/val/test while
    preserving rare-class prevalence and overall image proportions.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, "Ratios must sum to 1.0"
    rng = np.random.default_rng(seed)

    # Aggregate per-patient image count and per-class positive counts
    grouped = df.groupby(COL_PATIENT)[LABELS].sum()
    patient_sizes = df.groupby(COL_PATIENT).size()
    patient_ids = grouped.index.to_numpy()

    total_images = float(len(df))
    total_pos = grouped.sum(axis=0).to_numpy(dtype=np.float64)
    ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    target_images = total_images * ratios
    target_pos = np.outer(ratios, total_pos)  # (3, C)

    # Order patients: prioritize patients carrying rarest diseases first, with seeded tie-break
    class_rarity = 1.0 / np.maximum(total_pos, 1.0)
    pos_matrix = grouped.to_numpy(dtype=np.float64)
    rarity_score = (pos_matrix > 0).astype(np.float64) @ class_rarity
    jitter = rng.uniform(0.0, 1e-6, size=len(patient_ids))
    order = np.argsort(-(rarity_score + jitter))

    cur_images = np.zeros(3, dtype=np.float64)
    cur_pos = np.zeros((3, len(LABELS)), dtype=np.float64)
    buckets: list[list[Any]] = [[], [], []]

    for idx in order:
        pid = patient_ids[idx]
        p_size = float(patient_sizes.loc[pid])
        p_vec = pos_matrix[idx]

        # Score each split by how much adding this patient reduces normalized deficit
        best_split = 0
        best_cost = float("inf")
        for s in range(3):
            new_img = cur_images[s] + p_size
            img_err = abs(new_img - target_images[s]) / max(target_images[s], 1.0)
            if p_vec.sum() > 0:
                active = p_vec > 0
                rem = target_pos[s, active] - cur_pos[s, active]
                # Prefer split with largest remaining need for the patient's active labels
                need_term = -np.mean(rem / np.maximum(target_pos[s, active], 1.0))
            else:
                need_term = 0.0
            # Penalize overshooting split image quota
            overshoot = max(0.0, new_img - target_images[s]) / max(target_images[s], 1.0)
            cost = 0.6 * img_err + 1.5 * overshoot + 0.8 * need_term
            if cost < best_cost:
                best_cost = cost
                best_split = s

        buckets[best_split].append(pid)
        cur_images[best_split] += p_size
        cur_pos[best_split] += p_vec

    train_df = df[df[COL_PATIENT].isin(set(buckets[0]))].reset_index(drop=True)
    val_df = df[df[COL_PATIENT].isin(set(buckets[1]))].reset_index(drop=True)
    test_df = df[df[COL_PATIENT].isin(set(buckets[2]))].reset_index(drop=True)

    assert_no_patient_overlap(train_df, val_df, test_df)
    return train_df, val_df, test_df


def create_and_save_splits(
    filtered_csv: str | Path = "data/processed/filtered_metadata.csv",
    splits_dir: str | Path = "data/splits",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    class_weight_cap: float = 15.0,
) -> dict[str, Any]:
    """Run patient-level splitting and save CSVs, split metadata, and imbalance report."""
    df = pd.read_csv(filtered_csv)
    train_df, val_df, test_df = patient_level_multilabel_split(
        df, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )

    out_dir = Path(splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    # Class imbalance report computed strictly from the training split
    n_train = len(train_df)
    imb_rows = []
    for lbl in LABELS:
        pos = int(train_df[lbl].sum())
        neg = n_train - pos
        raw_pw = float(neg / max(pos, 1))
        capped_pw = float(min(raw_pw, class_weight_cap))
        imb_rows.append({
            "disease": lbl,
            "train_positive": pos,
            "train_negative": neg,
            "train_prevalence_pct": round(100.0 * pos / max(n_train, 1), 3),
            "val_positive": int(val_df[lbl].sum()),
            "test_positive": int(test_df[lbl].sum()),
            "raw_pos_weight": round(raw_pw, 4),
            "capped_pos_weight": round(capped_pw, 4),
        })
    imb_df = pd.DataFrame(imb_rows)
    imb_df.to_csv(out_dir / "train_class_imbalance.csv", index=False)

    total_imgs = len(df)
    total_pats = int(df[COL_PATIENT].nunique())
    metadata = {
        "seed": seed,
        "target_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "patient_overlap_verified": True,
        "train_val_overlap": 0,
        "train_test_overlap": 0,
        "val_test_overlap": 0,
        "splits": {
            name: {
                "images": len(sub),
                "image_pct": round(100.0 * len(sub) / max(total_imgs, 1), 2),
                "patients": int(sub[COL_PATIENT].nunique()),
                "patient_pct": round(100.0 * sub[COL_PATIENT].nunique() / max(total_pats, 1), 2),
                "no_finding_images": int((sub[LABELS].sum(axis=1) == 0).sum()),
            }
            for name, sub in [("train", train_df), ("val", val_df), ("test", test_df)]
        },
        "per_class_positive_counts": {
            lbl: {
                "train": int(train_df[lbl].sum()),
                "val": int(val_df[lbl].sum()),
                "test": int(test_df[lbl].sum()),
            }
            for lbl in LABELS
        },
    }
    (out_dir / "split_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Create patient-disjoint NIH ChestX-ray14 splits.")
    parser.add_argument("--input", default="data/processed/filtered_metadata.csv")
    parser.add_argument("--out_dir", default="data/splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight_cap", type=float, default=15.0)
    args = parser.parse_args()
    meta = create_and_save_splits(args.input, args.out_dir, seed=args.seed, class_weight_cap=args.weight_cap)
    print(json.dumps(meta["splits"], indent=2))


if __name__ == "__main__":
    main()
