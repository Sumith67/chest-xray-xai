"""Metadata parsing and patient-level train/val/test splitting.

ChestX-ray14 contains ~112k images from ~31k patients, many with multiple
follow-up scans. Splitting by *image* leaks near-identical scans of the same
patient across splits and inflates test metrics, so every split here is done by
``Patient ID`` and verified to be disjoint.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cxr.constants import COL_IMAGE, COL_LABELS, COL_PATIENT, LABELS


def load_metadata(csv_path: str | Path) -> pd.DataFrame:
    """Load Data_Entry_2017.csv and add one binary column per pathology."""
    df = pd.read_csv(csv_path)
    missing = {COL_IMAGE, COL_LABELS, COL_PATIENT} - set(df.columns)
    if missing:
        raise ValueError(f"Metadata file is missing columns: {sorted(missing)}")
    df = df[[c for c in df.columns if not c.startswith("Unnamed")]].copy()
    return add_label_columns(df)


def add_label_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Expand the pipe-separated ``Finding Labels`` column into 14 binary columns."""
    findings = df[COL_LABELS].fillna("").str.split("|")
    for label in LABELS:
        df[label] = findings.apply(lambda f, lbl=label: int(lbl in f)).astype(np.int8)
    return df


def label_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[LABELS].to_numpy(dtype=np.float32)


def _split_patients(patients: np.ndarray, frac: float, rng: np.random.Generator):
    patients = rng.permutation(patients)
    n_holdout = int(round(len(patients) * frac))
    return set(patients[n_holdout:]), set(patients[:n_holdout])


def patient_level_split(
    df: pd.DataFrame,
    val_frac: float = 0.1,
    test_frac: float = 0.2,
    seed: int = 42,
    official_test_list: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split images into train/val/test so that no patient appears in two splits.

    If ``official_test_list`` (NIH ``test_list.txt``) is given, it defines the
    test set (it is already patient-disjoint) and val is carved out of the
    remaining patients. Otherwise patients are randomly assigned.
    """
    rng = np.random.default_rng(seed)

    if official_test_list is not None:
        test_images = set(Path(official_test_list).read_text().split())
        is_test = df[COL_IMAGE].isin(test_images)
        test_df, rest = df[is_test], df[~is_test]
        # Drop any patient that also appears in the test set (defensive).
        rest = rest[~rest[COL_PATIENT].isin(set(test_df[COL_PATIENT]))]
        val_share = val_frac / max(1e-8, 1.0 - test_frac)
        train_p, val_p = _split_patients(rest[COL_PATIENT].unique(), val_share, rng)
        train_df = rest[rest[COL_PATIENT].isin(train_p)]
        val_df = rest[rest[COL_PATIENT].isin(val_p)]
    else:
        patients = df[COL_PATIENT].unique()
        rest_p, test_p = _split_patients(patients, test_frac, rng)
        val_share = val_frac / max(1e-8, 1.0 - test_frac)
        train_p, val_p = _split_patients(np.array(sorted(rest_p)), val_share, rng)
        train_df = df[df[COL_PATIENT].isin(train_p)]
        val_df = df[df[COL_PATIENT].isin(val_p)]
        test_df = df[df[COL_PATIENT].isin(test_p)]

    assert_no_patient_leakage(train_df, val_df, test_df)
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def assert_no_patient_leakage(*splits: pd.DataFrame) -> None:
    """Raise if any patient ID appears in more than one split."""
    seen: dict[int, int] = {}
    for i, split in enumerate(splits):
        for pid in split[COL_PATIENT].unique():
            if pid in seen and seen[pid] != i:
                raise AssertionError(
                    f"Patient {pid} appears in split {seen[pid]} and split {i}"
                )
            seen[pid] = i


def split_summary(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per-split image/patient counts and label prevalence (%)."""
    rows = {}
    for name, d in splits.items():
        row = {"images": len(d), "patients": d[COL_PATIENT].nunique()}
        row.update({lbl: round(100 * d[lbl].mean(), 2) for lbl in LABELS})
        rows[name] = row
    return pd.DataFrame(rows).T
