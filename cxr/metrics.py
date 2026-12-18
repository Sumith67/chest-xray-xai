"""Evaluation metrics and decision-threshold optimisation.

Thresholds are tuned per class on the *validation* set and then frozen for the
test set and the API, so reported test metrics are not optimistically biased.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def _has_both_classes(y: np.ndarray) -> bool:
    return 0 < y.sum() < len(y)


def optimize_thresholds(
    y_true: np.ndarray, y_prob: np.ndarray, method: str = "f1"
) -> np.ndarray:
    """Per-class threshold maximising F1 (``f1``) or Youden's J (``youden``)."""
    n_classes = y_true.shape[1]
    thresholds = np.full(n_classes, 0.5, dtype=np.float64)
    for c in range(n_classes):
        yt, yp = y_true[:, c], y_prob[:, c]
        if not _has_both_classes(yt):
            continue
        if method == "f1":
            prec, rec, thr = precision_recall_curve(yt, yp)
            f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
            # precision_recall_curve returns len(thr) + 1 points
            thresholds[c] = thr[int(np.argmax(f1[:-1]))]
        elif method == "youden":
            fpr, tpr, thr = roc_curve(yt, yp)
            j = tpr - fpr
            idx = int(np.argmax(j[1:])) + 1  # skip the +inf threshold
            thresholds[c] = thr[idx]
        else:
            raise ValueError(f"Unknown threshold method '{method}'")
    return thresholds


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    labels: list[str],
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Per-class ROC-AUC, PR-AUC, sensitivity, specificity, precision and F1.

    Returns a DataFrame indexed by class with an extra ``macro`` row (mean over
    classes with defined values).
    """
    if thresholds is None:
        thresholds = np.full(len(labels), 0.5)
    rows = []
    for c, name in enumerate(labels):
        yt, yp = y_true[:, c].astype(int), y_prob[:, c]
        pred = (yp >= thresholds[c]).astype(int)
        tp = int(((pred == 1) & (yt == 1)).sum())
        tn = int(((pred == 0) & (yt == 0)).sum())
        fp = int(((pred == 1) & (yt == 0)).sum())
        fn = int(((pred == 0) & (yt == 1)).sum())
        both = _has_both_classes(yt)
        rows.append(
            {
                "class": name,
                "support": int(yt.sum()),
                "prevalence": yt.mean(),
                "roc_auc": roc_auc_score(yt, yp) if both else np.nan,
                "pr_auc": average_precision_score(yt, yp) if both else np.nan,
                "threshold": float(thresholds[c]),
                "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                "specificity": tn / (tn + fp) if tn + fp else np.nan,
                "precision": tp / (tp + fp) if tp + fp else 0.0,
                "f1": f1_score(yt, pred, zero_division=0),
            }
        )
    df = pd.DataFrame(rows).set_index("class")
    macro = df.drop(columns=["support"]).mean(numeric_only=True)
    macro["support"] = df["support"].sum()
    df.loc["macro"] = macro
    return df


def macro_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    aucs = [
        roc_auc_score(y_true[:, c], y_prob[:, c])
        for c in range(y_true.shape[1])
        if _has_both_classes(y_true[:, c])
    ]
    return float(np.mean(aucs)) if aucs else float("nan")
