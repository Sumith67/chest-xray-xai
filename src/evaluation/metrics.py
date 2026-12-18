"""Multi-label evaluation metrics, validation-only threshold tuning, and confusion matrices."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def optimize_thresholds_on_validation(
    y_val: np.ndarray,
    p_val: np.ndarray,
    method: str = "f1",
    default: float = 0.5,
) -> np.ndarray:
    """Tune per-class probability thresholds strictly using validation predictions."""
    n_classes = y_val.shape[1]
    thresholds = np.full(n_classes, default, dtype=np.float64)
    for c in range(n_classes):
        yt = y_val[:, c]
        yp = p_val[:, c]
        if len(np.unique(yt)) < 2:
            continue
        if method == "f1":
            prec, rec, thr = precision_recall_curve(yt, yp)
            if len(thr) == 0:
                continue
            f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
            best_idx = int(np.argmax(f1s))
            thresholds[c] = float(np.clip(thr[best_idx], 0.05, 0.95))
        else:
            # Grid search maximizing Youden's J (sensitivity + specificity - 1)
            grid = np.linspace(0.05, 0.95, 91)
            best_j, best_t = -2.0, default
            for t in grid:
                pred = (yp >= t).astype(int)
                tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
                sens = tp / max(tp + fn, 1)
                spec = tn / max(tn + fp, 1)
                j = sens + spec - 1.0
                if j > best_j:
                    best_j, best_t = j, float(t)
            thresholds[c] = best_t
    return thresholds


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    labels: list[str],
    thresholds: np.ndarray | float = 0.5,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Compute ROC-AUC, PR-AUC, Precision, Recall, Sensitivity, Specificity, F1, and CM."""
    if np.isscalar(thresholds):
        thr_arr = np.full(len(labels), float(thresholds), dtype=np.float64)
    else:
        thr_arr = np.asarray(thresholds, dtype=np.float64)

    rows: list[dict[str, Any]] = []
    cms: dict[str, dict[str, int]] = {}

    for i, lbl in enumerate(labels):
        yt = y_true[:, i].astype(int)
        yp = y_prob[:, i]
        t = float(thr_arr[i])
        yhat = (yp >= t).astype(int)

        n_pos = int(yt.sum())
        n_neg = int(len(yt) - n_pos)
        both_present = n_pos > 0 and n_neg > 0

        roc_auc = float(roc_auc_score(yt, yp)) if both_present else float("nan")
        pr_auc = float(average_precision_score(yt, yp)) if both_present else float("nan")

        tn, fp, fn, tp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()
        cms[lbl] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

        precision = float(precision_score(yt, yhat, zero_division=0))
        recall = float(recall_score(yt, yhat, zero_division=0))
        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
        f1 = float(f1_score(yt, yhat, zero_division=0))

        rows.append({
            "disease": lbl,
            "support_pos": n_pos,
            "support_neg": n_neg,
            "threshold": round(t, 4),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "precision": precision,
            "recall": recall,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "f1": f1,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "auc_defined": both_present,
        })

    df = pd.DataFrame(rows)
    macro_row = {
        "disease": "MACRO_AVG",
        "support_pos": int(df["support_pos"].sum()),
        "support_neg": int(df["support_neg"].sum()),
        "threshold": float(np.nanmean(df["threshold"])),
        "roc_auc": float(np.nanmean(df["roc_auc"])),
        "pr_auc": float(np.nanmean(df["pr_auc"])),
        "precision": float(np.nanmean(df["precision"])),
        "recall": float(np.nanmean(df["recall"])),
        "sensitivity": float(np.nanmean(df["sensitivity"])),
        "specificity": float(np.nanmean(df["specificity"])),
        "f1": float(np.nanmean(df["f1"])),
        "tp": int(df["tp"].sum()),
        "fp": int(df["fp"].sum()),
        "fn": int(df["fn"].sum()),
        "tn": int(df["tn"].sum()),
        "auc_defined": int(df["auc_defined"].sum()),
    }
    df = pd.concat([df, pd.DataFrame([macro_row])], ignore_index=True)
    return df, cms
