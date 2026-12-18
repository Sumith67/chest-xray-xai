"""Evaluation and comparison visualizations (ROC, PR, Confusion Matrices, Bar & Loss Plots)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.data.preprocessing import LABELS

COLORS = {
    "custom_cnn": "#f97316",
    "resnet50": "#0ea5e9",
    "densenet121": "#10b981",
}


def plot_roc_curves(
    preds_by_model: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """14-panel ROC curve comparison across all models."""
    fig, axes = plt.subplots(4, 4, figsize=(16, 14))
    axes_flat = axes.ravel()
    for i, lbl in enumerate(LABELS):
        ax = axes_flat[i]
        ax.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=0.9)
        for arch, (y_true, y_prob) in preds_by_model.items():
            yt, yp = y_true[:, i], y_prob[:, i]
            if len(np.unique(yt)) == 2:
                fpr, tpr, _ = roc_curve(yt, yp)
                auc = roc_auc_score(yt, yp)
                ax.plot(fpr, tpr, label=f"{arch} ({auc:.2f})", color=COLORS.get(arch), linewidth=1.6)
            else:
                ax.text(0.5, 0.5, "Undefined\n(single class)", ha="center", va="center", fontsize=8)
        ax.set_title(lbl, fontsize=10, fontweight="bold")
        ax.set_xlabel("FPR", fontsize=8)
        ax.set_ylabel("TPR", fontsize=8)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="lower right")
    for j in range(len(LABELS), len(axes_flat)):
        axes_flat[j].axis("off")
    fig.suptitle("Per-Class ROC Curves — Test Set Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pr_curves(
    preds_by_model: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """14-panel Precision-Recall curve comparison across all models."""
    fig, axes = plt.subplots(4, 4, figsize=(16, 14))
    axes_flat = axes.ravel()
    for i, lbl in enumerate(LABELS):
        ax = axes_flat[i]
        for arch, (y_true, y_prob) in preds_by_model.items():
            yt, yp = y_true[:, i], y_prob[:, i]
            if len(np.unique(yt)) == 2:
                prec, rec, _ = precision_recall_curve(yt, yp)
                ap = average_precision_score(yt, yp)
                ax.plot(rec, prec, label=f"{arch} ({ap:.2f})", color=COLORS.get(arch), linewidth=1.6)
            else:
                ax.text(0.5, 0.5, "Undefined\n(single class)", ha="center", va="center", fontsize=8)
        ax.set_title(lbl, fontsize=10, fontweight="bold")
        ax.set_xlabel("Recall", fontsize=8)
        ax.set_ylabel("Precision", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper right")
    for j in range(len(LABELS), len(axes_flat)):
        axes_flat[j].axis("off")
    fig.suptitle("Per-Class Precision-Recall Curves — Test Set Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(
    cms: dict[str, dict[str, int]],
    arch: str,
    out_path: Path,
) -> None:
    """14-panel 2x2 confusion matrix grid for a single model (validation-tuned thresholds)."""
    fig, axes = plt.subplots(4, 4, figsize=(15, 13))
    axes_flat = axes.ravel()
    for i, lbl in enumerate(LABELS):
        ax = axes_flat[i]
        cm = cms[lbl]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for r in range(2):
            for c in range(2):
                val = mat[r, c]
                color = "white" if val > mat.max() * 0.55 else "black"
                ax.text(c, r, str(val), ha="center", va="center", color=color, fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8)
        ax.set_yticklabels(["True 0", "True 1"], fontsize=8)
        ax.set_title(lbl, fontsize=10, fontweight="bold")
    for j in range(len(LABELS), len(axes_flat)):
        axes_flat[j].axis("off")
    fig.suptitle(f"Per-Class Confusion Matrices — {arch} (Validation-Tuned Thresholds)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_per_class_bar_comparison(
    metrics_by_model: dict[str, pd.DataFrame],
    metric_col: str,
    title: str,
    out_path: Path,
) -> None:
    """Grouped bar chart comparing models across all 14 diseases for a given metric."""
    arches = list(metrics_by_model.keys())
    x = np.arange(len(LABELS))
    width = 0.8 / max(len(arches), 1)

    fig, ax = plt.subplots(figsize=(15, 5.5))
    for k, arch in enumerate(arches):
        df = metrics_by_model[arch].set_index("disease")
        vals = [float(df.loc[lbl, metric_col]) if lbl in df.index else np.nan for lbl in LABELS]
        vals_plot = [0.0 if np.isnan(v) else v for v in vals]
        offset = (k - (len(arches) - 1) / 2.0) * width
        ax.bar(x + offset, vals_plot, width=width, label=arch, color=COLORS.get(arch))

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel(metric_col.upper())
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_macro_model_comparison(comparison_df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart comparing macro metrics across models (tuned vs default 0.5)."""
    metrics = ["macro_roc_auc", "macro_pr_auc", "macro_f1_tuned", "macro_f1_default_0.5", "macro_sensitivity_tuned", "macro_specificity_tuned"]
    labels_pretty = ["ROC-AUC", "PR-AUC", "F1 (Tuned)", "F1 (0.5)", "Sensitivity", "Specificity"]
    arches = comparison_df["model"].tolist()
    x = np.arange(len(metrics))
    width = 0.8 / max(len(arches), 1)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    for k, arch in enumerate(arches):
        row = comparison_df[comparison_df["model"] == arch].iloc[0]
        vals = [float(row[m]) for m in metrics]
        offset = (k - (len(arches) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=arch, color=COLORS.get(arch))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_pretty, fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Macro Score")
    ax.set_title("Model Comparison — Macro Test Metrics", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_loss_comparisons(
    histories_by_model: dict[str, pd.DataFrame],
    out_train_path: Path,
    out_val_path: Path,
) -> None:
    """Save training loss comparison and validation loss comparison plots."""
    for col, title, out_p in [
        ("train_loss", "Training Loss Comparison Across Models", out_train_path),
        ("val_loss", "Validation Loss Comparison Across Models", out_val_path),
    ]:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        for arch, hdf in histories_by_model.items():
            ax.plot(hdf["epoch"], hdf[col], marker="o", label=arch, color=COLORS.get(arch), linewidth=2.0)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Weighted BCE Loss")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=150)
        plt.close(fig)
