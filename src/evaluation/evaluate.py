"""Full model evaluation, validation threshold optimization, and multi-model comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from models import ARCHITECTURES, count_parameters
from src.data.dataset import ChestXrayDataset, index_images
from src.data.preprocessing import LABELS
from src.data.splitting import assert_no_patient_overlap
from src.evaluation.metrics import compute_per_class_metrics, optimize_thresholds_on_validation
from src.evaluation.visualization import (
    plot_confusion_matrices,
    plot_loss_comparisons,
    plot_macro_model_comparison,
    plot_per_class_bar_comparison,
    plot_pr_curves,
    plot_roc_curves,
)
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.seed import get_device, load_config


@torch.no_grad()
def predict_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        ys.append(y.numpy())
        ps.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(ys, axis=0), np.concatenate(ps, axis=0)


def evaluate_all_models(config_path: str | Path = "configs/config.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    device = get_device(cfg["project"].get("device", "auto"))

    splits_dir = Path(cfg["dataset"]["splits_dir"])
    raw_dir = Path(cfg["dataset"]["raw_dir"])
    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")
    assert_no_patient_overlap(train_df, val_df, test_df)

    img_index = index_images(raw_dir)
    ckpt_root = Path(cfg["evaluation"]["checkpoints_dir"])
    metrics_dir = Path(cfg["evaluation"]["metrics_dir"])
    plots_dir = Path(cfg["evaluation"]["plots_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    default_thr = float(cfg["evaluation"].get("default_threshold", 0.5))
    thr_method = str(cfg["evaluation"].get("threshold_metric", "f1"))
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["training"]["num_workers"])

    preds_by_model: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    metrics_tuned_by_model: dict[str, pd.DataFrame] = {}
    histories_by_model: dict[str, pd.DataFrame] = {}
    comparison_rows: list[dict[str, Any]] = []
    all_thresholds: dict[str, dict[str, float]] = {}
    all_cms: dict[str, Any] = {}

    for arch in ARCHITECTURES:
        ckpt_path = ckpt_root / arch / "best.pt"
        if not ckpt_path.exists():
            print(f"[eval] Skipping {arch}: checkpoint not found at {ckpt_path}")
            continue

        model, meta = load_checkpoint(ckpt_path, device)
        img_size = int(meta.get("image_size", cfg["dataset"]["image_size"]))
        clahe = bool(meta.get("clahe", True))

        val_ds = ChestXrayDataset(val_df, img_index, image_size=img_size, clahe=clahe, train=False)
        test_ds = ChestXrayDataset(test_df, img_index, image_size=img_size, clahe=clahe, train=False)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        print(f"[eval] Evaluating {arch} on val ({len(val_ds)}) & untouched test ({len(test_ds)})...")
        y_val, p_val = predict_loader(model, val_loader, device)
        thresholds = optimize_thresholds_on_validation(y_val, p_val, method=thr_method, default=default_thr)

        # Persist validation-optimized thresholds inside the checkpoint for deployment
        meta["thresholds"] = thresholds.tolist()
        meta["threshold_method"] = thr_method
        save_checkpoint(ckpt_path, model, **meta)
        all_thresholds[arch] = {lbl: round(float(t), 4) for lbl, t in zip(LABELS, thresholds)}

        y_test, p_test = predict_loader(model, test_loader, device)
        preds_by_model[arch] = (y_test, p_test)
        np.savez_compressed(metrics_dir / f"{arch}_test_predictions.npz", y_true=y_test, y_prob=p_test)

        df_tuned, cms_tuned = compute_per_class_metrics(y_test, p_test, LABELS, thresholds)
        df_default, cms_default = compute_per_class_metrics(y_test, p_test, LABELS, default_thr)

        df_tuned.to_csv(metrics_dir / f"{arch}_metrics.csv", index=False)
        df_default.to_csv(metrics_dir / f"{arch}_metrics_default_0.5.csv", index=False)
        metrics_tuned_by_model[arch] = df_tuned
        all_cms[arch] = {"tuned": cms_tuned, "default_0.5": cms_default}
        plot_confusion_matrices(cms_tuned, arch, plots_dir / f"confusion_matrices_{arch}.png")

        hist_path = ckpt_root / arch / "history.csv"
        if hist_path.exists():
            histories_by_model[arch] = pd.read_csv(hist_path)

        train_sum_path = ckpt_root / arch / "train_summary.json"
        train_sum = json.loads(train_sum_path.read_text(encoding="utf-8")) if train_sum_path.exists() else {}

        macro_t = df_tuned[df_tuned["disease"] == "MACRO_AVG"].iloc[0]
        macro_d = df_default[df_default["disease"] == "MACRO_AVG"].iloc[0]
        comparison_rows.append({
            "model": arch,
            "parameters_m": round(count_parameters(model) / 1e6, 2),
            "best_epoch": int(train_sum.get("best_epoch", meta.get("best_epoch", -1))),
            "best_val_loss": round(float(train_sum.get("best_val_loss", meta.get("best_val_loss", float("nan")))), 4),
            "val_macro_roc_auc": round(float(train_sum.get("best_val_macro_auc", meta.get("best_val_macro_auc", float("nan")))), 4),
            "train_seconds": round(float(train_sum.get("training_duration_seconds", float("nan"))), 1),
            "macro_roc_auc": round(float(macro_t["roc_auc"]), 4),
            "macro_pr_auc": round(float(macro_t["pr_auc"]), 4),
            "macro_precision_tuned": round(float(macro_t["precision"]), 4),
            "macro_recall_tuned": round(float(macro_t["recall"]), 4),
            "macro_sensitivity_tuned": round(float(macro_t["sensitivity"]), 4),
            "macro_specificity_tuned": round(float(macro_t["specificity"]), 4),
            "macro_f1_tuned": round(float(macro_t["f1"]), 4),
            "macro_f1_default_0.5": round(float(macro_d["f1"]), 4),
            "macro_sensitivity_default_0.5": round(float(macro_d["sensitivity"]), 4),
            "macro_specificity_default_0.5": round(float(macro_d["specificity"]), 4),
        })

    comparison_df = pd.DataFrame(comparison_rows).sort_values("macro_roc_auc", ascending=False).reset_index(drop=True)
    comparison_df.to_csv(metrics_dir / "model_comparison.csv", index=False)
    (metrics_dir / "model_comparison.json").write_text(
        json.dumps(comparison_df.to_dict(orient="records"), indent=2), encoding="utf-8"
    )
    (metrics_dir / "validation_thresholds.json").write_text(
        json.dumps(all_thresholds, indent=2), encoding="utf-8"
    )
    (metrics_dir / "confusion_matrices.json").write_text(
        json.dumps(all_cms, indent=2), encoding="utf-8"
    )
    (metrics_dir / "evaluation_config.json").write_text(
        json.dumps({
            "config_path": str(config_path),
            "device": str(device),
            "default_threshold": default_thr,
            "threshold_metric": thr_method,
            "val_samples": len(val_df),
            "test_samples": len(test_df),
            "models_evaluated": list(preds_by_model.keys()),
        }, indent=2),
        encoding="utf-8",
    )

    # Generate all required comparison plots
    if preds_by_model:
        plot_roc_curves(preds_by_model, plots_dir / "roc_curves.png")
        plot_pr_curves(preds_by_model, plots_dir / "pr_curves.png")
        plot_per_class_bar_comparison(
            metrics_tuned_by_model, "roc_auc", "Per-Class Test ROC-AUC Comparison", plots_dir / "per_class_roc_auc.png"
        )
        plot_per_class_bar_comparison(
            metrics_tuned_by_model, "pr_auc", "Per-Class Test PR-AUC Comparison", plots_dir / "per_class_pr_auc.png"
        )
        plot_per_class_bar_comparison(
            metrics_tuned_by_model, "f1", "Per-Class Test F1 Comparison (Validation-Tuned Thresholds)", plots_dir / "per_class_f1.png"
        )
        plot_macro_model_comparison(comparison_df, plots_dir / "model_comparison.png")
    if histories_by_model:
        plot_loss_comparisons(
            histories_by_model,
            plots_dir / "training_loss_comparison.png",
            plots_dir / "validation_loss_comparison.png",
        )

    # Generate Markdown comparison report
    best_model = comparison_df.iloc[0]["model"] if len(comparison_df) else "N/A"
    md_lines = [
        "# Model Evaluation and Comparison Report",
        "",
        f"Evaluated on the untouched patient-disjoint test split ({len(test_df)} real NIH ChestX-ray14 images). "
        f"Per-class thresholds were optimized strictly on the validation split ({len(val_df)} images) using `{thr_method}`.",
        "",
        "## Macro Comparison Summary",
        "",
        comparison_df.to_markdown(index=False),
        "",
        f"**Top-performing model by Test Macro ROC-AUC:** `{best_model}`",
        "",
        "## Per-Class ROC-AUC Across Models",
        "",
    ]
    per_cls_rows = []
    for lbl in LABELS:
        r = {"Disease": lbl}
        for arch, dfm in metrics_tuned_by_model.items():
            sub = dfm[dfm["disease"] == lbl].iloc[0]
            r[f"{arch} ROC-AUC"] = f"{sub['roc_auc']:.4f}" if pd.notna(sub["roc_auc"]) else "N/A"
            r[f"{arch} F1"] = f"{sub['f1']:.4f}"
        per_cls_rows.append(r)
    md_lines.append(pd.DataFrame(per_cls_rows).to_markdown(index=False))
    md_lines.append("")
    (metrics_dir / "model_comparison.md").write_text("\n".join(md_lines), encoding="utf-8")

    print("\n=== MODEL COMPARISON SUMMARY ===")
    print(comparison_df.to_string(index=False))
    return comparison_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all trained chest X-ray models.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    evaluate_all_models(args.config)


if __name__ == "__main__":
    main()
