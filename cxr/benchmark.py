"""Benchmark several trained models on the same held-out test set.

    python -m cxr.benchmark --runs outputs/resnet50 outputs/densenet121 outputs/custom_cnn

Each run directory must contain ``best.pt`` (written by ``cxr.train``). Test
predictions are recomputed unless ``--use_cached`` is passed, in which case the
``test_predictions.npz`` saved at the end of training is reused.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from cxr.data.dataset import ChestXrayDataset, index_images  # noqa: E402
from cxr.metrics import compute_metrics  # noqa: E402
from cxr.models import count_parameters  # noqa: E402
from cxr.utils import get_device, load_checkpoint, predict_loader  # noqa: E402

METRICS = ("roc_auc", "pr_auc", "sensitivity", "specificity", "f1")


def _curve_grid(results: dict, labels: list[str], kind: str, out: Path) -> None:
    cols = 5
    rows = int(np.ceil(len(labels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows))
    for c, (ax, name) in enumerate(zip(axes.flat, labels)):
        for model_name, r in results.items():
            yt, yp = r["y_true"][:, c], r["y_prob"][:, c]
            if not (0 < yt.sum() < len(yt)):
                continue
            if kind == "roc":
                x, y, _ = roc_curve(yt, yp)
                score = r["report"].loc[name, "roc_auc"]
            else:
                y, x, _ = precision_recall_curve(yt, yp)
                score = r["report"].loc[name, "pr_auc"]
            ax.plot(x, y, lw=1.4, label=f"{model_name} ({score:.3f})")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "k--", lw=0.7)
            ax.set_xlabel("FPR"), ax.set_ylabel("TPR")
        else:
            ax.set_xlabel("Recall"), ax.set_ylabel("Precision")
        ax.set_title(name, fontsize=10)
        ax.legend(fontsize=7, loc="lower right" if kind == "roc" else "upper right")
    for ax in list(axes.flat)[len(labels):]:
        ax.axis("off")
    fig.suptitle("ROC curves" if kind == "roc" else "Precision-Recall curves", fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _bar_chart(table: pd.DataFrame, metric: str, out: Path) -> None:
    ax = table.plot.bar(figsize=(14, 5), width=0.8)
    ax.set_ylabel(metric)
    ax.set_title(f"Per-class {metric} by model")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def benchmark(runs: list[str], splits_dir: str, image_root: str, out_dir: str,
              batch_size: int = 32, num_workers: int = 4, use_cached: bool = False) -> pd.DataFrame:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    test_df, index = None, None  # loaded lazily, only if inference is needed

    results, labels = {}, None
    for run in runs:
        run = Path(run)
        model, meta = load_checkpoint(run / "best.pt", device)
        name = run.name
        labels = meta["labels"]
        cache = run / "test_predictions.npz"
        if use_cached and cache.exists():
            data = np.load(cache)
            y_true, y_prob = data["y_true"], data["y_prob"]
        else:
            if test_df is None:
                test_df = pd.read_csv(Path(splits_dir) / "test.csv")
                index = index_images(image_root)
            ds = ChestXrayDataset(test_df, index, image_size=meta["image_size"], clahe=meta["clahe"])
            loader = DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
            y_true, y_prob = predict_loader(model, loader, device)
        report = compute_metrics(y_true, y_prob, labels, np.asarray(meta["thresholds"]))
        report.to_csv(out / f"metrics_{name}.csv")
        results[name] = {"y_true": y_true, "y_prob": y_prob, "report": report,
                         "params": count_parameters(model), "arch": meta["arch"]}
        print(f"[benchmark] {name}: macro ROC-AUC={report.loc['macro', 'roc_auc']:.4f}")

    summary = pd.DataFrame(
        {name: {"arch": r["arch"], "params_M": round(r["params"] / 1e6, 2),
                **{m: r["report"].loc["macro", m] for m in METRICS}}
         for name, r in results.items()}
    ).T
    summary.to_csv(out / "summary.csv")

    per_class = {}
    for m in METRICS:
        table = pd.DataFrame({n: r["report"].loc[labels, m] for n, r in results.items()})
        table.to_csv(out / f"per_class_{m}.csv")
        per_class[m] = table
    _bar_chart(per_class["roc_auc"], "ROC-AUC", out / "per_class_roc_auc.png")
    _bar_chart(per_class["pr_auc"], "PR-AUC", out / "per_class_pr_auc.png")
    _curve_grid(results, labels, "roc", out / "roc_curves.png")
    _curve_grid(results, labels, "pr", out / "pr_curves.png")

    md = ["# Model benchmark (held-out, patient-disjoint test set)\n",
          "## Macro-averaged metrics\n", summary.to_markdown(floatfmt=".4f"), "\n"]
    for m in METRICS:
        md += [f"## Per-class {m}\n", per_class[m].to_markdown(floatfmt=".4f"), "\n"]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(summary.to_string())
    print(f"[benchmark] report -> {out / 'report.md'}")
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run directories containing best.pt")
    p.add_argument("--splits_dir", default="data/splits")
    p.add_argument("--image_root", default="data/raw")
    p.add_argument("--out_dir", default="outputs/benchmark")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--use_cached", action="store_true")
    a = p.parse_args(argv)
    benchmark(a.runs, a.splits_dir, a.image_root, a.out_dir, a.batch_size, a.num_workers, a.use_cached)


if __name__ == "__main__":
    main()
