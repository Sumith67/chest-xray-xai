"""Modular training loop with two-stage fine-tuning, capped BCE weights, and early stopping."""
from __future__ import annotations

import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from models import build_model, count_parameters, get_head_parameters, set_backbone_trainable
from src.data.dataset import ChestXrayDataset, index_images
from src.data.preprocessing import LABELS, NUM_CLASSES
from src.data.splitting import assert_no_patient_overlap
from src.utils.checkpoint import save_checkpoint
from src.utils.seed import get_device, seed_everything


def compute_capped_pos_weights(labels: np.ndarray, cap: float = 15.0) -> torch.Tensor:
    """Compute per-class positive weights (#neg / #pos) strictly from training labels, capped."""
    pos = labels.sum(axis=0)
    neg = labels.shape[0] - pos
    weights = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
    weights = np.clip(weights, 1.0, cap)
    return torch.tensor(weights, dtype=torch.float32)


def compute_macro_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute macro ROC-AUC ignoring classes with only a single label in the split."""
    aucs = []
    for i in range(y_true.shape[1]):
        if len(np.unique(y_true[:, i])) == 2:
            aucs.append(roc_auc_score(y_true[:, i], y_prob[:, i]))
    return float(np.mean(aucs)) if aucs else float("nan")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run validation/test pass returning average loss, targets, and sigmoid probabilities."""
    model.eval()
    total_loss = 0.0
    total_n = 0
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * x.size(0)
        total_n += x.size(0)
        ys.append(y.cpu().numpy())
        ps.append(torch.sigmoid(logits).cpu().numpy())
    y_all = np.concatenate(ys, axis=0)
    p_all = np.concatenate(ps, axis=0)
    return total_loss / max(total_n, 1), y_all, p_all


def plot_training_curves(history_df: pd.DataFrame, arch: str, out_path: Path) -> None:
    """Save train/validation loss and validation ROC-AUC curves."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    epochs = history_df["epoch"]

    axes[0].plot(epochs, history_df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history_df["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title(f"{arch} — Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted BCE Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history_df["val_macro_auc"], marker="o", color="#0ea5e9", label="Val Macro ROC-AUC")
    axes[1].set_title(f"{arch} — Validation Macro ROC-AUC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro ROC-AUC")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


class Trainer:
    """End-to-end trainer for Custom CNN, ResNet50, and DenseNet121."""

    def __init__(self, arch: str, config: dict[str, Any], overrides: dict[str, Any] | None = None):
        self.arch = arch.lower()
        self.config = config
        self.overrides = overrides or {}
        self.seed = int(config["project"]["seed"])
        self.device = get_device(config["project"].get("device", "auto"))

        ds_cfg = config["dataset"]
        tr_cfg = config["training"]
        m_cfg = tr_cfg["models"][self.arch]

        self.splits_dir = Path(ds_cfg["splits_dir"])
        self.raw_dir = Path(ds_cfg["raw_dir"])
        self.image_size = int(self.overrides.get("image_size", ds_cfg["image_size"]))
        self.clahe = bool(ds_cfg.get("clahe", True))
        self.hflip = bool(ds_cfg.get("horizontal_flip", False))

        self.batch_size = int(self.overrides.get("batch_size", tr_cfg["batch_size"]))
        self.num_workers = int(self.overrides.get("num_workers", tr_cfg["num_workers"]))
        self.weight_decay = float(tr_cfg["weight_decay"])
        self.class_weight_cap = float(tr_cfg["class_weight_cap"])
        self.patience = int(self.overrides.get("patience", tr_cfg["early_stopping_patience"]))
        self.scheduler_factor = float(tr_cfg.get("scheduler_factor", 0.5))
        self.scheduler_patience = int(tr_cfg.get("scheduler_patience", 1))
        self.use_amp = bool(tr_cfg.get("mixed_precision", False)) and self.device.type == "cuda"

        self.pretrained = bool(self.overrides.get("pretrained", m_cfg["pretrained"]))
        self.dropout = float(m_cfg["dropout"])
        self.epochs = int(self.overrides.get("epochs", m_cfg["epochs"]))
        self.warmup_epochs = int(self.overrides.get("warmup_epochs", m_cfg["warmup_epochs"]))
        self.lr = float(self.overrides.get("lr", m_cfg["lr"]))
        self.head_lr = float(self.overrides.get("head_lr", m_cfg["head_lr"]))

        ckpt_root = Path(config["evaluation"]["checkpoints_dir"])
        self.run_dir = ckpt_root / self.arch
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir = Path(config["evaluation"]["plots_dir"])
        self.plots_dir.mkdir(parents=True, exist_ok=True)

    def _build_loaders(self) -> tuple[dict[str, ChestXrayDataset], dict[str, DataLoader]]:
        train_df = pd.read_csv(self.splits_dir / "train.csv")
        val_df = pd.read_csv(self.splits_dir / "val.csv")
        test_df = pd.read_csv(self.splits_dir / "test.csv")
        assert_no_patient_overlap(train_df, val_df, test_df)

        img_index = index_images(self.raw_dir)
        common = dict(image_index=img_index, image_size=self.image_size, clahe=self.clahe)
        datasets = {
            "train": ChestXrayDataset(train_df, train=True, horizontal_flip=self.hflip, **common),
            "val": ChestXrayDataset(val_df, train=False, **common),
            "test": ChestXrayDataset(test_df, train=False, **common),
        }
        pin = self.device.type == "cuda"
        loaders = {
            split: DataLoader(
                ds,
                batch_size=self.batch_size,
                shuffle=(split == "train"),
                num_workers=self.num_workers,
                pin_memory=pin,
                drop_last=(split == "train" and len(ds) > self.batch_size),
            )
            for split, ds in datasets.items()
        }
        return datasets, loaders

    def fit(self) -> dict[str, Any]:
        seed_everything(self.seed)
        t_start = time.time()

        datasets, loaders = self._build_loaders()
        model = build_model(
            self.arch,
            num_classes=NUM_CLASSES,
            pretrained=self.pretrained,
            dropout=self.dropout,
        ).to(self.device)
        n_params = count_parameters(model)

        pos_weight = compute_capped_pos_weights(
            datasets["train"].labels, cap=self.class_weight_cap
        ).to(self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        head_params = get_head_parameters(model, self.arch)
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": self.lr},
                {"params": head_params, "lr": self.head_lr},
            ],
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=self.scheduler_factor,
            patience=self.scheduler_patience,
        )
        scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        warmup = self.warmup_epochs if (self.pretrained and self.arch != "custom_cnn") else 0
        ckpt_path = self.run_dir / "best.pt"

        # Snapshot exact experiment configuration
        run_config = {
            "arch": self.arch,
            "seed": self.seed,
            "device": str(self.device),
            "dataset": self.config["dataset"]["name"],
            "image_size": self.image_size,
            "clahe": self.clahe,
            "horizontal_flip": self.hflip,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "warmup_epochs": warmup,
            "pretrained": self.pretrained,
            "dropout": self.dropout,
            "backbone_lr": self.lr,
            "head_lr": self.head_lr,
            "weight_decay": self.weight_decay,
            "class_weight_cap": self.class_weight_cap,
            "early_stopping_patience": self.patience,
            "num_parameters": n_params,
            "train_samples": len(datasets["train"]),
            "val_samples": len(datasets["val"]),
            "test_samples": len(datasets["test"]),
            "pos_weights": {lbl: round(float(w), 4) for lbl, w in zip(LABELS, pos_weight.cpu().tolist())},
        }
        (self.run_dir / "config_snapshot.json").write_text(
            json.dumps(run_config, indent=2), encoding="utf-8"
        )

        print(
            f"[{self.arch}] Starting training on {self.device} | params={n_params/1e6:.2f}M | "
            f"train={len(datasets['train'])}, val={len(datasets['val'])}, test={len(datasets['test'])} | "
            f"epochs={self.epochs} (warmup={warmup}), batch_size={self.batch_size}, img={self.image_size}"
        )

        best_val_loss = float("inf")
        best_val_auc = -1.0
        best_epoch = -1
        bad_epochs = 0
        history: list[dict[str, Any]] = []

        for epoch in range(1, self.epochs + 1):
            stage = "warmup_frozen" if epoch <= warmup else "finetune_full"
            set_backbone_trainable(model, self.arch, trainable=(epoch > warmup))

            ep_t0 = time.time()
            model.train()
            running_loss = 0.0
            seen = 0
            for x, y in loaders["train"]:
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                ctx = torch.autocast("cuda", dtype=torch.float16) if self.use_amp else nullcontext()
                with ctx:
                    logits = model(x)
                    loss = criterion(logits, y)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    optimizer.step()
                running_loss += float(loss.item()) * x.size(0)
                seen += x.size(0)

            train_loss = running_loss / max(seen, 1)
            val_loss, y_val, p_val = evaluate_loader(model, loaders["val"], criterion, self.device)
            val_auc = compute_macro_roc_auc(y_val, p_val)
            scheduler.step(val_loss)
            ep_sec = time.time() - ep_t0

            row = {
                "epoch": epoch,
                "stage": stage,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_macro_auc": round(val_auc, 5) if not np.isnan(val_auc) else None,
                "backbone_lr": optimizer.param_groups[0]["lr"],
                "head_lr": optimizer.param_groups[1]["lr"],
                "epoch_seconds": round(ep_sec, 2),
            }
            history.append(row)
            print(
                f"[{self.arch}] Epoch {epoch:02d}/{self.epochs:02d} ({stage}) | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_auc={val_auc:.4f} | {ep_sec:.1f}s",
                flush=True,
            )

            # Save best checkpoint on lowest validation loss (tie-broken / also tracking best val AUC)
            improved = val_loss < best_val_loss
            if improved or best_epoch < 0:
                best_val_loss = val_loss
                best_val_auc = val_auc
                best_epoch = epoch
                bad_epochs = 0
                save_checkpoint(
                    ckpt_path,
                    model,
                    arch=self.arch,
                    labels=LABELS,
                    image_size=self.image_size,
                    clahe=self.clahe,
                    dropout=self.dropout,
                    best_epoch=best_epoch,
                    best_val_loss=best_val_loss,
                    best_val_macro_auc=best_val_auc,
                    dataset_name=self.config["dataset"]["name"],
                    config=run_config,
                )
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    print(f"[{self.arch}] Early stopping triggered at epoch {epoch}", flush=True)
                    break

        total_duration = time.time() - t_start
        history_df = pd.DataFrame(history)
        history_df.to_csv(self.run_dir / "history.csv", index=False)
        plot_training_curves(history_df, self.arch, self.plots_dir / f"{self.arch}_training_curves.png")
        plot_training_curves(history_df, self.arch, self.run_dir / "training_curves.png")

        summary = {
            "arch": self.arch,
            "num_parameters": n_params,
            "device": str(self.device),
            "epochs_completed": len(history),
            "best_epoch": best_epoch,
            "best_val_loss": round(float(best_val_loss), 5),
            "best_val_macro_auc": round(float(best_val_auc), 5),
            "training_duration_seconds": round(total_duration, 2),
            "checkpoint_path": str(ckpt_path.as_posix()),
            "finetune_config": {
                "pretrained": self.pretrained,
                "warmup_epochs": warmup,
                "backbone_lr": self.lr,
                "head_lr": self.head_lr,
            },
        }
        (self.run_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"[{self.arch}] Completed in {total_duration:.1f}s | best_epoch={best_epoch} | best_val_loss={best_val_loss:.4f} | best_val_auc={best_val_auc:.4f}")
        return summary
