"""Training entry point.

    python -m cxr.train --config configs/resnet50.yaml
    python -m cxr.train --config configs/densenet121.yaml --epochs 10 --batch_size 16

Pipeline: patient-level splits -> weighted loss -> head warm-up -> full
fine-tuning with early stopping on validation macro ROC-AUC -> per-class
threshold optimisation on validation -> held-out test evaluation.
"""
from __future__ import annotations

import json
import time
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from cxr.config import TrainConfig, parse_config
from cxr.constants import LABELS
from cxr.data.dataset import ChestXrayDataset, index_images
from cxr.data.split import assert_no_patient_leakage
from cxr.losses import build_loss, compute_pos_weight
from cxr.metrics import compute_metrics, macro_auc, optimize_thresholds
from cxr.models import build_model, count_parameters, head_parameters, set_backbone_trainable
from cxr.utils import get_device, load_checkpoint, predict_loader, save_checkpoint, seed_everything


def make_loaders(cfg: TrainConfig):
    splits = {s: pd.read_csv(f"{cfg.splits_dir}/{s}.csv") for s in ("train", "val", "test")}
    assert_no_patient_leakage(*splits.values())
    index = index_images(cfg.image_root)
    common = dict(image_index=index, image_size=cfg.image_size, clahe=cfg.clahe)
    datasets = {
        "train": ChestXrayDataset(splits["train"], train=True, hflip=cfg.hflip, **common),
        "val": ChestXrayDataset(splits["val"], **common),
        "test": ChestXrayDataset(splits["test"], **common),
    }
    pin = torch.cuda.is_available()
    loaders = {
        name: DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=(name == "train"),
            num_workers=cfg.num_workers,
            pin_memory=pin,
            drop_last=(name == "train" and len(ds) > cfg.batch_size),
            persistent_workers=cfg.num_workers > 0,
        )
        for name, ds in datasets.items()
    }
    return datasets, loaders


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, cfg) -> float:
    model.train()
    use_amp = scaler is not None
    total, n = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if cfg.max_train_batches and i >= cfg.max_train_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()
        with ctx:
            loss = criterion(model(x), y)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / max(n, 1)


def run(cfg: TrainConfig) -> dict:
    seed_everything(cfg.seed)
    device = get_device()
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    datasets, loaders = make_loaders(cfg)
    print(
        f"[data] train={len(datasets['train'])} val={len(datasets['val'])} "
        f"test={len(datasets['test'])} | device={device}"
    )

    model = build_model(cfg.arch, len(LABELS), pretrained=cfg.pretrained, dropout=cfg.dropout)
    model.to(device)
    print(f"[model] {cfg.arch}: {count_parameters(model) / 1e6:.1f}M params")

    pos_weight = compute_pos_weight(datasets["train"].labels, cfg.max_pos_weight).to(device)
    criterion = build_loss(cfg.loss, pos_weight).to(device)

    # Discriminative learning rates: the freshly initialised head learns faster
    # than the pretrained backbone. The custom CNN has no pretrained weights.
    head = head_parameters(model, cfg.arch)
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    head_lr = cfg.lr * (cfg.head_lr_mult if cfg.pretrained and cfg.arch != "custom_cnn" else 1.0)
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": cfg.lr}, {"params": head, "lr": head_lr}],
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.3, patience=1)
    scaler = torch.amp.GradScaler("cuda") if (cfg.amp and device.type == "cuda") else None

    warmup = cfg.freeze_epochs if (cfg.pretrained and cfg.arch != "custom_cnn") else 0
    best_auc, best_epoch, bad_epochs, history = -1.0, -1, 0, []
    ckpt_path = run_dir / "best.pt"

    for epoch in range(1, cfg.epochs + 1):
        set_backbone_trainable(model, cfg.arch, trainable=epoch > warmup)
        t0 = time.time()
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, scaler, device, cfg)
        y_val, p_val = predict_loader(model, loaders["val"], device)
        val_auc = macro_auc(y_val, p_val)
        scheduler.step(val_auc if not np.isnan(val_auc) else 0.0)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_macro_auc": val_auc,
             "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0}
        )
        frozen = " (backbone frozen)" if epoch <= warmup else ""
        print(f"[epoch {epoch:02d}] loss={train_loss:.4f} val_auc={val_auc:.4f} "
              f"time={time.time() - t0:.0f}s{frozen}")

        if val_auc > best_auc or best_epoch < 0:
            best_auc, best_epoch, bad_epochs = val_auc, epoch, 0
            save_checkpoint(ckpt_path, model, arch=cfg.arch, labels=LABELS,
                            image_size=cfg.image_size, clahe=cfg.clahe, dropout=cfg.dropout,
                            epoch=epoch, val_macro_auc=val_auc, config=cfg.to_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.early_stopping_patience:
                print(f"[early stop] no improvement for {bad_epochs} epochs")
                break
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    # ---- threshold tuning on validation, final evaluation on test ----------
    model, meta = load_checkpoint(ckpt_path, device)
    y_val, p_val = predict_loader(model, loaders["val"], device)
    thresholds = optimize_thresholds(y_val, p_val, cfg.threshold_method)
    meta["thresholds"] = thresholds.tolist()
    meta["threshold_method"] = cfg.threshold_method
    save_checkpoint(ckpt_path, model, **meta)

    y_test, p_test = predict_loader(model, loaders["test"], device)
    np.savez_compressed(run_dir / "test_predictions.npz", y_true=y_test, y_prob=p_test)
    report = compute_metrics(y_test, p_test, LABELS, thresholds)
    report.to_csv(run_dir / "test_metrics.csv")
    summary = {
        "arch": cfg.arch,
        "best_epoch": best_epoch,
        "val_macro_auc": best_auc,
        **{f"test_{k}": float(report.loc["macro", k])
           for k in ("roc_auc", "pr_auc", "sensitivity", "specificity", "f1")},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(report.round(3).to_string())
    print(f"[done] best epoch {best_epoch} | checkpoint -> {ckpt_path}")
    return summary


def main(argv: list[str] | None = None) -> None:
    run(parse_config(argv))


if __name__ == "__main__":
    main()
