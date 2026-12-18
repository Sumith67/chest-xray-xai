"""CLI entry point for training Custom CNN, ResNet50, or DenseNet121."""
from __future__ import annotations

import argparse

from models import ARCHITECTURES
from src.training.trainer import Trainer
from src.utils.seed import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a chest X-ray multi-label classifier.")
    parser.add_argument("--model", required=True, choices=ARCHITECTURES, help="Architecture to train.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--warmup_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--head_lr", type=float, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    overrides = {
        k: v
        for k, v in vars(args).items()
        if k not in ("model", "config") and v is not None
    }
    trainer = Trainer(args.model, cfg, overrides=overrides)
    trainer.fit()


if __name__ == "__main__":
    main()
