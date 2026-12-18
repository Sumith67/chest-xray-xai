"""Training configuration (YAML file + CLI overrides)."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


@dataclass
class TrainConfig:
    # data
    splits_dir: str = "data/splits"
    image_root: str = "data/raw"
    image_size: int = 224
    clahe: bool = True
    hflip: bool = False
    # model
    arch: str = "resnet50"
    pretrained: bool = True
    dropout: float = 0.2
    # optimisation
    epochs: int = 15
    batch_size: int = 32
    lr: float = 1e-4
    head_lr_mult: float = 10.0
    weight_decay: float = 1e-5
    freeze_epochs: int = 1  # train only the new head for the first N epochs
    loss: str = "weighted_bce"  # bce | weighted_bce | focal
    max_pos_weight: float = 50.0
    early_stopping_patience: int = 4
    amp: bool = True
    # thresholds
    threshold_method: str = "f1"  # f1 | youden
    # misc
    num_workers: int = 4
    seed: int = 42
    output_dir: str = "outputs"
    run_name: str | None = None
    max_train_batches: int | None = None  # debugging / smoke tests

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / (self.run_name or self.arch)

    def to_dict(self) -> dict:
        return asdict(self)


def _str2bool(v: str) -> bool:
    return str(v).lower() in {"1", "true", "yes", "y"}


def parse_config(argv: list[str] | None = None) -> TrainConfig:
    """``--config file.yaml`` provides defaults; any other flag overrides it."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    known, _ = pre.parse_known_args(argv)

    base = TrainConfig()
    if known.config:
        data = yaml.safe_load(Path(known.config).read_text()) or {}
        unknown = set(data) - {f.name for f in fields(TrainConfig)}
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        base = TrainConfig(**{**base.to_dict(), **data})

    parser = argparse.ArgumentParser(description="Train a chest X-ray classifier", parents=[pre])
    for f in fields(TrainConfig):
        default = getattr(base, f.name)
        if f.type in ("bool", bool):
            parser.add_argument(f"--{f.name}", type=_str2bool, default=default)
        elif f.type in ("int", int):
            parser.add_argument(f"--{f.name}", type=int, default=default)
        elif f.type in ("float", float):
            parser.add_argument(f"--{f.name}", type=float, default=default)
        elif "int" in str(f.type):  # int | None
            parser.add_argument(f"--{f.name}", type=int, default=default)
        else:
            parser.add_argument(f"--{f.name}", type=str, default=default)
    args = vars(parser.parse_args(argv))
    args.pop("config", None)
    return TrainConfig(**args)
