import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory):
    """Tiny NIH-format dataset + patient-level split CSVs."""
    from make_synthetic_data import make_dataset
    from prepare_data import main as prepare

    root = tmp_path_factory.mktemp("cxr")
    raw = root / "raw"
    csv = make_dataset(raw, n_patients=40, size=64, seed=1)
    splits = root / "splits"
    prepare(["--metadata", str(csv), "--out_dir", str(splits), "--val_frac", "0.2", "--test_frac", "0.2"])
    return {"raw": raw, "csv": csv, "splits": splits, "root": root}


@pytest.fixture(scope="session")
def trained_run(synthetic_data):
    """Train a tiny custom CNN for 2 epochs and return its run directory."""
    from cxr.config import parse_config
    from cxr.train import run

    out = synthetic_data["root"] / "outputs"
    cfg = parse_config([
        "--config", str(ROOT / "configs" / "custom_cnn.yaml"),
        "--splits_dir", str(synthetic_data["splits"]),
        "--image_root", str(synthetic_data["raw"]),
        "--output_dir", str(out),
        "--image_size", "64", "--batch_size", "8", "--epochs", "2",
        "--num_workers", "0",
    ])
    summary = run(cfg)
    return {"dir": out / "custom_cnn", "summary": summary}
