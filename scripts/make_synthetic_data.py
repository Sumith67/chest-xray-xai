"""Generate a tiny synthetic dataset in the exact NIH ChestX-ray14 format.

Used for smoke tests / CI so the full pipeline can run without downloading the
45 GB dataset. Each pathology is rendered as a bright blob at a class-specific
location on a chest-like background, so models can actually learn something.

    python scripts/make_synthetic_data.py --out data/synthetic --n_patients 120
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr.constants import LABELS, NO_FINDING  # noqa: E402


def _render(findings: list[str], size: int, rng: np.random.Generator) -> np.ndarray:
    img = np.full((size, size), 30, np.uint8)
    c = size // 2
    # two "lungs" and a "heart"
    cv2.ellipse(img, (c - size // 5, c), (size // 7, size // 3), 0, 0, 360, 90, -1)
    cv2.ellipse(img, (c + size // 5, c), (size // 7, size // 3), 0, 0, 360, 90, -1)
    cv2.circle(img, (c + size // 20, c + size // 8), size // 10, 140, -1)
    grid = int(np.ceil(np.sqrt(len(LABELS))))
    for f in findings:
        k = LABELS.index(f)
        x = int((k % grid + 0.5) * size / grid)
        y = int((k // grid + 0.5) * size / grid)
        cv2.circle(img, (x, y), size // 16, 230, -1)
    noise = rng.normal(0, 12, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (5, 5), 0)


def make_dataset(out: str | Path, n_patients: int = 120, max_followups: int = 3,
                 size: int = 128, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(out)
    img_dir = out / "images_001" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    prevalence = np.linspace(0.35, 0.08, len(LABELS))  # imbalanced on purpose
    rows = []
    for pid in range(1, n_patients + 1):
        for fu in range(int(rng.integers(1, max_followups + 1))):
            findings = [lbl for lbl, p in zip(LABELS, prevalence) if rng.random() < p]
            name = f"{pid:08d}_{fu:03d}.png"
            cv2.imwrite(str(img_dir / name), _render(findings, size, rng))
            rows.append({
                "Image Index": name,
                "Finding Labels": "|".join(findings) or NO_FINDING,
                "Follow-up #": fu,
                "Patient ID": pid,
                "Patient Age": int(rng.integers(20, 90)),
                "Patient Gender": rng.choice(["M", "F"]),
                "View Position": rng.choice(["PA", "AP"]),
            })
    csv = out / "Data_Entry_2017.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    print(f"Wrote {len(rows)} images for {n_patients} patients to {out}")
    return csv


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n_patients", type=int, default=120)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    make_dataset(a.out, a.n_patients, size=a.size, seed=a.seed)


if __name__ == "__main__":
    main()
