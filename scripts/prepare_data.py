"""Create patient-level train/val/test split CSVs from NIH metadata.

    python scripts/prepare_data.py --metadata data/raw/Data_Entry_2017.csv \
        --official_test_list data/raw/test_list.txt --out_dir data/splits
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cxr.constants import COL_IMAGE  # noqa: E402
from cxr.data.split import load_metadata, patient_level_split, split_summary  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", default="data/raw/Data_Entry_2017.csv")
    p.add_argument("--official_test_list", default=None,
                   help="NIH test_list.txt (optional, otherwise a random patient split is used)")
    p.add_argument("--image_root", default=None,
                   help="if set, drop metadata rows whose image file is not present")
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--test_frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", default="data/splits")
    a = p.parse_args(argv)

    df = load_metadata(a.metadata)
    if a.image_root:
        present = {f.name for f in Path(a.image_root).rglob("*.png")}
        before = len(df)
        df = df[df[COL_IMAGE].isin(present)]
        print(f"Kept {len(df)}/{before} rows with images on disk")

    train, val, test = patient_level_split(df, a.val_frac, a.test_frac, a.seed, a.official_test_list)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, d in {"train": train, "val": val, "test": test}.items():
        d.to_csv(out / f"{name}.csv", index=False)

    summary = split_summary({"train": train, "val": val, "test": test})
    summary.to_csv(out / "split_summary.csv")
    print(summary.to_string())
    print(f"\nPatient-level split OK (no patient overlap). Written to {out}/")


if __name__ == "__main__":
    main()
