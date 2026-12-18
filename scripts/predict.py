"""Predict + Grad-CAM for a single image from the command line.

    python scripts/predict.py --checkpoint outputs/resnet50/best.pt \
        --image path/to/xray.png --out_dir outputs/explanations --top_k 3
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr.inference import Predictor  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--labels", nargs="*", default=None, help="classes to explain (default: top-k)")
    p.add_argument("--top_k", type=int, default=3)
    p.add_argument("--out_dir", default="outputs/explanations")
    a = p.parse_args(argv)

    predictor = Predictor(a.checkpoint)
    result = predictor.explain(Path(a.image).read_bytes(), a.labels, a.top_k)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.image).stem
    for e in result.pop("explanations"):
        path = out / f"{stem}_gradcam_{e['label']}.png"
        path.write_bytes(base64.b64decode(e["heatmap_png_base64"]))
        print(f"Grad-CAM [{e['label']} p={e['probability']:.3f}] -> {path}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
