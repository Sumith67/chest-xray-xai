"""Phase 8 live FastAPI verification script — calls live endpoints and saves examples."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import httpx
import pandas as pd

from src.data.dataset import index_images
from src.data.preprocessing import COL_IMAGE


def verify_live_api(
    base_url: str = "http://127.0.0.1:8000",
    test_csv: str = "data/splits/test.csv",
    image_root: str = "data/raw",
    out_dir: str = "artifacts/api_examples",
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(test_csv)
    img_index = index_images(image_root)
    # Pick a real positive test image (prefer Cardiomegaly or Effusion)
    chosen = None
    chosen_disease = "Cardiomegaly"
    for candidate in ("Cardiomegaly", "Effusion", "Atelectasis", "Infiltration"):
        sub = test_df[test_df[candidate] == 1]
        if len(sub) > 0:
            chosen = sub.iloc[0]
            chosen_disease = candidate
            break
    if chosen is None:
        chosen = test_df.iloc[0]

    img_name = str(chosen[COL_IMAGE])
    img_bytes = img_index[img_name].read_bytes()

    results = {}
    with httpx.Client(base_url=base_url, timeout=60.0) as client:
        # 1. GET /health
        r_health = client.get("/health")
        assert r_health.status_code == 200 and r_health.json()["model_loaded"] is True, r_health.text
        (out / "health_response.json").write_text(json.dumps(r_health.json(), indent=2), encoding="utf-8")
        results["health"] = r_health.json()

        # 2. GET /model/info
        r_info = client.get("/model/info")
        assert r_info.status_code == 200, r_info.text
        (out / "model_info_response.json").write_text(json.dumps(r_info.json(), indent=2), encoding="utf-8")
        results["model_info_arch"] = r_info.json()["arch"]

        # 3. POST /predict with real test image
        r_pred = client.post("/predict", files={"file": (img_name, img_bytes, "image/png")})
        assert r_pred.status_code == 200, r_pred.text
        pred_json = r_pred.json()
        assert len(pred_json["predictions"]) == 14
        (out / "predict_response.json").write_text(json.dumps(pred_json, indent=2), encoding="utf-8")
        results["predict_image"] = img_name
        results["predict_positive_labels"] = pred_json["predicted_labels"]

        # 4. POST /explain with real test image
        r_exp = client.post(
            "/explain",
            params={"label": chosen_disease, "alpha": 0.4},
            files={"file": (img_name, img_bytes, "image/png")},
        )
        assert r_exp.status_code == 200, r_exp.text
        exp_json = r_exp.json()
        b64_png = exp_json["explanations"][0]["heatmap_png_base64"]
        (out / f"explain_{chosen_disease}.png").write_bytes(base64.b64decode(b64_png))
        # Save truncated-base64 copy for readable JSON inspection
        exp_save = json.loads(json.dumps(exp_json))
        exp_save["explanations"][0]["heatmap_png_base64"] = f"<base64 PNG, {len(b64_png)} chars; saved to explain_{chosen_disease}.png>"
        (out / "explain_response.json").write_text(json.dumps(exp_save, indent=2), encoding="utf-8")
        results["explain_label"] = chosen_disease
        results["explain_prob"] = exp_json["explanations"][0]["probability"]

        # 5. POST /predict with invalid file (text/plain and corrupted PNG)
        r_bad_mime = client.post("/predict", files={"file": ("invalid.txt", b"not an xray", "text/plain")})
        assert r_bad_mime.status_code == 415
        r_bad_png = client.post("/predict", files={"file": ("corrupt.png", b"corrupt-bytes", "image/png")})
        assert r_bad_png.status_code == 422
        bad_summary = {
            "invalid_mime_status": r_bad_mime.status_code,
            "invalid_mime_body": r_bad_mime.json(),
            "corrupt_png_status": r_bad_png.status_code,
            "corrupt_png_body": r_bad_png.json(),
        }
        (out / "invalid_file_responses.json").write_text(json.dumps(bad_summary, indent=2), encoding="utf-8")
        results["invalid_checks"] = "passed (415 & 422)"

    (out / "verification_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    verify_live_api(base_url=args.base_url)


if __name__ == "__main__":
    main()
