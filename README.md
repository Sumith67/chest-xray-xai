# Explainable Chest X-Ray Classification Using Deep Learning

> **Medical Disclaimer:** This project is developed for educational and research purposes only. It is not clinically validated and must not be used for medical diagnosis or treatment decisions.

An end-to-end, reproducible medical imaging system for **14-class multi-label thoracic pathology classification** on real **NIH ChestX-ray14** radiographs. The system combines patient-disjoint multi-label splitting, three PyTorch architectures (**ResNet50**, **DenseNet121**, and a from-scratch **Custom CNN**), capped class-imbalance weighting, validation-only threshold tuning, **Grad-CAM** visual explainability, an interactive **FastAPI** web service, CPU-compatible **Docker** packaging, and automated `pytest` verification.

---

## 1. Project Overview

Chest radiography is the most frequently performed diagnostic imaging examination worldwide, yet interpreting frontal chest X-rays across overlapping thoracic abnormalities is challenging and subject to inter-observer variability. This project implements a complete, experimentally verified deep learning pipeline covering:

1. **Dataset acquisition & automated validation** on a laptop-safe real NIH ChestX-ray14 subset (`images_001.tar.gz`, 4,999 radiographs, 1.878 GB).
2. **Exploratory data analysis (EDA)** via an executed Jupyter notebook ([notebooks/exploratory_analysis.ipynb](notebooks/exploratory_analysis.ipynb)).
3. **Patient-disjoint multi-label splitting** with strict assertions preventing cross-split patient leakage.
4. **Controlled multi-architecture benchmarking** across Custom CNN (baseline), ResNet50 (primary), and DenseNet121 (benchmark).
5. **Validation-only threshold optimization** comparing default `0.5` cutoffs against per-class F1-tuned thresholds on an untouched test split.
6. **Grad-CAM explainability** over real positive test radiographs (`Cardiomegaly`, `Effusion`, `Atelectasis`).
7. **Production-style FastAPI inference + interactive web UI** (`/` and `/docs`), live-verified against real radiographs, plus CPU-compatible Docker configuration.

---

## 2. Problem Statement

Given a frontal chest radiograph $I$, predict a 14-dimensional probability vector $\hat{y} \in [0, 1]^{14}$ corresponding to the presence of 14 non-mutually-exclusive thoracic pathologies:

`Atelectasis`, `Cardiomegaly`, `Effusion`, `Infiltration`, `Mass`, `Nodule`, `Pneumonia`, `Pneumothorax`, `Consolidation`, `Edema`, `Emphysema`, `Fibrosis`, `Pleural_Thickening`, and `Hernia` (with all zeros representing `No Finding`).

Key real-world clinical ML challenges addressed here:
- **Multi-label co-occurrence:** A single patient scan frequently presents multiple simultaneous findings (e.g., `Atelectasis|Effusion`, `Cardiomegaly|Edema`).
- **Severe class imbalance:** Positive prevalence ranges from `16.60%` (`Infiltration`) down to `0.54%` (`Hernia`, a ~184:1 negative-to-positive ratio).
- **Repeat-patient leakage risk:** `667` of `1,335` patients (`50.0%`) in our local subset have multiple follow-up scans (up to `67` scans for a single patient). Random image-level splitting leaks near-identical patient anatomy across train and test.
- **Weakly supervised NLP labels:** NIH ChestX-ray14 labels were text-mined from radiology reports (~90% estimated accuracy) rather than radiologist consensus re-reads.

---

## 3. Dataset Information & Exact Local Subset Used

### Official Full Dataset vs. Local Laptop-Safe Subset

| Attribute | Official Complete NIH ChestX-ray14 | Local Subset Used in This Repository |
|---|---|---|
| Source | NIH Clinical Center Box (`nihcc.app.box.com/v/ChestXray-NIHCC`) | NIH Clinical Center Box Option B (`Data_Entry_2017_v2020.csv` + `images_001.tar.gz`) |
| Total images | 112,120 frontal radiographs | **4,999** real radiographs (extracted from `images_001.tar.gz`) |
| Validated images | — | **4,999** (`0` corrupted, `0` invalid labels, `0` duplicate image IDs, `0` removed) |
| Unique patients | 30,805 | **1,335** (`667` with multiple scans; avg `3.745` images/patient; max `67`) |
| Image resolution | 1024 × 1024 PNG | **1024 × 1024** PNG (all 4,999 images) |
| `No Finding` scans | ~60,361 (~53.8%) | **2,754** (`55.09%`) |
| Local disk footprint | ~42–45 GB | **1.878 GB** (`1,923.53 MB`, archive deleted after extraction) |

> **Scope Note:** All experimental metrics reported below were obtained on the **4,999-image local subset** (`images_001.tar.gz`, 1,335 unique patients) and are **not directly equivalent** to training on the full 112,120-image cohort. Validation statistics are recorded in [`data/processed/dataset_validation.json`](data/processed/dataset_validation.json).

---

## 4. Dataset Acquisition Instructions

### Local Subset (Option B — NIH Public Box, ~1.9 GB, No Credentials Needed)

```powershell
# 1. Download official v2020 metadata and the first image archive (4,999 real PNGs)
curl.exe -fSL "https://nihcc.app.box.com/index.php?rm=box_download_shared_file&vanity_name=ChestXray-NIHCC&file_id=f_219760887468" -o data/raw/Data_Entry_2017_v2020.csv
curl.exe -fSL "https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz" -o data/raw/images_001.tar.gz

# 2. Extract and remove the compressed archive
tar -xzf data/raw/images_001.tar.gz -C data/raw
Remove-Item data/raw/images_001.tar.gz

# 3. Validate every image and generate filtered_metadata.csv + dataset_validation.json
python -m src.data.dataset --metadata data/raw/Data_Entry_2017_v2020.csv --image_root data/raw
```

### Complete 112,120-Image Dataset (Cloud GPU Environment Only, ~45 GB)

```bash
# Requires Kaggle API credentials at ~/.kaggle/kaggle.json
kaggle datasets download -d nih-chest-xrays/data -p data/raw --unzip
# Or download all 12 archives (images_001.tar.gz .. images_012.tar.gz) from:
# https://nihcc.app.box.com/v/ChestXray-NIHCC
```

---

## 5. Patient-Level Splitting Methodology

Implemented in [`src/data/splitting.py`](src/data/splitting.py). Rather than splitting individual radiographs, all scans belonging to a given `Patient ID` are grouped together and assigned as atomic units using greedy multi-label rarity stratification targeting `70% / 15% / 15%` (`seed=42`). Strict assertions verify:

- `train_patients ∩ val_patients = ∅` (`0` overlap)
- `train_patients ∩ test_patients = ∅` (`0` overlap)
- `val_patients ∩ test_patients = ∅` (`0` overlap)

### Actual Split Sizes ([`data/splits/split_metadata.json`](data/splits/split_metadata.json))

| Split | Images | Image % | Unique Patients | Patient % | `No Finding` Images |
|---|---:|---:|---:|---:|---:|
| **Train** | 3,367 | 67.35% | 1,052 | 78.80% | 1,905 |
| **Validation** | 816 | 16.32% | 138 | 10.34% | 408 |
| **Test** | 816 | 16.32% | 145 | 10.86% | 441 |
| **Total** | **4,999** | **100.00%** | **1,335** | **100.00%** | **2,754** |

Because multi-scan patients (up to 67 scans each) must remain intact within a single split, actual image percentages deviate slightly from 70/15/15 while guaranteeing **every single disease class (including 27-case Hernia: 16 train / 7 val / 4 test)** is represented in all three splits with zero patient leakage.

---

## 6. Exploratory Data Analysis

Executed cleanly in [`notebooks/exploratory_analysis.ipynb`](notebooks/exploratory_analysis.ipynb) on all 4,999 validated radiographs:

| Disease Distribution | Label Co-occurrence |
|---|---|
| ![Class Distribution](artifacts/plots/eda/class_distribution.png) | ![Co-occurrence Heatmap](artifacts/plots/eda/label_cooccurrence_heatmap.png) |

| Labels per Image | Patient & View Distribution |
|---|---|
| ![Labels per Image](artifacts/plots/eda/labels_per_image.png) | ![Patient Distribution](artifacts/plots/eda/patient_distribution.png) |

| Image Dimensions | Real NIH Radiograph Samples |
|---|---|
| ![Image Dimensions](artifacts/plots/eda/image_dimensions.png) | ![Sample X-Rays](artifacts/plots/eda/sample_xrays.png) |

---

## 7. System Architecture & Models

```text
NIH ChestX-ray14 (4,999 real PNGs + Data_Entry_2017_v2020.csv)
       │
       ▼  src/data/dataset.py (corruption, duplicate, label & dimension checks)
filtered_metadata.csv ──► src/data/splitting.py (patient-disjoint multi-label split)
                                   │
          ┌────────────────────────┼────────────────────────┐
          ▼                        ▼                        ▼
     train.csv (3,367)        val.csv (816)            test.csv (816)
          │                        │                        │
          ▼                        │                        │
  CLAHE + Resize 224 + Augment     │                        │
          │                        │                        │
          ▼                        ▼                        │
  Custom CNN | ResNet50 | DenseNet121                       │
  (Capped pos_weight BCE + AdamW + ReduceLROnPlateau)       │
          │                        │                        │
          ▼                        ▼                        │
  artifacts/checkpoints/*/best.pt ──► Val Threshold Tuning  │
                                           │                │
                                           ▼                ▼
                          src/evaluation/evaluate.py (untouched test eval)
                                           │
                    ┌──────────────────────┴───────────────────────┐
                    ▼                                              ▼
      src/explainability/gradcam.py                     api/main.py + Web UI (/)
      (artifacts/gradcam/*.png)                         (/health, /model/info, /predict, /explain)
```

### Architectures Implemented (`models/`)

1. **ResNet50 — Primary Model** ([`models/resnet50.py`](models/resnet50.py), `23.54M` params): ImageNet `IMAGENET1K_V2` pretrained ResNet50 with `Dropout(0.2) -> Linear(2048, 14)` classification head. Grad-CAM target: `layer4[-1]`.
2. **DenseNet121 — Benchmark Model** ([`models/densenet121.py`](models/densenet121.py), `6.97M` params): ImageNet `IMAGENET1K_V1` pretrained DenseNet121 with `Dropout(0.2) -> Linear(1024, 14)` head (CheXNet backbone family). Grad-CAM target: `features.denseblock4` (avoids `norm5` preceding an in-place ReLU).
3. **Custom CNN — Baseline Model** ([`models/custom_cnn.py`](models/custom_cnn.py), `2.35M` params): Trained from scratch with a `7×7` stride-2 stem, four double-convolution `Conv2d -> BatchNorm2d -> ReLU` stages (`32 -> 64 -> 128 -> 256 -> 256`) with `MaxPool2d`, `AdaptiveAvgPool2d(1)`, `Dropout(0.3)`, and `Linear(256, 14)`. Grad-CAM target: `block4`.

---

## 8. Training Methodology, Hyperparameters & Class Imbalance

### Execution Hardware
- **OS / Python:** Windows 11, Python `3.13.3`, PyTorch `2.16.0+cpu`, Torchvision `0.29.2+cpu`
- **Compute:** 24-core CPU (`CUDA: False`, `MPS: False`), 16.87 GB RAM, 351 GB free disk
- **Config:** Central YAML configuration in [`configs/config.yaml`](configs/config.yaml) with deterministic `seed: 42`

### Preprocessing & Augmentation
- Grayscale normalization -> `224 × 224` resize -> **CLAHE** (`clipLimit=2.0`, `tileGridSize=(8, 8)`) -> 3-channel ImageNet normalization.
- Training augmentations: `RandomResizedCrop(0.88–1.0)`, `RandomAffine(±7°, translate=4%)`, `ColorJitter(brightness/contrast=0.12)`. Horizontal flipping is **disabled** (`horizontal_flip: false`) to preserve cardiac/mediastinal laterality.

### Class Imbalance Strategy
Per-class positive weights $w_c = \min(\text{neg}_c / \text{pos}_c, 15.0)$ are computed **strictly from `train.csv`** (saved in [`data/splits/train_class_imbalance.csv`](data/splits/train_class_imbalance.csv)) and passed to `BCEWithLogitsLoss(pos_weight=...)`. Capping at `15.0` prevents gradient instability on ultra-rare classes such as `Hernia` (raw ratio `209.4`) and `Pneumonia` (`79.2`).

### Training Schedule
- **Custom CNN:** 6 epochs from scratch, `AdamW(lr=1e-3, weight_decay=1e-4)`, `batch_size=32`, gradient clipping (`max_norm=5.0`).
- **ResNet50 & DenseNet121 (Two-Stage Transfer Learning):**
  - *Stage 1 (Epochs 1–2):* Pretrained backbone frozen; classification head warmed up at `head_lr=1e-3`.
  - *Stage 2 (Epochs 3–5):* Full network unfrozen with discriminative learning rates (`backbone_lr=1e-4`, `head_lr=1e-3`), `ReduceLROnPlateau(mode="min", factor=0.5, patience=1)`, early stopping `patience=3`.

---

## 9. Actual Experimental Results & Model Comparison

All models were evaluated on the **untouched 816-image patient-disjoint test split** after optimizing per-class decision thresholds strictly on the **816-image validation split** (max-F1). All 14 classes had both positive and negative test samples (`14/14` defined ROC-AUC & PR-AUC).

### Macro Test Set Comparison ([`artifacts/metrics/model_comparison.csv`](artifacts/metrics/model_comparison.csv))

| Model | Params (M) | Best Epoch | Best Val Loss | Val Macro ROC-AUC | Train Time (s) | **Test Macro ROC-AUC** | **Test Macro PR-AUC** | **Test F1 (Tuned)** | Test F1 (0.5) | Sensitivity (Tuned) | Specificity (Tuned) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DenseNet121** | 6.97 | 4 | **0.9106** | **0.7268** | 1,624.3 | **0.7124** | **0.1360** | **0.1660** | **0.1675** | 0.2803 | **0.8882** |
| **Custom CNN** | 2.35 | 4 | 0.9302 | 0.6607 | 585.8 | 0.6733 | 0.0919 | 0.1108 | 0.1146 | 0.2787 | 0.8363 |
| **ResNet50** | 23.54 | 3 | 0.9385 | 0.6686 | 3,124.0 | 0.6378 | 0.0945 | 0.1195 | 0.1035 | **0.3557** | 0.7721 |

### Per-Class Test ROC-AUC & F1 Across Models

| Disease | Test Positives | Custom CNN ROC-AUC | ResNet50 ROC-AUC | **DenseNet121 ROC-AUC** | DenseNet121 F1 (Tuned) |
|---|---:|---:|---:|---:|---:|
| Atelectasis | 76 | 0.6520 | 0.6836 | **0.7111** | 0.2713 |
| Cardiomegaly | 32 | 0.8414 | 0.7296 | **0.9297** | **0.5476** |
| Effusion | 81 | 0.7648 | 0.7678 | **0.8392** | 0.3814 |
| Infiltration | 145 | 0.6186 | 0.6060 | **0.6225** | 0.3204 |
| Mass | 25 | 0.4422 | 0.5438 | **0.5677** | 0.0396 |
| Nodule | 34 | 0.5814 | 0.5389 | **0.5843** | 0.0732 |
| Pneumonia | 11 | 0.5924 | 0.6095 | **0.6233** | 0.0345 |
| Pneumothorax | 30 | **0.7786** | 0.7008 | 0.7684 | 0.1364 |
| Consolidation | 32 | 0.7529 | 0.8084 | **0.8267** | 0.1500 |
| Edema | 14 | 0.7710 | 0.7292 | **0.7828** | 0.1026 |
| Emphysema | 20 | 0.6051 | 0.5651 | **0.6994** | 0.0769 |
| Fibrosis | 27 | 0.6251 | 0.6756 | **0.8042** | 0.1905 |
| Pleural_Thickening | 26 | 0.4781 | 0.5867 | **0.6951** | 0.0000 |
| Hernia | 4 | **0.9227** | 0.3842 | 0.5191 | 0.0000 |

### Curves, Loss Comparisons & Confusion Matrices

| Model Comparison | Per-Class ROC-AUC |
|---|---|
| ![Model Comparison](artifacts/plots/model_comparison.png) | ![Per-Class ROC-AUC](artifacts/plots/per_class_roc_auc.png) |

| ROC Curves (14 Classes) | Precision-Recall Curves (14 Classes) |
|---|---|
| ![ROC Curves](artifacts/plots/roc_curves.png) | ![PR Curves](artifacts/plots/pr_curves.png) |

| Training Loss Comparison | Validation Loss Comparison |
|---|---|
| ![Training Loss](artifacts/plots/training_loss_comparison.png) | ![Validation Loss](artifacts/plots/validation_loss_comparison.png) |

| DenseNet121 Confusion Matrices | ResNet50 Confusion Matrices |
|---|---|
| ![DenseNet121 CM](artifacts/plots/confusion_matrices_densenet121.png) | ![ResNet50 CM](artifacts/plots/confusion_matrices_resnet50.png) |

---

## 10. Research Analysis & Findings

1. **Best-performing architecture (`DenseNet121`):** DenseNet121 outperformed both ResNet50 and Custom CNN across nearly all metrics (`0.7124` macro ROC-AUC, `0.1360` macro PR-AUC, `0.1660` macro F1), achieving strong discrimination on large/structural pathologies such as **Cardiomegaly (`0.9297` AUC, `0.5476` F1)**, **Effusion (`0.8392`)**, **Consolidation (`0.8267`)**, and **Fibrosis (`0.8042`)**. Its dense feature concatenation reuses low- and mid-level radiographic textures while using **3.4× fewer parameters** than ResNet50 (`6.97M` vs `23.54M`), improving generalization on a 3,367-image training set.
2. **Checkpoint selection metric matters under weighted BCE (`ResNet50` finding):** ResNet50's validation macro ROC-AUC rose monotonically throughout fine-tuning (`0.5966 -> 0.6203 -> 0.6686 -> 0.6865 -> 0.6945`), yet its weighted `val_loss` reached its minimum at **Epoch 3 (`0.9385`)** before climbing to `1.0039` at Epoch 5 due to confidence inflation on heavily weighted positives. Because checkpointing selected minimum `val_loss`, the saved ResNet50 model only received 1 full fine-tuning epoch (`0.6378` test ROC-AUC) — explaining why it trailed DenseNet121 (saved at Epoch 4) and even the lightweight Custom CNN (`0.6733` test ROC-AUC, inflated partly by `0.9227` on the 4-positive `Hernia` test class). Selecting checkpoints on validation macro ROC-AUC or applying post-hoc temperature scaling is a clear improvement.
3. **Difficult classes & resolution limits:** `Mass` (`0.5677`), `Nodule` (`0.5843`), `Infiltration` (`0.6225`), and `Pneumonia` (`0.6233`) had the lowest ROC-AUCs across all three architectures. Small pulmonary nodules and subtle parenchymal infiltrates lose fine detail when downsampled from `1024×1024` to `224×224`, and `Infiltration` is notoriously nonspecific in radiology text-mining.
4. **Class imbalance & threshold tuning effects:** Macro PR-AUC (`0.09–0.14`) and F1 (`0.11–0.17`) are substantially lower than ROC-AUC because base prevalences are very low (many classes `<4%`). For ResNet50, validation-tuned thresholds improved test macro F1 from `0.1035` to `0.1195` (+15.5% relative) and boosted sensitivity from `0.3051` to `0.3557`. On very rare classes (`Hernia`, `4` test positives; `Pleural_Thickening`, `26` test positives), validation-tuned F1 thresholds suffer from high variance due to tiny validation counts (`7` and `30` positives), causing zero-TP collapse on test for a few rare labels.
5. **Dataset confounders & label noise:** NIH ChestX-ray14 is known to contain clinical confounders (e.g., AP vs PA view position correlated with sicker hospitalized patients, chest tubes correlated with `Pneumothorax`, ECG leads/pacemakers) as well as ~10% NLP label noise from automated report extraction.

---

## 11. Grad-CAM Explainability

Implemented from scratch in [`src/explainability/gradcam.py`](src/explainability/gradcam.py) using forward activation hooks and gradient hooks on ResNet50's final convolutional block (`layer4[-1]`):

$$\alpha_k^c = \frac{1}{Z} \sum_{i,j} \frac{\partial y^c}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$$

The resulting class activation map is normalized to `[0, 1]`, bilinearly upsampled to the original `1024×1024` radiograph resolution, colorized with JET, and overlaid on the original X-ray.

### Real Positive Test Radiographs Explained (Trained ResNet50, Zero Substitutions)

| Pathology | Test Image | Ground Truth | Pred Prob | Visualization |
|---|---|---|---:|---|
| **Cardiomegaly** | `00000211_007.png` | `Cardiomegaly\|Edema` | `0.6331` | ![Cardiomegaly Grad-CAM](artifacts/gradcam/00000211_007_Cardiomegaly_panel.png) |
| **Effusion** | `00000181_003.png` | `Effusion` | `0.8621` | ![Effusion Grad-CAM](artifacts/gradcam/00000181_003_Effusion_panel.png) |
| **Atelectasis** | `00000720_002.png` | `Atelectasis\|Effusion` | `0.8055` | ![Atelectasis Grad-CAM](artifacts/gradcam/00000720_002_Atelectasis_panel.png) |

**Limitations of Grad-CAM:** Grad-CAM highlights spatial feature regions whose positive gradients increase a target logit — it is **not proof of clinical reasoning**. Coarse final feature maps (`7×7` for ResNet50 at `224px`) have limited spatial precision for tiny nodules, and models can attend to spurious cues (view markers, tubes, diaphragm borders) even when the classification score is high.

---

## 12. Installation & Reproducible Commands

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Validate dataset & build patient-disjoint splits
python -m src.data.dataset --metadata data/raw/Data_Entry_2017_v2020.csv --image_root data/raw
python -m src.data.splitting --input data/processed/filtered_metadata.csv --out_dir data/splits --seed 42

# 3. Execute EDA notebook
jupyter nbconvert --to notebook --execute --inplace notebooks/exploratory_analysis.ipynb

# 4. Train all three models
python -m src.training.train --model custom_cnn --config configs/config.yaml
python -m src.training.train --model resnet50 --config configs/config.yaml
python -m src.training.train --model densenet121 --config configs/config.yaml

# 5. Evaluate models, tune thresholds on validation, and generate plots/tables
python -m src.evaluation.evaluate --config configs/config.yaml

# 6. Generate Grad-CAM visualizations on real test radiographs
python -m src.explainability.gradcam --checkpoint artifacts/checkpoints/resnet50/best.pt
```

---

## 13. FastAPI Inference Service & Web UI

Launch the service locally (defaults to `artifacts/checkpoints/resnet50/best.pt`, or swap to `densenet121/best.pt`):

```powershell
$env:MODEL_PATH="artifacts/checkpoints/resnet50/best.pt"; uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- **Interactive Web Frontend:** http://127.0.0.1:8000/ (upload X-ray, adjust Grad-CAM opacity `alpha`, inspect all 14 probabilities and click any condition to inspect its Grad-CAM overlay)
- **Swagger UI:** http://127.0.0.1:8000/docs

### Endpoints & Live Verification

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Interactive browser UI connected to localhost |
| `GET` | `/health` | Service status & model readiness |
| `GET` | `/model/info` | Architecture, 14 labels, tuned thresholds, checkpoint & config |
| `POST` | `/predict` | Returns all 14 classes with confidence, threshold, and positive/negative flag |
| `POST` | `/explain?label=Cardiomegaly&alpha=0.4` | Predictions + base64 Grad-CAM PNG overlay |
| `POST` | `/explain/image?label=Cardiomegaly&alpha=0.4` | Raw `image/png` Grad-CAM overlay |

Live verification was executed against the running server via `python -m scripts.verify_live_api --base_url http://127.0.0.1:8000` using real test radiograph `00000045_000.png` (saved in [`artifacts/api_examples/`](artifacts/api_examples/)):
- `GET /health` → `200 OK` (`model_loaded: true`)
- `GET /model/info` → `200 OK` (`arch: resnet50`, 14 labels)
- `POST /predict` → `200 OK` (all 14 diseases with validation-tuned thresholds)
- `POST /explain?label=Cardiomegaly` → `200 OK` (`prob: 0.6061`, saved `explain_Cardiomegaly.png`)
- Invalid uploads → `415 Unsupported Media Type` (`text/plain`) and `422 Unprocessable Entity` (corrupted PNG bytes)

---

## 14. Docker Deployment

A CPU-compatible [`Dockerfile`](Dockerfile), [`.dockerignore`](.dockerignore), and [`docker-compose.yml`](docker-compose.yml) are included (mounting `./artifacts:/app/artifacts:ro` with `DEVICE=cpu`):

```bash
docker build -t cxr-xai-api .
docker run -d --name cxr-api -p 8000:8000 -v "$(pwd)/artifacts:/app/artifacts:ro" cxr-xai-api
curl http://localhost:8000/health
curl -F "file=@data/raw/images/00000045_000.png" http://localhost:8000/predict
docker stop cxr-api && docker rm cxr-api
```

> **Host Limitation:** Docker Engine is not installed on the local Windows machine used to execute this run, so `docker build` and container runtime checks could not be executed locally; all live FastAPI endpoint tests were verified directly on the host Uvicorn server.

---

## 15. Automated Testing

Run the full `pytest` suite covering dataset loading, label encoding, missing/corrupt image handling, patient-level split leakage, all 3 model forward/backward passes, Grad-CAM hooks, and FastAPI endpoints:

```powershell
pytest -v tests/
# Verified result: 39 passed in 12.11s
```

---

## 16. Limitations & Future Improvements

- **Local subset scale:** Training on 3,367 images (1,052 patients) limits rare-class statistical power (e.g., 4 test `Hernia` cases). Scaling to all 112,120 NIH images on a GPU is expected to raise DenseNet121 macro ROC-AUC into the ~0.80–0.84 literature range.
- **Checkpoint selection on macro ROC-AUC:** Tracking validation macro ROC-AUC (or using focal/asymmetric loss + temperature calibration) would allow ResNet50 to benefit from all Stage 2 fine-tuning epochs without early `val_loss` inflation.
- **Higher input resolution:** Training at `320×320` or `512×512` (on GPU) improves small-lesion detection (`Mass`, `Nodule`).
- **External validation:** Evaluating on independent cohorts (e.g., CheXpert, MIMIC-CXR, PadChest) is required before assessing cross-hospital generalization.
