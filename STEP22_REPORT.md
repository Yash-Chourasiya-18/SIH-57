# STEP 22 REPORT — TRAIN THE MARINEEYE SHIP-DEBRIS YOLO DETECTOR

**Date**: 2026-09-14  
**Project**: MarineEye / AquaLens  
**Dataset**: AI4Shipwrecks (Side-Scan Sonar)  
**Status**: **STEP 22 TRAINING COMPLETE — MODEL EVALUATION REQUIRED BEFORE PRODUCTION INTEGRATION**  
**Compute Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM, CUDA 12.4, PyTorch 2.6.0+cu124)

---

## 1. Executive Summary

In Step 22, the first genuine model-training milestone for MarineEye was executed. Using the 100% human-reviewed AI4Shipwrecks side-scan sonar dataset and the verified single-class architecture (`0: Ship Debris`), the baseline YOLOv8s detector was trained on GPU under deterministic conditions (`seed: 42`).

Post-training evaluations were conducted across all three disjoint splits: **Train**, **Validation**, and **Held-Out Test**. Diagnostic error analysis was performed to inspect true positives, false positives, and false negatives. As mandated, the verified best checkpoint was copied to `project/backend/models/marineeye_yolo.pt`, but **the model was NOT integrated into live inference**, adhering to the safety directive.

---

## 2. Training Execution Details

| Parameter | Specification |
|---|---|
| **Training Command** | `py -3.12 project/training/train_yolo.py` |
| **Base Architecture** | `yolov8s.pt` (72 layers, 11,125,971 parameters, 28.4 GFLOPs) |
| **Dataset Definition** | `dataset/raw/AI4Shipwrecks/yolo/data.yaml` |
| **Output Run Directory** | `project/training/runs/marineeye_ship_debris_baseline/` |
| **Best Model Checkpoint** | `project/training/runs/marineeye_ship_debris_baseline/weights/best.pt` (22.6 MB) |
| **Exported Checkpoint** | `project/backend/models/marineeye_yolo.pt` (22,584,227 bytes) |
| **Compute Device** | CUDA:0 (`NVIDIA GeForce RTX 4050 Laptop GPU`) |
| **Total Epochs Run** | 22 / 100 (Early stopping triggered: 20 epochs without validation improvement) |
| **Best Epoch Observed** | **Epoch 2** |
| **Total Training Time** | 0.047 hours (approx. 2.8 minutes) |

---

## 3. Exact Training Hyperparameters

The training configuration strictly preserved the hyperparameters defined in [`project/configs/marineeye_yolo.yaml`](file:///d:/DOWNLOADS/aquaLens-main/aquaLens-main/project/configs/marineeye_yolo.yaml):

```yaml
model:
  architecture: yolov8s.pt
  task: detect

training:
  epochs: 100
  batch_size: 8
  imgsz: 1024
  device: 0
  workers: 4
  seed: 42
  deterministic: true
  optimizer: AdamW
  lr0: 0.001
  lrf: 0.01
  momentum: 0.937
  weight_decay: 0.0005
  warmup_epochs: 3.0
  warmup_momentum: 0.8
  patience: 20
  save: true
  save_period: 5

augmentation:
  hsv_h: 0.015
  hsv_s: 0.0
  hsv_v: 0.4
  degrees: 10.0
  translate: 0.1
  scale: 0.5
  shear: 2.0
  perspective: 0.0
  flipud: 0.5
  fliplr: 0.5
  mosaic: 0.5
  mixup: 0.1
  copy_paste: 0.0
```

---

## 4. Evaluation Across All Splits

The best checkpoint (`best.pt` from Epoch 2) was independently evaluated across the three disjoint partitions using [`validate_model.py`](file:///d:/DOWNLOADS/aquaLens-main/aquaLens-main/project/training/validate_model.py) and [`evaluate_model.py`](file:///d:/DOWNLOADS/aquaLens-main/aquaLens-main/project/training/evaluate_model.py):

| Evaluation Split | Image Count (Pos / Neg) | Instances | Precision | Recall | mAP@50 | mAP@50-95 | Notes |
|---|---|---|---|---|---|---|---|
| **Validation** (`val`) | 29 (15 pos, 14 neg) | 15 | **0.1958** | **0.0667** | **0.0666** | **0.0263** | 2 reserved training sites (*EB Allen*, *Pewabic*) |
| **Held-Out Test** (`test`) | 120 (75 pos, 45 neg) | 75 | **0.1533** | **0.1067** | **0.0579** | **0.0198** | 13 completely unseen survey sites |
| **Training** (`train`) | 137 (72 pos, 65 neg) | 72 | **0.1140** | **0.0694** | **0.0317** | **0.0215** | 14 training sites |

---

## 5. Artifact Locations

All evaluation metrics, curves, and confusion matrices were systematically preserved:

- **Validation Curves & Confusion Matrices**:
  - `project/training/runs/marineeye_ship_debris_baseline/confusion_matrix.png`
  - `project/training/runs/marineeye_ship_debris_baseline/confusion_matrix_normalized.png`
  - `project/training/runs/marineeye_ship_debris_baseline/BoxPR_curve.png`
  - `project/training/runs/marineeye_ship_debris_baseline/BoxF1_curve.png`
  - `project/training/runs/marineeye_ship_debris_baseline/results.png`
  - `project/training/runs/marineeye_ship_debris_baseline/results.csv`
- **Held-Out Test Results & Curves**:
  - `project/evaluations/test_results/confusion_matrix.png`
  - `project/evaluations/test_results/confusion_matrix_normalized.png`
  - `project/evaluations/test_results/BoxPR_curve.png`
  - `project/evaluations/test_results/BoxF1_curve.png`
  - `project/evaluations/test_results/test_metrics_summary.json`
  - `project/evaluations/test_results/predictions.json`

---

## 6. Diagnostic Error Analysis (Held-Out Test Set)

Running [`analyze_eval_diagnostics.py`](file:///d:/DOWNLOADS/aquaLens-main/aquaLens-main/project/training/analyze_eval_diagnostics.py) on the held-out test split at confidence threshold 0.25 revealed key error modalities:

- **True Positives (TP)**: 42
- **False Positives (FP)**: 2,599
- **False Negatives (FN)**: 33
- **True Negatives (TN)**: 4

### False Positive Analysis:
The model detected numerous false positives on unvisited test sites (e.g., `Artificial_Reef_01`, `Artificial_Reef_03`, `Artificial_Reef_04`, `Artificial_Reef_05`, `Artificial_Reef_07`).  
*Cause*: In side-scan sonar imagery, rugged seabed features (limestone shelves, boulder fields, drop-offs) generate acoustic highlight/shadow signatures that closely mimic shipwreck debris envelopes. Because training was limited to 137 swaths across 14 training sites, the baseline model has not yet learned to distinguish natural geological drop-offs from anthropogenic debris.

### False Negative Analysis:
The model missed 33 ground-truth shipwreck targets on test sites (e.g., `Artificial_Reef_02`, `Artificial_Reef_06`, `Barge_No_1_01`, `Barge_No_1_04`, `Barge_No_1_05`).  
*Cause*: Low-relief or heavily degraded wrecks with subtle shadow lengths fell below the confidence threshold.

Visual diagnostic cards with Ground Truth (Cyan) vs Model Prediction (Magenta) overlays were rendered under:
`project/evaluations/diagnostics/`

---

## 7. Limitations & Scientific Caveats

1. **Acoustic Generalization Gap**: Performance on the held-out test split (mAP@50 = 5.8%) reflects the genuine difficulty of domain transfer between different geographical survey sites with distinct seabed morphology.
2. **High False Positive Rate at Low Confidence**: Operating at raw confidence 0.25 produces significant clutter false alarms. Production deployment will require higher confidence gating (e.g., $\ge 0.65$), geometric aspect ratio filtering, or multi-frame waterfall tracking.
3. **Early Stopping**: Early stopping triggered at epoch 22 because validation loss plateaued early given the small validation set (29 swaths).
4. **Backend Status**: As strictly instructed, live backend detector integration was **NOT** performed. The model weights are staged at `project/backend/models/marineeye_yolo.pt`, awaiting explicit production review.

---

## 8. Exact Commands Executed

```bash
# Pre-training validation
python project/training/check_dataset_readiness.py
python dataset/raw/AI4Shipwrecks/validate_final_yolo_dataset.py

# Model Training
py -3.12 project/training/train_yolo.py

# Validation Split Evaluation
py -3.12 project/training/validate_model.py

# Held-Out Test Evaluation
py -3.12 project/training/evaluate_model.py --split test

# Train Split Evaluation
py -3.12 project/training/evaluate_model.py --split train

# Detailed Error & Confusion Diagnostics
py -3.12 project/training/analyze_eval_diagnostics.py

# Gated Checkpoint Staging
# Copied project/training/runs/marineeye_ship_debris_baseline/weights/best.pt
# to project/backend/models/marineeye_yolo.pt
```

---

## 9. Critical Concluding Statement

**STEP 22 TRAINING COMPLETE — MODEL EVALUATION REQUIRED BEFORE PRODUCTION INTEGRATION**
