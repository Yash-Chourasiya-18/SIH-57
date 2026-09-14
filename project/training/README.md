# MarineEye AI4Shipwrecks YOLO Training Pipeline

This directory contains the training, validation, and evaluation pipeline for fine-tuning YOLO object detection models on the **AI4Shipwrecks Side-Scan Sonar (SSS)** dataset.

> **CRITICAL NOTICE:**  
> **MODEL TRAINING HAS NOT STARTED.** Human review of annotations is currently in progress.  
> Training must **never** be executed on unreviewed, pending, or ambiguous annotations.

---

## 1. Pipeline Overview

```
AI4Shipwrecks Audit (Step 15)
           │
           ▼
Human Review Server (Step 16) ──▶ dataset/raw/AI4Shipwrecks/annotation_review/reviews.json
           │
           ▼
Annotation QA & Verification (Step 17)
           │
           ▼
Controlled YOLO Generation (Step 18 Preview / Step 20 Final)
           │
           ▼
Dataset Readiness Gatekeeper (Step 19: check_dataset_readiness.py)
   ├── [NOT READY] ──▶ Block training, print remaining blockers
   └── [READY]     ──▶ Allow training execution
           │
           ▼
Training Pipeline (train_yolo.py) ──▶ Saves best.pt to project/backend/models/marineeye_yolo.pt
           │
           ▼
Validation & Evaluation (validate_model.py, evaluate_model.py)
```

---

## 2. Dataset Readiness Gatekeeper

Before any training can occur, the training pipeline automatically invokes `check_dataset_readiness.py`.

### What it checks:
1. **Human Review Progress**: Ensures all 286 swaths have been reviewed (zero `pending` items).
2. **Ambiguity Resolution**: Ensures zero unresolved `ambiguous` labels.
3. **Dataset Structure**: Confirms the final training dataset exists at `dataset/raw/AI4Shipwrecks/yolo/` with complete `images/{train,val,test}` and `labels/{train,val,test}` subdirectories.
4. **Partition Integrity**: Verifies disjoint train/val/test splits preserving physical survey site separation (preventing acoustic spatial leakage).
5. **Label Validity**: Validates YOLO format normalization `[0.0, 1.0]`, valid dimensions ($w, h > 0$), and single-class ID `0: Ship Debris`.
6. **Negative Sample Verification**: Confirms rejected/background swaths have empty `.txt` files matching corresponding images.

### How to run the readiness check:
```bash
python project/training/check_dataset_readiness.py
```

Expected output when reviews are incomplete:
```
==================================================
  MarineEye YOLO Dataset Readiness Gatekeeper
==================================================
DATASET STATUS: NOT READY (training blocked)
Identified Blockers:
  - Human review incomplete: 260 swaths still have 'pending' status.
  - Final dataset directory not found: dataset/raw/AI4Shipwrecks/yolo
==================================================
```

---

## 3. How Final Reviewed Labels Become the Training Dataset

1. **Complete Human Review**: Review all swaths via the review server (`dataset/raw/AI4Shipwrecks/annotation_review/review_server.py`).
2. **Resolve All Ambiguities**: Every swath must have a definitive `approved`, `edited`, or `rejected` status.
3. **Run Step 20 Final Dataset Exporter**:
   - Converts reviewed bounding boxes into YOLO normalized format `[class_id x_center y_center width height]`.
   - Populates `dataset/raw/AI4Shipwrecks/yolo/`:
     ```
     dataset/raw/AI4Shipwrecks/yolo/
     ├── data.yaml
     ├── images/
     │   ├── train/
     │   ├── val/
     │   └── test/
     └── labels/
         ├── train/
         ├── val/
         └── test/
     ```
   - Retains the official 14 train sites and 15 test sites, reserving designated train sites for validation to avoid spatial cross-site leakage.

---

## 4. How to Start Training (AFTER Review is Complete)

Once `check_dataset_readiness.py` prints **`DATASET STATUS: READY`**, training can be launched:

```bash
# Standard training using marineeye_yolo.yaml defaults:
python project/training/train_yolo.py

# Custom training options:
python project/training/train_yolo.py --epochs 100 --batch-size 16 --device cuda --model yolo11s.pt
```

### Safety Features of `train_yolo.py`:
- **Automated Gatekeeping**: Refuses to launch and exits with error code 1 if dataset readiness fails.
- **Reproducibility**: Enforces fixed deterministic random seed (`seed: 42`).
- **Acoustic Augmentations**: Specifically configured for side-scan sonar (disabled Mosaic/Mixup/ColorJitter to preserve acoustic shadow physics).
- **Early Stopping**: Halts training if validation metrics plateau for the specified patience period.

---

## 5. Model Saving and Production Deployment

- During training, checkpoint snapshots are stored under `project/training_runs/`.
- Upon successful training completion, the best checkpoint is automatically copied and validated at:
  ```
  project/backend/models/marineeye_yolo.pt
  ```
- The MarineEye FastAPI backend (`project/backend/detector_yolo.py`) will automatically load this checkpoint if present, falling back to heuristic detection if missing.

---

## 6. Validation and Test Evaluation

### Validation Split Evaluation:
```bash
python project/training/validate_model.py --model project/backend/models/marineeye_yolo.pt
```
- Computes Precision, Recall, mAP@50, and mAP@50-95 against `images/val`.
- Outputs results to `project/validations/val_results/`.

### Held-Out Test Evaluation:
```bash
python project/training/evaluate_model.py --model project/backend/models/marineeye_yolo.pt
```
- Evaluates the model against held-out survey sites in `images/test`.
- Generates confusion matrix, precision-recall curve, and prediction visualizations under `project/evaluations/test_results/`.
- Writes summary metrics to `test_metrics_summary.json`.

---

## 7. Site-Level Partitioning Note

Side-Scan Sonar swaths from the same shipwreck survey site share identical seabed morphology, acoustic noise profiles, and depth characteristics.  
**Naive random image-level splitting will cause severe data leakage.**  
Validation and test splits must strictly maintain site-level separation matching the official AI4Shipwrecks dataset specification.
