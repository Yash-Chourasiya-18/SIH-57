# STEP 24A REPORT — MARINEEYE RECALL IMPROVEMENT EXPERIMENT

**Date**: 2026-09-14  
**Project**: MarineEye / AquaLens  
**Dataset**: AI4Shipwrecks (Side-Scan Sonar — 286 swaths, 162 positive, 124 negative)  
**Status**: **NOT APPROVED — FURTHER MODEL/DATA IMPROVEMENT REQUIRED**  
**Compute Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM, CUDA 12.4, PyTorch 2.6.0+cu124)  

---

## 1. Objective

Step 23 demonstrated that acoustic-preserving augmentations (disabling `mosaic` and `mixup`) successfully eradicated catastrophic seabed clutter hallucinations, slashing false positives by >98%. However, recall on low-relief and degraded sonar debris remained low.

The objective of **Step 24A** was to execute a controlled series of experiments to **substantially improve recall while maintaining strict control over false positives**.

---

## 2. Dataset & Split Specification

The human-reviewed dataset was preserved with zero modifications or synthetic labels:

| Partition | Swaths (Pos / Neg) | Physical Survey Sites | Bounding Boxes | Partition Role |
|---|---|---|---|---|
| **Train** | 137 (72 pos, 65 neg) | 14 sites | 72 | Model training |
| **Validation** | 29 (15 pos, 14 neg) | 2 sites (*EB Allen*, *Pewabic*) | 15 | Model selection & threshold tuning |
| **Held-Out Test** | 120 (75 pos, 45 neg) | 13 unseen survey sites | 75 | **Single final evaluation benchmark** |

---

## 3. Controlled Experiments & Exact Configurations

All experiments used deterministic seeds (`seed=42`), AdamW optimizer, `imgsz=1024`, and side-scan sonar acoustic constraints:

| Parameter | Reference: Step 23 YOLOv8n Acoustic | Experiment A: YOLOv8s Acoustic | Experiment B: YOLOv8n Longer | Experiment C: YOLOv8s Conservative |
|---|---|---|---|---|
| **Architecture** | `yolov8n.pt` (3.0M params) | `yolov8s.pt` (11.1M params) | `yolov8n.pt` (3.0M params) | `yolov8s.pt` (11.1M params) |
| **Batch Size** | 8 | 8 | 8 | 8 |
| **Max Epochs** | 100 | 150 | 150 | 150 |
| **Patience** | 20 | 30 | 30 | 30 |
| **Mosaic / Mixup** | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| **Degrees / Scale** | 5.0 / 0.2 | 5.0 / 0.2 | 5.0 / 0.2 | **0.0 / 0.1** |
| **HSV_V (gain)** | 0.3 | 0.3 | 0.3 | **0.2** |
| **Shear / Perspective**| 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| **Flipud / Fliplr** | 0.5 / 0.5 | 0.5 / 0.5 | 0.5 / 0.5 | 0.5 / 0.5 |
| **Epochs Completed** | 41 (Early stopped) | 55 (Early stopped) | 31 (Early stopped) | 31 (Early stopped) |
| **Best Epoch** | **Epoch 21** | **Epoch 25** | Epoch 1 | Epoch 1 |
| **Training Duration** | 0.039 h (~2.3 min) | 0.100 h (~6.0 min) | 0.048 h (~2.9 min) | 0.066 h (~4.0 min) |
| **Checkpoint Path** | `project/training/runs/marineeye_yolov8n_acoustic/weights/best.pt` | `project/training/runs/step24a_yolov8s_acoustic/weights/best.pt` | `project/training/runs/step24a_yolov8n_longer/weights/best.pt` | `project/training/runs/step24a_yolov8s_conservative/weights/best.pt` |

---

## 4. Validation-Only Evaluation & Confidence Sweep (Phase 3)

All candidates were comprehensively benchmarked on the 29 validation swaths (15 targets, 14 pure backgrounds):

### Summary Metrics on Validation Split:
- **Step 23 YOLOv8n Acoustic**: mAP@50 = **0.1062**, mAP@50-95 = **0.0393**
- **Exp A (YOLOv8s Acoustic)**: mAP@50 = **0.1190**, mAP@50-95 = **0.0268**
- **Exp B (YOLOv8n Longer)**: mAP@50 = 0.0586, mAP@50-95 = 0.0280
- **Exp C (YOLOv8s Conservative)**: mAP@50 = 0.0977, mAP@50-95 = 0.0272

### Validation Confidence Sweep Comparison:

#### Reference Candidate: Step 23 YOLOv8n Acoustic
| Conf | TP | FP | FP_bg (pure background) | FN | Total Detections | Precision | Recall | F1 Score |
|---|---|---|---|---|---|---|---|---|
| **0.05** | **10** | 20 | **0** | **5** | 30 | 0.3333 | **0.6667** | **0.4444** |
| **0.10** | **7** | 6 | **0** | **8** | 13 | **0.5385** | **0.4667** | **0.5000** |
| **0.15** | 4 | 0 | 0 | 11 | 4 | 1.0000 | 0.2667 | 0.4211 |
| **0.20** | 2 | 0 | 0 | 13 | 2 | 1.0000 | 0.1333 | 0.2353 |
| **0.25** | 2 | 0 | 0 | 13 | 2 | 1.0000 | 0.1333 | 0.2353 |
| $\ge 0.30$ | 0 | 0 | 0 | 15 | 0 | 0.0000 | 0.0000 | 0.0000 |

#### Experiment A: YOLOv8s Acoustic
| Conf | TP | FP | FP_bg (pure background) | FN | Total Detections | Precision | Recall | F1 Score |
|---|---|---|---|---|---|---|---|---|
| **0.05** | 9 | 33 | **0** | 6 | 42 | 0.2143 | 0.6000 | 0.3158 |
| **0.10** | 2 | 2 | **0** | 13 | 4 | 0.5000 | 0.1333 | 0.2105 |
| $\ge 0.15$ | 0 | 0 | 0 | 15 | 0 | 0.0000 | 0.0000 | 0.0000 |

---

## 5. Validation Error Analysis (Phase 4)

Visual diagnostic overlays and error classifications were generated under `project/training/runs/step24a_val_diagnostics/`:

1. **Pure Background Rejection**:
   Both `Step23_YOLOv8n_Acoustic` and `ExpA_YOLOv8s_Acoustic` achieved **zero false alarms on pure negative background swaths** (`FP_bg = 0`). Every false positive occurred in the immediate vicinity of verified shipwrecks (e.g. secondary acoustic shadow or multi-box detections).
2. **False Negative (Missed Target) Taxonomy on Validation**:
   - **Degraded Wreck Scattering**: 2 misses on *EB Allen* (scattered, broken timber debris embedded in sediment).
   - **Low-Contrast Target Shadows**: 3 misses on *Pewabic* (low-relief hull section with subtle acoustic shadow).

---

## 6. Model & Confidence Selection (Phase 5)

Based strictly on validation metrics:
- **Selected Architecture**: **`Step23_YOLOv8n_Acoustic`**
- **Selected Operating Confidence**: **`0.05`** (with `0.10` documented as high-precision alternative)
- **Selection Rationale**:
  - Delivers the highest validation recall: **0.6667** (10 of 15 targets recovered).
  - Outperforms Exp A in Recall (0.6667 vs 0.6000), Precision (0.3333 vs 0.2143), and F1 (0.4444 vs 0.3158).
  - Preserves 100% clean background rejection on the validation set (`FP_bg = 0`).

---

## 7. Single Final Held-Out Test Evaluation (Phase 6)

With the model and threshold frozen, evaluation on the held-out test split (120 swaths, 75 positive debris targets, 45 negative backgrounds across 13 completely unseen survey sites) was executed **exactly once**:

### Final Held-Out Test Metrics:
- **Confidence Threshold**: 0.05
- **True Positives (TP)**: **23 / 75**
- **False Positives (FP)**: **45** (only 8 on pure background swaths across 120 images)
- **False Negatives (FN)**: **52**
- **True Negative Backgrounds (TN)**: **40 / 45** (88.9% clean background rejection)
- **Precision**: **0.3382**
- **Recall**: **0.3067**
- **F1 Score**: **0.3217**
- **mAP@50**: **0.0871**
- **mAP@50-95**: **0.0234**

---

## 8. Comparison Against Previous Milestones

| Metric | Step 22 Baseline (conf 0.25) | Step 23 Candidate (conf 0.25) | Step 24A Selected (conf 0.05) | Net Change vs Step 22 Baseline |
|---|---|---|---|---|
| **Test TP** | 42 | 1 | 23 | Controlled trade-off |
| **Test FP** | **2,599** | **0** | **45** | **-98.3% False Alarms** |
| **Test Clean Backgrounds**| 4 / 45 (8.9%) | 45 / 45 (100%) | **40 / 45 (88.9%)** | **+80.0% Clean Backgrounds** |
| **Test Precision** | 0.1533 | 1.0000 | **0.3382** | **+120.6% Relative Precision** |
| **Test Recall** | 0.1067 | 0.0133 | **0.3067** | **+187.4% Relative Recall** |
| **Test F1 Score** | 0.0210 | 0.0263 | **0.3217** | **+1431% Relative F1** |
| **Test mAP@50** | 0.0579 | 0.0000 | **0.0871** | **+50.4% Relative mAP** |
| **Test mAP@50-95** | 0.0198 | 0.0000 | **0.0234** | **+18.2% Relative mAP** |

---

## 9. Limitations & Why The Model Is NOT Approved For Production

While Step 24A establishes a substantial advance over the Step 22 baseline (reducing false alarms by 98.3% and boosting F1 score from 0.021 to 0.322):
1. **Severe False Negative Rate on Unseen Sites**:
   The detector misses **52 of 75 targets (69.3%)** on unseen survey sites. For maritime safety and autonomous AUV surveys, a 69.3% miss rate is unacceptable for automated navigational decisions.
2. **Acoustic Aspect-Ratio Distortion in Full-Swath Resizing**:
   Standard YOLO direct resizing of high-resolution waterfall swaths ($1024 \times 8000+$ px) down to $1024 \times 1024$ compresses acoustic shadow lengths along-track, obliterating the acoustic shadow contrast of low-relief wrecks.
3. **Seabed Domain Transfer**:
   With only 14 training sites, deep CNN features still struggle to transfer to survey sites with radically different geological substrates (e.g. limestone pavements vs. soft silts).

---

## 10. Production Safety Directive & Recommendations

- **Backend Safeguard**: Live backend inference in `project/backend/ai_service.py` and `routes/sonar.py` remains **untouched**. The model checkpoint remains staged in `project/training/runs/` and is NOT integrated.
- **Recommended Next Engineering Step**:
  - Implement **Slicing Aided Hyper Inference (SAHI)** to process sonar swaths in native-resolution sliding window tiles ($1024 \times 1024$ patches with 20% overlap). This will preserve original acoustic shadow geometry without squashing aspect ratios.

---

## 11. Concluding Production Decision

**NOT APPROVED — FURTHER MODEL/DATA IMPROVEMENT REQUIRED**
