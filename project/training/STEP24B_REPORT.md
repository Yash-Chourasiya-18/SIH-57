# STEP 24B REPORT — MARINEEYE TARGET-RECALL / SMALL-TARGET IMPROVEMENT

**Date**: 2026-09-14  
**Project**: MarineEye / AquaLens  
**Dataset**: AI4Shipwrecks (Side-Scan Sonar — 286 swaths, 162 positive, 124 negative)  
**Status**: **NOT APPROVED — FURTHER MODEL/DATA IMPROVEMENT REQUIRED**  
**Compute Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM, CUDA 12.4, PyTorch 2.6.0+cu124)  

---

## 1. Objective

In Step 24A, the acoustic-preserving YOLOv8n detector reduced false alarms by 98.3% while attaining 66.7% recall on validation swaths. However, performance on the held-out test split revealed that **52 of 75 genuine targets (69.3%) were missed**.

The objective of **Step 24B** was to investigate the underlying causes of missed detections—focusing on target size, low contrast, and swath aspect-ratio compression—and determine whether high-resolution tiled training can recover small and degraded targets without re-introducing false alarms.

---

## 2. Dataset Target-Size Analysis (Train & Validation Only)

An analysis was conducted exclusively on the Train and Validation partitions (zero exposure to the Test set):

### Target Bounding Box Area Breakdown:
- **Combined Train + Val Boxes**: 87 bounding boxes
  - **Tiny Targets** ($< 1\%$ of swath area): **6 boxes (6.90%)**
  - **Small Targets** ($1\% \le \text{area} < 5\%$): **19 boxes (21.84%)**
  - **Medium Targets** ($5\% \le \text{area} < 20\%$): **36 boxes (41.38%)**
  - **Large Targets** ($\ge 20\%$ of swath area): **26 boxes (29.89%)**

### Swath Aspect-Ratio & Geometric Compression:
- In the training set, raw side-scan sonar swaths have aspect ratios ranging from **0.092 to 132.92** (mean aspect ratio: 2.73).
- **Geometric Compression Effect**: Downscaling an elongated $1024 \times 8000+$ px waterfall swath directly to a square $1024 \times 1024$ image squashes the along-track dimension by a factor of 8 to 15. A small acoustic debris target of $150 \times 150$ px becomes only $10 \times 15$ pixels in the resized image, severely compromising shadow and highlight features.

---

## 3. Validation Error Analysis (Phase 2)

Detailed inspection of the 15 ground-truth targets across the 29 validation swaths (`EB Allen` and `Pewabic`) at operating confidence 0.05:

- **Detected Targets**: 10 / 15 (66.7% Recall)
- **Missed Targets (FN)**: 5 / 15 (33.3%)

### Missed Target Taxonomy:
1. `EB_Allen_08.png` (Target 1): **Small target** (87.0 $\times$ 495.0 px, area = 1.31%), **extreme low contrast** ($\text{std} = 8.06$, degraded timber scatter embedded in lakebed).
2. `EB_Allen_21.png` (Target 1): Large degraded timber scatter located on the extreme outer edge of the sonar swath.
3. `Pewabic_03.png` (Target 1): Deep wreck section with subtle acoustic shadow.
4. `Pewabic_04.png` (Target 1): **Small target** (437.0 $\times$ 177.0 px, area = 2.47%), subtle shadow.
5. `Pewabic_05.png` (Target 1): **Small target** (277.0 $\times$ 268.0 px, area = 2.34%), subtle shadow.

**Finding**: **3 out of 5 missed validation targets are small targets** ($< 2.5\%$ swath area) where downscaling degraded acoustic shadow lengths below detection thresholds.

---

## 4. High-Resolution Tiled Dataset Generation (Phase 3)

To test whether preserving native resolution recovers small targets, a derived dataset was generated under `project/training/runs/step24b_tiling/`:
- **Source**: Constructed strictly from canonical `images/train` and `images/val` (zero test data).
- **Tiling Grid**: $1024 \times 1024$ native pixel tiles with 200px overlap along-track (stride 824 px).
- **Bounding Box Remapping**: Boxes overlapping $\ge 40\%$ with a tile, or with their center inside the tile and $\ge 25\%$ overlap, were re-mapped to tile local coordinates. Degenerate or clipped slivers were discarded.
- **Resulting Dataset**:
  - **Train Tiles**: 466 tiles (148 positive, 318 negative, 148 boxes).
  - **Validation Tiles**: 110 tiles (43 positive, 67 negative, 43 boxes).
  - **Integrity**: 100% verified programmatic token formatting and coordinate bounds.

---

## 5. Controlled Experiment Configurations (Phase 4)

Three controlled candidates were evaluated:

1. **Candidate A (YOLOv8n Acoustic Full-Swath)**:
   - Architecture: `yolov8n.pt` (3.0M params)
   - Input: Full swath resized to 1024x1024
   - Augmentations: `mosaic=0`, `mixup=0`, `shear=0`, `degrees=5.0`, `scale=0.2`, `hsv_v=0.3`, `flipud=0.5`, `fliplr=0.5`
   - Checkpoint: `project/training/runs/marineeye_yolov8n_acoustic/weights/best.pt`
2. **Candidate B (YOLOv8s Acoustic Full-Swath)**:
   - Architecture: `yolov8s.pt` (11.1M params)
   - Input: Full swath resized to 1024x1024
   - Checkpoint: `project/training/runs/step24a_yolov8s_acoustic/weights/best.pt`
3. **Candidate C (YOLOv8s Tiled Training & Inference)**:
   - Architecture: `yolov8s.pt` (11.1M params)
   - Input: Native-resolution $1024 \times 1024$ tiles
   - Epochs: 31 / 100 (Early stopped: patience 25, best at epoch 6)
   - Training duration: 0.184 h (~11.0 min) on RTX 4050 GPU
   - Inference: Full-swath tiling + coordinate remapping + greedy NMS (IoU 0.40)
   - Checkpoint: `project/training/runs/step24b_yolov8s_tiled/weights/best.pt`

---

## 6. Validation Benchmark & Target-Size Breakdown (Phases 5 & 6)

Evaluated strictly on the 29 validation swaths across all confidence thresholds:

### Sweep Comparison Table:

| Candidate | Conf | TP | FP | FP_bg | FN | Prec | Rec | F1 | Small Rec | Med Rec | Lrg Rec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Cand A (YOLOv8n Full)** | **0.05** | **10** | 20 | **0** | 5 | **0.3333** | **0.6667** | **0.4444** | 0.0000 | **0.8750** | **0.7500** |
| Cand A (YOLOv8n Full) | 0.10 | 7 | 6 | 0 | 8 | 0.5385 | 0.4667 | 0.5000 | 0.0000 | 0.6250 | 0.5000 |
| Cand A (YOLOv8n Full) | 0.15 | 4 | 0 | 0 | 11 | 1.0000 | 0.2667 | 0.4211 | 0.0000 | 0.5000 | 0.0000 |
| Cand B (YOLOv8s Full) | 0.05 | 9 | 33 | 0 | 6 | 0.2143 | 0.6000 | 0.3158 | 0.0000 | 0.7500 | 0.7500 |
| Cand B (YOLOv8s Full) | 0.10 | 2 | 2 | 0 | 13 | 0.5000 | 0.1333 | 0.2105 | 0.0000 | 0.1250 | 0.2500 |
| **Cand C (YOLOv8s Tiled)** | **0.05** | 9 | 110 | 21 | 6 | 0.0756 | 0.6000 | 0.1343 | **0.6667** | **0.8750** | **0.0000** |
| Cand C (YOLOv8s Tiled) | 0.10 | 8 | 61 | 17 | 7 | 0.1159 | 0.5333 | 0.1905 | **0.6667** | 0.7500 | 0.0000 |
| Cand C (YOLOv8s Tiled) | 0.20 | 4 | 18 | 0 | 11 | 0.1818 | 0.2667 | 0.2162 | **0.6667** | 0.2500 | 0.0000 |

### Critical Scientific Insights on Target Scale:
1. **Full-Swath Downsampling Flaw**:
   Candidate A achieves **87.5% recall on medium targets** and **75.0% recall on large targets**, but has **0.0% recall on small targets**. Downsampling large waterfall swaths eliminates small targets.
2. **Tiling Trade-off**:
   Candidate C (tiled) proves the hypothesis: **small-target recall jumped from 0.0% to 66.7%**!
   **However, tiling severely broke large-target recall**: large-target recall collapsed to **0.0000** because large shipwrecks spanning across multiple $1024 \times 1024$ tiles are chopped into fragments. Without holistic context, the tile-level detector misses the ship envelope.
3. **Clutter Re-introduction**:
   Evaluating tiles independently introduced 21 false positives on pure-background swaths on Candidate C, whereas Candidate A maintained **0 false positives** on background swaths.

---

## 7. Model Selection (Phase 7)

Based on the validation priority criteria:
- **Candidate A (`YOLOv8n Acoustic Full-Swath`)** remains the superior overall model on validation:
  - Higher total recall: **0.6667** vs 0.6000
  - Far superior precision: **0.3333** vs 0.0756 (4.4x higher)
  - Far superior F1 score: **0.4444** vs 0.1343 (3.3x higher)
  - Perfect clean background rejection: **`FP_bg = 0`**
- **Frozen Operating Threshold**: **`0.05`**

---

## 8. Single Final Held-Out Test Evaluation (Phase 8)

The frozen candidate was evaluated **exactly once** on the 120 held-out test swaths (75 targets across 13 unseen survey sites):

### Final Test Results:
- **True Positives (TP)**: **23 / 75**
- **False Positives (FP)**: **45** (only 8 on pure background swaths)
- **False Negatives (FN)**: **52**
- **True Negative Backgrounds**: **40 / 45 (88.89% clean rejection)**
- **Precision**: **0.3382**
- **Recall**: **0.3067**
- **F1 Score**: **0.3217**
- **mAP@50**: **0.0871**
- **mAP@50-95**: **0.0234**

### Test Target-Size Recall Breakdown:
- **Tiny Targets** ($< 1\%$ area): **0.0000 Recall** (0 / 10 detected; 10 missed)
- **Small Targets** ($1\% \le \text{area} < 5\%$): **0.1111 Recall** (2 / 18 detected; 16 missed)
- **Medium Targets** ($5\% \le \text{area} < 20\%$): **0.2800 Recall** (7 / 25 detected; 18 missed)
- **Large Targets** ($\ge 20\%$ area): **0.6364 Recall** (14 / 22 detected; 8 missed)

---

## 9. Comparison With Previous Steps

| Metric | Step 22 Baseline | Step 23 Baseline | Step 24A Candidate | Step 24B Candidate |
|---|---|---|---|---|
| **Candidate** | YOLOv8s Baseline | YOLOv8n Acoustic | YOLOv8n Acoustic | YOLOv8n Acoustic |
| **Test Conf Threshold**| 0.25 | 0.25 | 0.05 | **0.05** |
| **Test TP** | 42 | 1 | 23 | **23** |
| **Test FP** | 2,599 | 0 | 45 | **45** |
| **Test FN** | 33 | 74 | 52 | **52** |
| **Test Recall** | 0.1067 | 0.0133 | 0.3067 | **0.3067** |
| **Test Precision** | 0.1533 | 1.0000 | 0.3382 | **0.3382** |
| **Test F1** | 0.0210 | 0.0263 | 0.3217 | **0.3217** |
| **Clean Backgrounds** | 4 / 45 (8.9%) | 45 / 45 (100%) | 40 / 45 (88.9%) | **40 / 45 (88.9%)** |
| **Small/Tiny Test Recall**| ~0% | 0% | 7.1% (2/28) | **7.1% (2/28)** |
| **Large Target Test Recall**| ~20% | 4.5% (1/22) | 63.6% (14/22) | **63.6% (14/22)** |

---

## 10. Limitations & Production Readiness Decision

### Key Limitations:
1. **Small/Tiny Target Blind Spot**:
   Direct swath downscaling creates a critical blind spot for small debris: **26 of 28 small/tiny targets were missed** on unseen test sites.
2. **Tiling Trade-off Dilemma**:
   While sliding-window tiling recovers small targets (boosting validation small recall from 0% to 66.7%), standard tile detectors fragment large shipwrecks, causing large-target recall to collapse to 0% and increasing false alarms on natural rock shelves.
3. **Severe Overall Miss Rate**:
   Missing **52 of 75 targets (69.3%)** on unseen survey sites is unacceptable for production autonomous detection.

### Production Safety Directive:
- The live backend inference code (`project/backend/ai_service.py` and `project/backend/routes/sonar.py`) remains **completely untouched**.
- No weights have been copied to `project/backend/models/`.

---

## 11. Concluding Verdict

**NOT APPROVED — FURTHER MODEL/DATA IMPROVEMENT REQUIRED**
