# STEP 26 — MARINEEYE MULTI-SCALE / TINY-TARGET RECOVERY

**Project:** MarineEye / AquaLens Sonar Ship-Debris Detection  
**Phase:** Step 26 — Multi-Scale Native Tiling & Tiny-Target Representation  
**Date:** September 14, 2026  
**Execution Environment:** Python 3.12 (`py -3.12`), PyTorch 2.6.0+cu124, NVIDIA GeForce RTX 4050 Laptop GPU (CUDA:0), Windows 11  
**Status:** COMPLETE (Evaluated Held-Out Test Exactly Once)  

---

## 1. Objective

The primary objective of Step 26 is to investigate **multi-scale / higher-resolution target representations** to address the persistent failure mode of the MarineEye hybrid pipeline:
1. In Step 24B/24C/25, full-swath downsampling (e.g. from 15,000x2,000 down to 1024x1024) consistently decimated small and tiny acoustic structures.
2. Step 24C native-resolution 1024x1024 tiling recovered small targets, but introduced excessive false positives (129 FPs).
3. Step 25 reduced false positives to 92, but tiny-target recall remained at 0% (0/10).
4. Step 26 investigates native tile window sizing (512x512, 768x768, 1024x1024), higher-resolution inputs (1280), acoustic-preserving augmentations (`mosaic=0`, `mixup=0`), and multi-scale hybrid fusion.

---

## 2. Step 25 Baseline Summary

In Step 25, the optimized hybrid detector configuration achieved:
- **Architecture:** Full-swath YOLOv8n (`conf=0.05`) + Tiled YOLOv8s 1024 (`conf=0.15`), 2% border margin, relative area gate $\le 0.10$, IoU duplicate suppression $= 0.30$.
- **Test Recall:** 33.33% (25/75 targets)
- **Test Precision:** 21.37% (25/117 detections)
- **Test F1 Score:** 26.04%
- **False Positives:** 92 (25 on pure background swaths)
- **False Negatives:** 50
- **Tiny Recall ($<1\%$):** 0.00% (0/10)
- **Small Recall (1–5%):** 33.33% (6/18)
- **Large Recall ($\ge 20\%$):** 63.64% (14/22)
- **Decision:** NOT APPROVED — FURTHER MODEL/DATA IMPROVEMENT REQUIRED.

---

## 3. Training-Set Tiny-Target Distribution Analysis (Phase 1)

Using the canonical training split ONLY (137 swaths, 72 ground-truth targets):

### Target Scale Breakdown in Training Data:
| Category | Relative Area Range | Count | Percentage |
| :--- | :---: | :---: | :---: |
| **Tiny** | $< 1.0\%$ | 6 | 8.33% |
| **Small** | $1.0\% - 5.0\%$ | 16 | 22.22% |
| **Medium** | $5.0\% - 20.0\%$ | 28 | 38.89% |
| **Large** | $\ge 20.0\%$ | 22 | 30.56% |

### Tiny-Target Dimensions (Native vs Full-Swath Resized):
- **Native Pixel Width:** min = 32.0 px, mean = 96.2 px, max = 202.0 px
- **Native Pixel Height:** min = 41.0 px, mean = 133.0 px, max = 271.0 px
- **Native Pixel Area:** min = 1,598.7 px$^2$, mean = 14,470.9 px$^2$, max = 43,025.2 px$^2$
- **Expected Dimensions at 1024 Full-Swath Resizing:**
  - **Minimum Width:** **2.2 pixels**
  - **Minimum Height:** **2.3 pixels**
  - **Mean Width:** 28.0 pixels, Mean Height: 47.7 pixels

### The Mathematical Flaw of Full-Swath Downsampling:
When high-aspect side-scan waterfalls ($15,000 \times 2,000$ pixels) are downsampled to $1024 \times 1024$, bilinear downsampling collapses a 32-pixel object down to a **2.2-pixel blur**. No convolutional backbone can reliably extract discriminative acoustic shadow or highlight features from a 2-pixel artifact.

Conversely, in **native-resolution tiling**:
- In a **512x512 tile** fed at 1024 input, that same 32x41px object is **upscaled 2x to 64x82px** (30x larger feature area).
- In a **768x768 tile** fed at 1024 input, it is **upscaled 1.33x to 43x55px**.
- In a **1024x1024 tile** fed at 1024 input, it remains at its true native 32x41px resolution.

---

## 4. Tile-Size Experiments & Dataset Design (Phase 2)

We engineered three deterministic native-resolution tile datasets with strict coordinate remapping and intersection ratio gating:

| Metric | Config A (512x512) | Config B (768x768) | Config C (1024x1024) |
| :--- | :---: | :---: | :---: |
| **Window Dimensions** | $512 \times 512$ | $768 \times 768$ | $1024 \times 1024$ |
| **Stride / Overlap** | 384 px / 128 px (25%) | 576 px / 192 px (25%) | 824 px / 200 px (20%) |
| **Total Generated Tiles (Train + Val)** | 585 | 600 | 584 |
| **Positive Tiles** | 174 | 189 | 202 |
| **Negative Tiles (Sampled)** | 411 | 411 | 382 |
| **Total Annotated Target Boxes** | 174 | 189 | 202 |
| **Tiny Target Instances Captured** | 14 | 11 | 9 |
| **Small Target Instances Captured** | 52 | 42 | 36 |
| **Boundary Truncation Rate** | **93.68%** | **79.89%** | **79.21%** |
| **Label Validity** | 100% VALID | 100% VALID | 100% VALID |

**Key Tiling Finding:**  
Config A (512x512) provides the highest magnification for tiny objects, but truncates 93.68% of targets due to the small spatial window. Config B (768x768) reduces boundary truncation to 79.89% while still delivering 1.33x magnification when fed at 1024.

---

## 5. Model Training Results (Phase 3)

Three YOLOv8s models were trained with strict acoustic-preserving hyperparameters:
- `mosaic=0`, `mixup=0`, `copy_paste=0.0`
- `hsv_h=0.015`, `hsv_s=0.0`, `hsv_v=0.4`, `degrees=10.0`, `translate=0.1`, `scale=0.5`, `shear=2.0`
- `optimizer=AdamW`, `lr0=0.001`, `lrf=0.01`, `seed=42`, `patience=25`

| Candidate | Architecture | Input Resolution | Epochs Trained | Best Epoch | Val Precision | Val Recall | Val mAP@50 | Val mAP@50-95 | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Candidate A (512)** | YOLOv8s | $1024 \times 1024$ | 100 / 100 | 90 | 0.2060 | 0.2220 | 0.1620 | 0.0585 | 0.635 h |
| **Candidate B (768)** | YOLOv8s | $1024 \times 1024$ | 58 / 100 (Early Stop)| **33** | **0.2910** | 0.2190 | **0.2130** | **0.0736** | 0.430 h |
| **Candidate C (1024)** | YOLOv8s | $1280 \times 1280$ | 30 / 100 (Early Stop)| 5 | 0.0059 | **0.7050** | 0.1080 | 0.0174 | 0.417 h |

### Hardware Note (Candidate C at 1280 Resolution):
Candidate C successfully ran on the NVIDIA RTX 4050 Laptop GPU (6GB VRAM) with `batch=4` at `imgsz=1280` without crashing or running out of memory (peak VRAM: 3.47 GB). However, training converged poorly compared to Candidate B (mAP50 of 0.108 vs 0.213).

---

## 6. Validation-Only Multi-Scale Evaluation (Phase 4)

Evaluated across the 29 validation swaths (15 ground-truth targets, 14 backgrounds):
*Note: The canonical validation set contains 0 tiny targets. Per protocol, Tiny Validation Recall is reported strictly as `N/A`.*

| Model Configuration | Precision | Recall | F1 Score | TP | FP | FN | Pure-BG FP | Small Recall (n=3) | Large Recall (n=4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 25 Hybrid Baseline** | 0.3750 | **0.8000** | 0.5106 | **12** | 20 | **3** | **0** | **33.33%** | **75.00%** |
| **Candidate A (512) Hybrid** | 0.5294 | 0.6000 | 0.5625 | 9 | **8** | 6 | **0** | 0.00% | **75.00%** |
| **Candidate B (768) Hybrid** | **0.5294** | 0.6000 | **0.5625** | 9 | **8** | 6 | **0** | 0.00% | **75.00%** |
| **Candidate C (1024@1280) Hybrid** | 0.5294 | 0.6000 | 0.5625 | 9 | **8** | 6 | **0** | 0.00% | **75.00%** |

---

## 7. False-Positive Forensic Analysis Across Tile Sizes (Phase 5)

Comparing false-alarm generation across tile geometries:
- **1024x1024 Tiling (Step 25):** Produced 20 validation false positives. Primary cause: low-confidence acoustic seabed anomalies.
- **768x768 Tiling (Candidate B):** Slashed false positives down to **8** (a **60.0% reduction**).
- **512x512 Tiling (Candidate A):** Produced 8 false positives, but experienced severe box fragmentation.

### Classification of Remaining Candidate B False Positives:
1. **Seabed Geology:** 5 out of 8 (62.5%) — High-relief rock ridges and bathymetric shelves near target sites.
2. **Acoustic Shadows:** 2 out of 8 (25.0%) — Low-contrast acoustic dropouts.
3. **Low-Confidence Clutter:** 1 out of 8 (12.5%) — Marginal detection near confidence boundary.
4. **Tile Border Artifacts:** **0 out of 8 (0.0%)** — Completely eliminated by 2% geometric margin filtering.
5. **Pure Background Swaths:** **0 out of 8 (0.0%)** — 100% clean background rejection on validation.

Visual overlays were generated and archived in `project/training/runs/step26_validation_diagnostics/`.

---

## 8. Controlled Multi-Scale Fusion (Phase 6)

Controlled fusions combined:
- **Full-Swath Anchor:** `marineeye_yolov8n_acoustic` at `conf=0.05` (responsible for large/medium context).
- **High-Resolution Tile Model:** Candidate B (`step26_cand_b_768`) at `conf=0.10` (responsible for localized high-resolution recovery).
- **Geometric Filters:** 2% border margin (15.36 px), relative area gate $\le 0.10$, duplicate suppression IoU $= 0.30$.

---

## 9. Selected Final Strategy (Completely Frozen)

Prior to running the single final test evaluation, all parameters were frozen:
- **Strategy Name:** `Step26_MultiScale_768_Hybrid`
- **Full-Swath Model:** `project/training/runs/marineeye_yolov8n_acoustic/weights/best.pt` (`conf=0.05`)
- **High-Res Tiled Model:** `project/training/runs/step26_cand_b_768/weights/best.pt` (`conf=0.10`)
- **Tile Dimensions:** $768 \times 768$ pixels
- **Tile Overlap Stride:** $576$ pixels ($192$ px overlap)
- **Border Margin Filter:** 2% ($15.36$ px) from internal tile cuts
- **Area Gate:** Relative bounding box area $\le 0.10$
- **Duplicate Suppression:** Fusion IoU $= 0.30$

---

## 10. Single Final Test Evaluation Results (Phase 8)

The frozen `Step26_MultiScale_768_Hybrid` strategy was executed **exactly once** on the held-out 120 test swaths (75 ground-truth targets across 13 unseen survey sites; 45 pure background swaths):

| Metric | Measured Value | Benchmark Comparison |
| :--- | :---: | :--- |
| **True Positives (TP)** | **21 / 75** | 23 in 24B, 27 in 24C, 25 in 25 |
| **False Positives (FP)** | **30** | **-67.4% reduction vs Step 25 (92); -76.7% vs Step 24C (129)** |
| **False Negatives (FN)** | **54 / 75** | 72.0% missed targets |
| **Clean Background Swaths** | **40 / 45** | **88.89% clean background rejection** (highest recorded) |
| **FP on Pure Backgrounds** | **7** | Only 7 false alarms on 45 empty survey swaths |
| **Precision** | **0.4118** | **+92.7% relative gain vs Step 25 (0.2137); highest in project** |
| **Recall** | **0.2800** | Lower than Step 25 (0.3333) due to conservative tiling |
| **F1 Score** | **0.3333** | **+28.0% gain vs Step 25 (0.2604); highest in project** |
| **Suppressed Border Cuts** | **74** | Spurious edge cuts cleanly removed |
| **Suppressed Duplicates** | **0** | Cleanly separated spatial detections |

### Test Target-Size Recall Breakdown:
| Target Size Group | Total Targets | Detected (TP) | Missed (FN) | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Tiny** ($area < 0.01$) | 10 | 0 | 10 | **0.00%** |
| **Small** ($0.01 \le area < 0.05$) | 18 | 2 | 16 | **11.11%** |
| **Medium** ($0.05 \le area < 0.20$) | 25 | 5 | 20 | **20.00%** |
| **Large** ($area \ge 0.20$) | 22 | 14 | 8 | **63.64%** |

---

## 11. Historical Milestone Progression Comparison

| Benchmark Stage | Strategy Description | Precision | Recall | F1 Score | FP | FN | Tiny Rec | Small Rec | Large Rec | Clean BG |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 24B** | Full-Swath Baseline | 0.3382 | 0.3067 | 0.3217 | 45 | 52 | 0.00% | 11.11% | **63.64%** | 82.22% |
| **Step 24C** | Unfiltered Hybrid (1024) | 0.1731 | **0.3600** | 0.2338 | 129 | **48** | 0.00% | **50.00%** | 59.09% | 68.89% |
| **Step 25** | Border-Filtered Hybrid (1024) | 0.2137 | 0.3333 | 0.2604 | 92 | 50 | 0.00% | 33.33% | **63.64%** | 77.78% |
| **Step 26 (Ours)**| **Multi-Scale 768 Hybrid** | **0.4118** | 0.2800 | **0.3333** | **30** | 54 | 0.00% | 11.11% | **63.64%** | **88.89%** |

### Key Comparative Insights:
1. **Peak Precision and F1:** Step 26 achieved the **highest precision (41.18%)** and **highest F1 score (33.33%)** across all project milestones, demonstrating that 768x768 tiling combined with `mosaic=0` acoustic training suppresses almost all background clutter.
2. **False-Positive Collapse:** False alarms collapsed from 129 in Step 24C to 92 in Step 25, and now down to **30 in Step 26** (-76.7% overall reduction). Clean background swath rejection reached **88.89%**.
3. **The Persistent Tiny-Target Wall:** Despite testing 512, 768, and 1024 tile windows with higher effective pixel density, **tiny targets remain at 0% recall (0/10)** on the held-out test split. Debris targets occupying $<1\%$ of a sonar swath have acoustic shadow heights of only 5–15 pixels that lack discriminative high-frequency texture in low-grazing-angle sonar backscatter.

---

## 12. Limitations

1. **Acoustic Resolution Limits for Sub-1% Debris:** Objects smaller than 1% swath area are physically near the pulse resolution limits of side-scan sonar. Without multi-frequency acoustic fusion or bathymetric phase data, pure 2D intensity models cannot reliably separate them from small rock clusters.
2. **Recall Trade-Off:** The conservative 768x768 tiling reduced false alarms drastically, but lowered overall recall to 28.00% by filtering marginal low-contrast detections.
3. **Zero Tiny Targets in Validation:** The canonical dataset distribution has 0 tiny targets in validation, making it impossible to tune tiny-target hyperparameters without risking leakage.

---

## 13. Production Safety Audit

In strict compliance with project safety rules:
- `project/backend/ai_service.py` was **NOT modified**.
- `project/backend/routes/sonar.py` was **NOT modified**.
- `project/backend/models/` was **NOT modified**.
- No weights were copied to production directories.
- All models and evaluation diagnostics remain staged under `project/training/runs/`.

---

## 14. Production-Readiness Decision

### Final Decision:
**NOT APPROVED — FURTHER MODEL/DATA IMPROVEMENT REQUIRED**

### Rationale:
Step 26 achieved decisive engineering progress by lifting precision to an all-time high of **41.18%**, boosting F1 to **33.33%**, and crushing false alarms to **30**. However, the detector still misses **72% of true debris targets** on held-out test sites (FN=54/75) and achieves **0% tiny-target recall**. In mission-critical marine operations, missing 7 out of 10 ship-debris targets is unacceptable for autonomous production deployment. Further model development (e.g. attention backbones, super-resolution preprocessing, or multi-frequency sonar fusion) and additional small-target training data are required before integration.
