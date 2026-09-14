# STEP 24C REPORT — MARINEEYE HYBRID FULL-SWATH + TILED DETECTION

**Date**: 2026-09-14  
**Project**: MarineEye / AquaLens  
**Dataset**: AI4Shipwrecks (Side-Scan Sonar — 286 swaths, 162 positive, 124 negative)  
**Status**: **NOT APPROVED — FURTHER MODEL/DATA IMPROVEMENT REQUIRED**  
**Compute Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM, CUDA 12.4, PyTorch 2.6.0+cu124)  

---

## 1. Objective

Step 24B revealed the fundamental dilemma of single-scale detection in side-scan sonar waterfall swaths:
1. **Full-Swath Downsampling** compresses along-track sonar lines (swaths up to 132:1 aspect ratio), reliably detecting large wrecks (63.6% recall) but blinding the model to small targets (**only 11.1% recall on small targets, 0% on tiny targets**).
2. **Pure Tiled Inference** preserves native pixel resolution and recovers small targets (66.7% recall on validation), but chops large shipwrecks into fragments, collapsing large-wreck recall to 0% and introducing false alarms.

The objective of **Step 24C** was to construct, benchmark, and evaluate a **Hybrid Full-Swath + Tiled Detection Architecture** that unifies full-swath context for large wrecks with native-resolution tile inference for small debris.

---

## 2. Models Used

Both models were sourced from verified, completed checkpoints without retraining:

1. **Full-Swath Detector**:
   - Model: YOLOv8n Acoustic (`project/training/runs/marineeye_yolov8n_acoustic/weights/best.pt`)
   - Parameters: 3,011,043 (8.1 GFLOPs)
   - Input: Full-resolution swath resized to $1024 \times 1024$
   - Specialization: Broad context, medium/large hull structures, nadir tracking.
2. **Tiled Detector**:
   - Model: YOLOv8s Tiled (`project/training/runs/step24b_yolov8s_tiled/weights/best.pt`)
   - Parameters: 11,135,987 (28.4 GFLOPs)
   - Input: $1024 \times 1024$ native pixel tiles
   - Specialization: Fine acoustic highlights, localized shadow details, small timber fragments.

---

## 3. Hybrid Architecture & Tiling Configuration

Implemented in [`project/training/step24c_hybrid_inference.py`](file:///d:/DOWNLOADS/aquaLens-main/aquaLens-main/project/training/step24c_hybrid_inference.py):

- **Tiling Grid**: Native $1024 \times 1024$ square tiles with 200px overlap along-track (stride 824 px).
- **Coordinate Remapping**: Every tile prediction $[tx_1, ty_1, tx_2, ty_2]$ within window $(x_0, y_0)$ is re-mapped to canonical swath coordinates:
  $$gx_1 = tx_1 + x_0, \quad gy_1 = ty_1 + y_0, \quad gx_2 = tx_2 + x_0, \quad gy_2 = ty_2 + y_0$$
- **Duplicate Suppression & Fusion**:
  - Full-swath predictions form the primary anchor set.
  - Tiled detections with relative predicted area $\le 0.10$ of the swath are introduced as small-target candidates.
  - If a tiled box overlaps a full-swath box with $\text{IoU} \ge 0.35$, it is merged as a confirmed duplicate, retaining the higher-confidence envelope.
  - Tiled detections that do not overlap any full-swath detection are accepted as recovered small targets.

---

## 4. Controlled Validation Fusion Experiments (Phases 3, 4, 5)

All fusion strategies were benchmarked strictly on the 29 validation swaths (15 GT targets, 14 backgrounds):

| Strategy | Full Conf | Tile Conf | Tile Area Gating | TP | FP | FP_bg | FN | Prec | Rec | F1 | Small Rec | Lrg Rec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Strategy A (Full Only)** | 0.05 | — | — | 10 | 20 | **0** | 5 | **0.3333** | 0.6667 | **0.4444** | 0.0000 | **0.7500** |
| **Strategy B (Tile Only)** | — | 0.10 | — | 8 | 61 | 17 | 7 | 0.1159 | 0.5333 | 0.1905 | 0.6667 | 0.0000 |
| **Strategy C1 (Unbounded)** | 0.05 | 0.10 | none | 12 | 75 | 17 | 3 | 0.1379 | 0.8000 | 0.2353 | 0.3333 | 0.7500 |
| **Strategy C2 (Unbounded)** | 0.05 | 0.15 | none | 12 | 57 | 11 | 3 | 0.1739 | 0.8000 | 0.2857 | 0.3333 | 0.7500 |
| **Strategy C3 (Unbounded)** | 0.05 | 0.20 | none | 11 | 33 | 0 | 4 | 0.2500 | 0.7333 | 0.3729 | 0.3333 | 0.7500 |
| **Strategy C6 (Size-Aware)** | 0.05 | 0.10 | $\text{area} \le 0.10$ | 12 | 54 | 0 | 3 | 0.1818 | 0.8000 | 0.2963 | 0.3333 | 0.7500 |
| **Strategy C7 (Size-Aware)** | **0.05** | **0.15** | **$\text{area} \le 0.10$** | **12** | **43** | **0** | **3** | **0.2182** | **0.8000** | **0.3429** | **0.3333** | **0.7500** |
| **Strategy C8 (Size-Aware)** | 0.05 | 0.20 | $\text{area} \le 0.10$ | 11 | 33 | 0 | 4 | 0.2500 | 0.7333 | 0.3729 | 0.3333 | 0.7500 |

### Key Validation Findings:
1. **Size-Aware Fusion Eliminates Background Clutter**: In unconstrained Strategy C2, tiled detections caused 11 false alarms on pure background swaths. By adding the size-aware gate ($\text{area} \le 0.10$), pure background false alarms fell to **0**, while validation recall reached **80.0%** (12 of 15 targets detected).
2. **Small Targets Recovered**: Strategy C7 successfully recovered small targets on *Pewabic* and *EB Allen* without losing large targets (Large Target Recall remained 75.0%).

---

## 5. Visual Validation Overlays (Phase 6)

Visual diagnostic overlays were generated under `project/training/runs/step24c_validation_diagnostics/`:
- **Recoveries**: Confirmed small targets recovered by tiled inference (e.g. *Pewabic_04* shadow envelope).
- **Duplicate Suppression**: Full-swath and tiled boxes successfully unified with zero redundant boxes.
- **Background Integrity**: Zero false alarms on pure background swaths (*EB_Allen_01*, *Pewabic_01*).

---

## 6. Selected Hybrid Strategy (Phase 7)

**Strategy C7 (Size-Aware Hybrid)** was frozen as the single candidate for held-out testing:
- Full-swath confidence threshold: **`0.05`**
- Tiled confidence threshold: **`0.15`**
- Tile size / overlap: **`1024 / 200`** (stride 824)
- Fusion IoU duplicate suppression: **`0.35`**
- Maximum tiled relative area: **`0.10`**

---

## 7. Single Final Held-Out Test Evaluation (Phase 8)

The frozen hybrid pipeline was evaluated **exactly once** across the 120 held-out test swaths (75 targets across 13 unseen survey sites, 45 backgrounds):

### Test Performance:
- **True Positives (TP)**: **27 / 75** (up from 23 in Step 24B)
- **False Positives (FP)**: **129** (30 on pure background swaths)
- **False Negatives (FN)**: **48 / 75** (down from 52 in Step 24B)
- **Clean TN Backgrounds**: **35 / 45 (77.78%)**
- **Precision**: **0.1731**
- **Recall**: **0.3600**
- **F1 Score**: **0.2338**

### Test Target-Size Recall Breakdown:
- **Tiny Targets** ($< 1\%$ area): **0.0000 Recall** (0 / 10 detected; 10 missed)
- **Small Targets** ($1\% \le \text{area} < 5\%$): **0.5000 Recall** (**9 / 18 detected**; up from 2 / 18 in Step 24B)
- **Medium Targets** ($5\% \le \text{area} < 20\%$): **0.2000 Recall** (5 / 25 detected; 20 missed)
- **Large Targets** ($\ge 20\%$ area): **0.5909 Recall** (13 / 22 detected; largely preserved vs 14 / 22)

---

## 8. Comparison Against Step 24B

| Metric | Step 24B (Full-Swath Only) | Step 24C (Hybrid Full + Tiled) | Net Change |
|---|---|---|---|
| **True Positives (TP)** | 23 / 75 | **27 / 75** | **+4 Real Targets Recovered** |
| **Small-Target Recall** | 0.1111 (2 / 18) | **0.5000 (9 / 18)** | **+350% Relative Improvement** |
| **Large-Target Recall** | 0.6364 (14 / 22) | **0.5909 (13 / 22)** | **Maintained Large Hull Detection** |
| **Overall Test Recall** | 0.3067 | **0.3600** | **+17.4% Relative Improvement** |
| **False Positives (FP)** | 45 | 129 | +84 False Positives |
| **Clean Backgrounds** | 40 / 45 (88.9%) | 35 / 45 (77.8%) | -5 Clean Backgrounds |
| **Test Precision** | 0.3382 | 0.1731 | Diluted by Tiled Seabed False Alarms |
| **Test F1 Score** | 0.3217 | 0.2338 | -0.0879 |

---

## 9. Limitations & Scientific Findings

1. **Small-Target Recovery Confirmed**:
   The hybrid strategy achieved its primary architectural goal: **small target recall surged from 11.1% to 50.0%** (9 of 18 small targets recovered), proving that native-resolution tiling overcomes the downsampling resolution bottleneck.
2. **False Positive Trade-Off on Complex Seabeds**:
   On unseen survey sites with rugged geological shelves, native-resolution tiles lack full-swath context, causing natural rock shadows to trigger tiled false alarms (pushing test FPs from 45 to 129).
3. **Severe Overall Miss Rate Remains**:
   Despite recovering 4 additional targets, **48 of 75 targets (64.0%) remain undetected**, including all 10 tiny targets.
4. **Conclusion**:
   For autonomous maritime navigation and sonar surveys, a 64.0% target miss rate combined with 17.3% precision cannot be deployed without human supervision.

---

## 10. Production Safety Directive

- Live backend inference code (`project/backend/ai_service.py`, `project/backend/routes/sonar.py`) remains **completely untouched**.
- No models have been moved to `project/backend/models/`.
- All pipelines and checkpoints remain staged in training artifact directories.

---

## 11. Concluding Production Decision

**NOT APPROVED — FURTHER MODEL/DATA IMPROVEMENT REQUIRED**
