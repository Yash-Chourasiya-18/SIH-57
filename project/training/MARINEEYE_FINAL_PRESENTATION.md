# MarineEye — Final Technical Presentation

---

### Slide 1 — Title
## MarineEye
### AI-Assisted Side-Scan Sonar Anomaly Intelligence & Tactical Risk Engine
- **Focus Area**: Underwater Acoustic Debris Detection, Multimodal Evidence Fusion, and Hydrographic Survey Support
- **Platform**: Multi-Scale YOLOv8 Hybrid Inference + Deterministic Acoustic Profiling + 5-Factor Risk Engine
- **Core Principle**: Human-in-the-Loop Decision Support with Strict Geolocation Integrity

---

### Slide 2 — Problem Statement
## The Underwater Acoustic Anomaly Challenge
- **Massive Swath Volumes**: Modern side-scan sonar surveys generate hundreds of kilometers of high-aspect waterfall acoustic imagery (often $15,000 \times 2,000$ pixels per survey line).
- **Acoustic Ambiguity**: Underwater ship debris, lost cargo, and maritime hazards share visual characteristics with rocky outcrops, sand dunes, and seafloor depressions.
- **Operator Fatigue**: Manual human inspection of continuous waterfall imagery leads to fatigue, missed targets, and inconsistent risk classification.
- **Physical Sensor Constraints**: Grazing angles, acoustic shadow dropouts, and transducer motion blur complicate automated perception.

---

### Slide 3 — Proposed Solution
## MarineEye: Assistive AI for Hydrographic Operators
- **Not an Autopilot**: MarineEye does not steer vessels or make autonomous decisions. It acts as an **expert visual co-pilot** for hydrographic survey teams.
- **Multi-Scale Detection**: Combines global full-swath context with localized high-resolution native tiling.
- **Independent Three-Tier Intelligence**:
  1. **ML Detection Confidence**: Exact statistical probability from acoustic neural network.
  2. **Image-Derived Acoustic Evidence**: Deterministic evaluation of backscatter, texture entropy, and shadow extent.
  3. **Operational Risk Assessment**: Multi-criteria risk scoring for navigational safety and environmental triage.
- **Physical Honesty**: Coordinates are displayed only when verified telemetry exists; zero GPS fabrication.

---

### Slide 4 — System Architecture
## End-to-End Pipeline Architecture

```
                 Side-Scan Sonar Image Upload
                              │
           ┌──────────────────┴──────────────────┐
           │ Optional Verified Telemetry Payload  │
           │ (Lat, Lon, Depth, Heading, Ping ID)  │
           └──────────────────┬──────────────────┘
                              ▼
            Acoustic Preprocessing & Normalization
                              │
               ┌──────────────┴──────────────┐
               ▼                             ▼
      Full-Swath Global Context      Native 768 Tile Windows
       (YOLOv8n Acoustic Anchor)      (Localized High-Res)
               └──────────────┬──────────────┘
                              ▼
            Geometric Filtering & NMS Fusion
                              │
                              ▼
        [1] ML Detection Confidence (Exact Softmax %)
                              +
        [2] Image-Derived Acoustic Evidence
            ├── Backscatter Intensity (dB)
            ├── Shannon Texture Entropy
            ├── Contrast Ratio
            ├── Grazing Shadow Length (m)
            └── Deterministic Strength (WEAK | MODERATE | STRONG)
                              │
                              ▼
        [3] 5-Factor Operational Risk Engine
            (Hazard, Dimensions, Depth, Signature, OOD Uncertainty)
                              │
                              ▼
        Tactical Result Dossier & Operator Interface
        ├── Native Pixel Bounding Box Coordinates
        ├── Geolocation Status (VERIFIED vs. Honest UNAVAILABLE)
        ├── Human-in-the-Loop Operational Safety Disclaimer
        └── Full Audit Exports (JSON Manifest & Tabular CSV)
```

---

### Slide 5 — Dataset & Experimental Methodology
## AI4Shipwrecks Dataset (NOAA / Thunder Bay)
- **Source**: AI4Shipwrecks Benchmark Dataset from Thunder Bay National Marine Sanctuary (Lake Huron).
- **Acoustic Sensor**: Marine Sonic Technology side-scan sonar operating at high frequency.
- **Target Category**: Single-class `Ship Debris` (wrecks, structural wreckage, maritime debris).
- **Split Distribution**:
  - **Train**: 137 swaths, 72 ground-truth targets.
  - **Validation**: 29 swaths, 15 ground-truth targets, 14 clean seabed backgrounds (0 tiny targets).
  - **Held-Out Test**: 120 swaths, 75 ground-truth targets, 45 clean seabed backgrounds.
- **Strict Site-Level Disjoint Splitting**: Wrecks in the test split (e.g., W.H. Gilbert) were **never seen** during model training or validation, ensuring true generalization testing.

---

### Slide 6 — AI Detection Model
## YOLOv8 Acoustic Detector
- **Base Architecture**: YOLOv8n (`ultralytics.nn.tasks.DetectionModel`, 72 fused layers).
- **Model Size**: 3,011,043 parameters (3.01M), 20.7 GFLOPs at $1024 \times 1024$.
- **Weights Preserved**: Frozen model weights (`marineeye_yolov8n_acoustic/weights/best.pt`).
- **Critical Conceptual Separation**:
  - **Detection**: Spatial localization bounding box $[x_1, y_1, x_2, y_2]$.
  - **Confidence**: Model feature activation probability (e.g., $11.7\%$).
  - **Accuracy**: Dataset-level statistical metric over many trials.
  - **Rule**: Single-prediction confidence is **never** labeled as "accuracy".

---

### Slide 7 — Multi-Scale Hybrid Detection
## Resolving the Downsampling Dilemma
- **The Problem**: Side-scan swaths ($15,000 \times 2,000$) downsampled to $1024 \times 1024$ compress small targets (<32px native) to **2.2 pixels**, destroying acoustic shadows.
- **The Solution (Multi-Scale 768 Hybrid)**:
  1. **Full-Swath Anchor**: Evaluates global acoustic morphology at `conf=0.05` for large/medium wrecks.
  2. **Native 768 Tiling**: Slides $768 \times 768$ windows with $25\%$ overlap (576 px stride) at native resolution.
  3. **Geometric Filtering**: 2% border margin filter strips internal window boundary artifacts.
  4. **Area Gating**: Restricts tiled predictions to relative area $\le 0.10$ to prevent duplicate full-wreck cuts.
  5. **NMS Suppression**: Merges overlapping anchor and tile candidates at $\text{IoU}=0.30$.

---

### Slide 8 — Acoustic Evidence Pipeline
## Transparent, Image-Derived Evidence
- **Not a Black Box**: MarineEye calculates physical acoustic metrics directly from the bounding box ROI:
  - **Backscatter Intensity**: Mean log-scaled intensity within target silhouette ($dB$).
  - **Shannon Texture Entropy**: Statistical measure of acoustic speckle and structural complexity ($0.0 - 1.0$).
  - **Contrast Ratio**: Highlight brightness relative to adjacent ambient seabed background.
  - **Acoustic Shadow Length**: Pixel shadow extent mapped to approximate physical meters using grazing geometry.
- **Deterministic Strength Assessment**:
  - **`STRONG`**: $\ge 3$ physical indicators satisfied (contrast $\ge 2.5$, entropy $\ge 0.70$, shadow $\ge 2.0\text{ m}$, backscatter $\ge -18\text{ dB}$).
  - **`MODERATE`**: $\ge 2$ physical indicators satisfied.
  - **`WEAK`**: $< 2$ physical indicators satisfied.
- **Integrity Notice**: "Image-derived acoustic evidence metrics are uncalibrated without transducer/radiometric sonar calibration data."

---

### Slide 9 — Operational Risk Engine
## 5-Factor Navigational & Environmental Risk Model
- **Core Principle**: **$\text{Risk Score} \ne \text{ML Confidence}$**. A low-confidence target in shallow shipping lanes represents severe risk; a high-confidence target in an abyssal trench represents low navigational risk.
- **Existing Formula & Weights**:
  $$\text{Risk Score} = 0.30 \cdot O_{\text{hazard}} + 0.25 \cdot D_{\text{phys}} + 0.15 \cdot V_{\text{depth}} + 0.25 \cdot S_{\text{acoustic}} + 0.05 \cdot U_{\text{ood}}$$
- **Factor Breakdown**:
  1. **Object Hazard ($30\%$)**: Intrinsic hazard level of target class (`Ship Debris` = high snag hazard).
  2. **Physical Dimensions ($25\%$)**: Target bounding box width and height footprint.
  3. **Depth Vulnerability ($15\%$)**: Proximity to surface draft clearances.
  4. **Acoustic Signature ($25\%$)**: Backscatter intensity and acoustic shadow relief.
  5. **OOD Uncertainty ($5\%$)**: Distance from training feature distribution.
- **Outputs**: Score ($0 - 100$), Category (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), and actionable recommendation.

---

### Slide 10 — Geolocation Integrity
## Zero-Fabrication Geolocation Policy
> *"Raw acoustic sonar images may not contain embedded spatial coordinates. MarineEye strictly preserves coordinate integrity and never fabricates latitude/longitude. Coordinates are displayed only when verified georeferencing metadata or navigation logs are available."*

- **Honest Handling**:
  - **No Telemetry Provided**: Latitude = `null`, Longitude = `null`, Status = `"UNAVAILABLE"`.
  - **Verified Telemetry Provided**: Navigation logs, NMEA sentences, or GeoTIFF headers are validated and displayed with the `"VERIFIED"` green badge.
- **No Hallucinated GPS**: Demo coordinates for unreferenced swaths are strictly labeled as uncalibrated survey reference approximations, not real satellite fixes.

---

### Slide 11 — Verified Experimental Results
## Empirical Held-Out Test Evaluation
*Evaluated on 120 held-out test swaths (75 targets across 13 unseen survey sites; 45 clean backgrounds):*

| Metric | Measured Value | Historical Benchmark Context |
| :--- | :---: | :--- |
| **Precision** | **41.18%** | +92.7% gain over Step 25 baseline (21.37%) |
| **Recall** | **28.00%** | Conservative trade-off for extreme false-positive suppression |
| **F1 Score** | **33.33%** | +28.0% gain over Step 25 baseline (26.04%) |
| **False Positives** | **30** | **-76.7% reduction** vs. Step 24C (129) and -67.4% vs. Step 25 (92) |
| **Clean Background Rejection**| **88.89%** | 40 out of 45 pure background swaths had **0 false alarms** |
| **Large Target Recall ($\ge 20\%$)**| **63.64%** | 14 / 22 large wreck structures detected |
| **Tiny Target Recall ($<1\%$)**| **0.00%** | 0 / 10 (Acoustic pulse resolution limit on unseen survey sites) |

---

### Slide 12 — Edge Optimization Benchmark
## Phase 5 ONNX Runtime Evaluation
*Conducted on 13th Gen Intel Core i7-13620H (Windows 11, Python 3.14):*

| Runtime Engine | Average Latency | Median Latency | Latency Std Dev | Throughput | Model File Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch CPU** (`torch 2.14.0+cpu`) | 199.58 ms | 190.27 ms | 91.26 ms | 5.01 FPS | 6.02 MB |
| **ONNX Runtime CPU** (`ort 1.30.0`) | **108.48 ms** | **103.43 ms** | **11.76 ms** | **9.22 FPS** | 11.92 MB |

- **Performance Gain**: **1.84× CPU speedup** with a **7.76× reduction in latency variance**.
- **Edge Deployment Finding**: *"ONNX export validated successfully and the inference architecture is suitable for future edge deployment evaluation."*
- **Honest Boundary**: GPU ONNX and TensorRT were **not benchmarked** because GPU providers were unavailable in this testbed; production inference remains safely on `.pt`.

---

### Slide 13 — Live Demonstration Scenarios
## Five Deterministic Evaluation Scenarios
1. **Scenario A — Shipwreck Detection (`WH_Gilbert_01.png`)**:
   - Primary wreck detection: 11.7% ML confidence, STRONG acoustic evidence, 48/100 risk score, native pixel coordinates $[686, 199, 1694, 616]$.
2. **Scenario B — Clean Seabed Background (`Artificial_Reef_01.png`)**:
   - Zero false alarms: 0 detections returned, clean background badge active.
3. **Scenario C — Subtle Reef Debris (`Artificial_Reef_02.png`)**:
   - Low-contrast acoustic shadow detection with STRONG evidence rating.
4. **Scenario D — High-Aspect Waterfall Swath (`Barge_No_1_15.png`)**:
   - Dimension-invariant multi-scale inference on a 3111px vertical swath.
5. **Scenario E — Telemetry-Integrated Survey**:
   - Verified navigation payload parsed, displaying validated latitude, longitude, depth, and heading.

---

### Slide 14 — Known Limitations
## Technical Boundaries & Honest Disclosures
1. **Tiny-Target Representation**: Debris occupying $<1\%$ of swath area suffers from 0% recall on unseen sites due to acoustic downsampling limits and low-grazing backscatter noise.
2. **Uncalibrated Radiometric Gain**: Backscatter dB values are image-derived relative measurements, not calibrated transducer SI units.
3. **Edge Hardware Acceleration**: Current benchmarks are CPU-only; real-time deployment on AUVs requires dedicated GPU/NPU validation (e.g., NVIDIA Jetson).
4. **Mandatory Human Verification**: MarineEye is an assistive tool; operator verification is always required.

---

### Slide 15 — Future Scope & Road Ahead
## Next-Generation Acoustic Intelligence
- **Multi-Frequency Sonar Fusion**: Combining high-frequency (detail) and low-frequency (penetration) side-scan channels.
- **Calibrated Hydrographic Telemetry**: Ingesting raw `.jsf` / `.xtf` sonar sensor formats with calibrated transducer decibel calibration curves.
- **Tiny-Target Self-Attention**: Adding deformable attention heads specifically trained on micro-shadow features.
- **Edge SBC Deployment**: TensorRT INT8 quantization for sub-20ms inference on NVIDIA Jetson Orin Nano.
- **Operator-in-the-Loop Active Learning**: Capturing operator confirmation/rejection to continuously refine regional false alarm suppression.
