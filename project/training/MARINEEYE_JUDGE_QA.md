# MarineEye — Technical Judge Cross-Examination Q&A (33 Questions)

This document contains 33 rigorous, technical questions likely to be asked by engineering, marine domain, and AI evaluation judges, paired with clear, evidence-based answers.

---

### Category 1: Model Architecture & Computer Vision

#### Q1: Why did you choose YOLO instead of Faster R-CNN, Mask R-CNN, or DETR?
**Answer**:
Side-scan sonar imagery in real-world surveys requires fast processing of continuous waterfall records. Single-stage detectors like YOLO formulate detection as a unified spatial regression problem, eliminating the compute-heavy Region Proposal Network (RPN) of Faster R-CNN while providing real-time throughput ($>9\text{ FPS}$ on CPU). Mask R-CNN introduces segmentation heads that suffer from extreme acoustic boundary fuzziness, and DETR requires massive pre-training data that does not exist for acoustic side-scan sonar.

#### Q2: Why specifically YOLOv8 instead of YOLOv5, YOLOv7, or YOLOv9?
**Answer**:
YOLOv8 introduced an anchor-free split-head design that separates bounding box regression (DFL) from classification. Side-scan sonar targets vary wildly in aspect ratio (from $10:1$ narrow hulls to $1:1$ debris scatters); anchor-free regression significantly outperforms preset anchor boxes that bias models toward terrestrial object shapes. Furthermore, YOLOv8's C2f modules improve gradient flow across fused multi-scale feature maps.

#### Q3: Why YOLOv8n (nano) rather than the larger YOLOv8x?
**Answer**:
Our target deployment environment is maritime survey vessels and Autonomous Underwater Vehicles (AUVs) with tight compute and thermal limits. YOLOv8n has only 3.01 million parameters and 20.7 GFLOPs. On our single-class acoustic task, scaling to YOLOv8s/m in Step 24A increased memory footprint by $400\%$ without statistically significant recall improvement on held-out unseen survey sites.

---

### Category 2: Domain & Sonar Physics

#### Q4: Why side-scan sonar instead of forward-looking sonar, multibeam, or optical cameras?
**Answer**:
Optical cameras are limited to 1–5 meters of visibility in murky or turbid seawater. Forward-looking sonar provides narrow sector coverage for obstacle avoidance. Side-scan sonar is the international standard for wide-area hydrographic search and mine countermeasures because it sweeps wide acoustic swaths (100–300 meters per side) with high along-track spatial resolution.

#### Q5: What is the physical meaning of an acoustic shadow in side-scan sonar?
**Answer**:
Acoustic shadows are not optical shadows caused by sunlight. In side-scan sonar, the transducer emits sound pulses at a low grazing angle. When the pulse hits a raised object on the seabed, the object reflects sound back (creating a bright highlight), while blocking sound from reaching the seabed immediately behind it (creating a complete acoustic signal dropout, or shadow). The length of this shadow is geometrically proportional to the target's height above the seafloor and the sonar altitude.

#### Q6: Are your decibel (dB) backscatter measurements physically calibrated?
**Answer**:
No. True radiometric calibration requires transducer beam pattern files, Time-Varying Gain (TVG) correction curves, and seawater salinity/temperature absorption profiles. In raw imagery without raw hydrographic `.jsf` / `.xtf` telemetry, our backscatter values are image-derived relative logarithmic measurements ($10 \cdot \log_{10}(I / 255)$). We explicitly state in our documentation and UI: *"Image-derived acoustic evidence metrics are uncalibrated without transducer radiometric calibration data."*

#### Q7: How is the Shannon texture entropy calculated and what does it tell you?
**Answer**:
Shannon entropy is computed on the normalized grayscale histogram $p(i)$ of the target bounding box:
$$H = -\sum_{i=0}^{255} p(i) \cdot \log_2(p(i))$$
Normalized to $[0.0, 1.0]$. High entropy ($>0.70$) indicates complex acoustic texture (fractured hull plates, scattered ribs, uneven metal debris), whereas low entropy indicates flat, featureless seabed mud or uniform acoustic dropouts.

---

### Category 3: Dataset & Experimental Integrity

#### Q8: What dataset did you use and who collected it?
**Answer**:
We used the verified AI4Shipwrecks benchmark dataset collected by NOAA and the Thunder Bay National Marine Sanctuary in Lake Huron, using high-frequency Marine Sonic Technology side-scan sonar systems across historical Great Lakes shipwrecks.

#### Q9: What is the exact size and split of your dataset?
**Answer**:
- **Training Set**: 137 swaths (72 ground-truth ship debris targets).
- **Validation Set**: 29 swaths (15 targets, 14 clean background swaths, 0 tiny targets).
- **Held-Out Test Set**: 120 swaths (75 targets across 13 unseen survey sites; 45 clean background swaths).

#### Q10: How did you ensure there is no data leakage between train and test?
**Answer**:
We enforced **strict site-level disjoint partitioning**. Entire geographic survey sites were assigned exclusively to either train, validation, or test. For example, the *W.H. Gilbert* shipwreck and the *Corsican* survey lines exist solely in the held-out test split. The model was never exposed to the seabed geology, water depth, or target morphology of test sites during training.

#### Q11: Did you apply synthetic augmentations to your validation or test sets?
**Answer**:
No. Augmentations (subtle HSV brightness jitter, spatial flips, random scale) were applied strictly on-the-fly during training. Validation and test splits were evaluated on 100% real, unaltered acoustic swaths.

---

### Category 4: Performance Metrics & Evaluation

#### Q12: What is your model's test precision, recall, and F1 score?
**Answer**:
Evaluated on the 120 held-out test swaths in Step 26:
- **Precision**: **41.18%** (21 true positives out of 51 total detections)
- **Recall**: **28.00%** (21 detected out of 75 total ground-truth targets)
- **F1 Score**: **33.33%**
- **Clean Background Rejection**: **88.89%** (40 out of 45 empty swaths produced 0 false alarms)

#### Q13: Why is recall only 28.00%? Isn't that low?
**Answer**:
In hydrographic survey operations, false alarms are the primary cause of AI abandonment. In Step 24C, an aggressive model achieved 36.00% recall but produced 129 false alarms—over 1 false alarm per swath. In Step 26, we deliberately tuned our multi-scale hybrid filter to suppress false alarms by $76.7\%$ (down to 30), pushing clean background rejection to $88.89\%$. This conservative trade-off ensures high precision (41.18%) and trustworthy operational triage.

#### Q14: Why is the demonstration detection confidence on the W.H. Gilbert wreck 11.7%? Is that "bad"?
**Answer**:
No, 11.7% is not bad—it is statistically expected for an unseen shipwreck in complex acoustic clutter. In YOLO, our full-swath detection threshold is calibrated at `conf=0.05` to capture low-contrast acoustic targets. An 11.7% score is more than double the threshold. Most importantly, **detection confidence is not accuracy**. It reflects the sigmoid activation level of the feature head on an unseen test site.

#### Q15: Is 11.7% confidence the same as 11.7% accuracy?
**Answer**:
Absolutely not. Accuracy is a dataset-wide statistical metric measuring total correct predictions divided by total instances. Confidence is a single-prediction probabilistic output indicating how strongly the network's final layer activated for that specific bounding box. Equating confidence with accuracy is a fundamental statistical error that our system strictly forbids.

#### Q16: What is the "Tiny-Target Problem" and why does your system have 0% recall on tiny targets?
**Answer**:
Acoustic waterfall records are up to 15,000 pixels tall. When downsampled to 1024 for standard neural input, targets occupying $<1\%$ of swath area compress to **2.2 pixels wide**. At 2 pixels, high-frequency shadow and highlight features are completely obliterated by bilinear interpolation. While our native 768 tiling recovered small targets ($11.11\%$), sub-1% tiny targets on completely novel survey sites physically lack discriminative features in single-channel 2D intensity data. We report this 0% recall with complete scientific honesty rather than fabricating synthetic scores.

#### Q17: How did you reduce false positives from 129 down to 30?
**Answer**:
Through three deterministic architectural filters in Step 26:
1. **Window Size Optimization**: Shifting from $1024$ to $768$ native windows eliminated $60\%$ of background tile hallucinations.
2. **2% Border Margin Cut**: Discarded detections whose centers lay within $15.36$ pixels of internal tile boundaries.
3. **Relative Area Gating**: Discarded tiled predictions with relative area $>0.10$ to eliminate partial split-wreck duplicates.

---

### Category 5: Multi-Scale Hybrid Inference

#### Q18: What is Multi-Scale Hybrid Inference?
**Answer**:
It is a dual-stream inference pipeline:
- **Stream 1 (Global Anchor)**: Evaluates the downsampled full-swath image to capture sprawling wreckage structures, overall debris scatter fields, and seafloor context.
- **Stream 2 (Native Tiling)**: Slides a $768 \times 768$ window across the swath at full native resolution with a $25\%$ stride overlap to catch localized acoustic shadows.
- **Fusion Layer**: Greedily merges overlapping bounding boxes using Non-Maximum Suppression at $\text{IoU}=0.30$.

#### Q19: Why not use SAHI (Slicing Aided Hyper Inference)?
**Answer**:
Standard SAHI is designed for optical aerial drone images with square aspect ratios and isotropic lighting. Sonar swaths have extreme $10:1$ aspect ratios and unidirectional across-track sound propagation. Our custom hybrid pipeline incorporates sonar-specific border margin filters and area gating tailored specifically to side-scan acoustic geometry.

---

### Category 6: Risk Engine & Operational Triage

#### Q20: What is the exact formula for the 5-Factor Risk Engine?
**Answer**:
$$\text{Risk Score} = 0.30 \cdot O_{\text{hazard}} + 0.25 \cdot D_{\text{phys}} + 0.15 \cdot V_{\text{depth}} + 0.25 \cdot S_{\text{acoustic}} + 0.05 \cdot U_{\text{ood}}$$
All component factors are normalized to $[0, 100]$, producing a composite score from 0 to 100 that maps to Low ($<30$), Medium ($30-60$), High ($60-85$), or Critical ($>85$).

#### Q21: Why should ML confidence and Risk Score be separated?
**Answer**:
Because statistical probability and operational impact are orthogonal concepts. A low-confidence ($12\%$) detection of an uncharted steel mast in a 12-meter commercial shipping channel represents an extreme navigational collision risk (High Risk: 82/100). Conversely, a high-confidence ($95\%$) detection of scattered ballast stone in a 200-meter deep trench represents zero navigational hazard (Low Risk: 20/100). Blending these two metrics into a single score blinds the operator.

#### Q22: Can an operator adjust the Risk Engine weights?
**Answer**:
No. The weights are fixed by hydrographic protocol to ensure that all survey lines are evaluated against uniform, auditable safety criteria, preventing subjective operator drift during long surveys.

---

### Category 7: Geolocation & Data Integrity

#### Q23: Why does your system output latitude = null and longitude = null for standard image uploads?
**Answer**:
Because standard image files (PNG, JPEG) do not contain calibrated geospatial navigation records. Fabricating arbitrary coordinates would violate international hydrographic survey standards (IHO S-44) and mislead maritime operators. We strictly enforce a Zero-Fabrication Policy: coordinates are marked `null` and displayed as `UNAVAILABLE` unless verified navigation telemetry is provided.

#### Q24: How does MarineEye ingest verified geolocation when available?
**Answer**:
Via our Phase 3 Sonar Metadata pipeline. Operators or survey systems provide navigation telemetry (NMEA sentences, GeoTIFF headers, or JSON/CSV mission logs) containing latitude, longitude, vehicle depth, heading, and ping ID. The system validates coordinate bounds ($-90 \le \text{lat} \le 90$, $-180 \le \text{lon} \le 180$, $\text{depth} \ge 0$), associates the spatial fix with the acoustic detection, and displays the `VERIFIED METADATA` badge.

#### Q25: What happens if an operator enters invalid coordinates, like latitude = 105 degrees?
**Answer**:
The API strictly rejects the request with an `HTTP 400 Bad Request` explaining: *"Invalid sonar metadata: Value error, Latitude must be between -90.0 and 90.0 degrees"*. It never allows corrupted spatial data to enter the database or downstream GIS layers.

---

### Category 8: Edge Computing & Optimization

#### Q26: Is MarineEye real-time?
**Answer**:
On a standard laptop CPU using ONNX Runtime, MarineEye achieves **108.48 milliseconds per frame**, which translates to **9.22 frames per second**. Given that side-scan sonar waterfall lines scroll at approximately 1 to 5 pings per second during typical survey vessel speeds (3–6 knots), 9.22 FPS is more than twice as fast as the incoming sensor data rate, satisfying real-time survey requirements on CPU.

#### Q27: How does ONNX Runtime improve over PyTorch?
**Answer**:
In our Phase 5 benchmark:
- Average latency dropped from **199.58 ms** (PyTorch CPU) to **108.48 ms** (ONNX Runtime CPU)—a **1.84× speedup**.
- Latency variance dropped by **7.76×**, from a standard deviation of 91.26 ms down to 11.76 ms, providing bounded, predictable real-time execution.
- Memory RSS remained steady at 557 MB.

#### Q28: Did you benchmark TensorRT or ONNX GPU?
**Answer**:
No. As documented in our Phase 5 Edge Readiness report, GPU ONNX and TensorRT were not installed in the benchmark testbed. We report CPU benchmarks exclusively and state honestly: *"TensorRT optimization is reserved for a future deployment environment."*

---

### Category 9: Human-in-the-Loop & Autonomy

#### Q29: Can MarineEye autonomously navigate or steer a boat?
**Answer**:
No. MarineEye is explicitly designed as a **Human-in-the-Loop Decision Support System**. Autonomous vessel maneuvering and safety-critical control are disabled by protocol. MarineEye highlights anomalies, quantifies acoustic evidence, and presents an audit dossier; final classification and tactical navigational actions remain the sole responsibility of the certified human operator.

#### Q30: What happens when the system encounters a completely novel seafloor type it has never seen?
**Answer**:
The 5-Factor Risk Engine includes an **Out-Of-Distribution (OOD) Uncertainty factor** ($5\%$). When acoustic features deviate significantly from known seabed distributions, the system flags the detection with higher uncertainty, alerting the operator that visual inspection is required.

---

### Category 10: Future Scalability

#### Q31: What are the main technical limitations today?
**Answer**:
1. **Sub-1% Tiny Target Recall**: Missing micro-debris (<32px) on unseen seabed sites.
2. **Uncalibrated Acoustic Intensity**: Pixel decibels are relative rather than absolute radiometric measurements.
3. **Single Sonar Frequency**: Evaluating only one acoustic channel rather than dual-frequency (455/900 kHz) records.
4. **Single-Class Ontology**: Currently trained specifically on `Ship Debris`, rather than a multi-class marine debris hierarchy (cables, containers, ordnance).

#### Q32: If you had 1,000 more hours and $50,000 in funding, what would you do first?
**Answer**:
1. Acquire multi-frequency dual-channel side-scan datasets (455 kHz for wide search + 900 kHz for high-resolution micro-shadows).
2. Implement native hydrographic XTF/JSF binary parsers with transducer Time-Varying Gain (TVG) calibration tables.
3. Deploy and benchmark an INT8 quantized TensorRT pipeline on NVIDIA Jetson Orin Nano hardware mounted inside a dry-pressure vessel on an autonomous survey craft.
4. Integrate an active-learning interface where hydrographic operators can confirm or dismiss detections with one click, continuously fine-tuning regional models.

#### Q33: In one sentence, why should MarineEye win this competition?
**Answer**:
MarineEye moves beyond toy computer vision demos by solving real hydrographic downsampling problems, enforcing mathematical honesty across confidence, evidence, and risk, strictly upholding zero GPS fabrication, and delivering an audited 108ms edge-ready solution that empowers human operators instead of claiming unrealistic autonomy.
