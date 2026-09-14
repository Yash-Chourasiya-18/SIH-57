# MarineEye — Complete Judge Speaking Script (5–7 Minutes)

This script provides slide-by-slide guidance for presenting MarineEye to academic and industry judges. For every slide, you have:
1. **What is shown on the slide**
2. **What you should say (English script)**
3. **Simple Hinglish explanation (to solidify concept understanding)**
4. **Likely judge question**
5. **Best short answer**

---

### Slide 1 — Title
- **What is shown**: Project title "MarineEye: AI-Assisted Side-Scan Sonar Anomaly Intelligence", architecture highlights, and human-in-the-loop principle.
- **What to say**:
  > "Respected judges, good morning. Today we present MarineEye, an AI-assisted intelligence and tactical risk engine designed for side-scan sonar hydrographic surveys. MarineEye assists marine operators by combining multi-scale neural detection, deterministic acoustic evidence extraction, and an operational risk engine, all while strictly upholding physical geolocation integrity."
- **Hinglish explanation**:
  > *"MarineEye sonar survey operators ke liye ek smart assistant hai, jo seabed me ship debris detect karta hai, acoustic shadow analyze karta hai, aur risk score nikalta hai—bina kisi fake GPS data ke."*
- **Likely judge question**: *"Is this an autonomous system that steers underwater drones?"*
- **Best short answer**: *"No sir. MarineEye is strictly an assistive decision-support tool for human hydrographic operators. Autonomous navigation is explicitly disabled by protocol."*

---

### Slide 2 — Problem Statement
- **What is shown**: Massive swath volumes ($15,000 \times 2,000$ px), acoustic ambiguity, operator fatigue, and physical sonar constraints.
- **What to say**:
  > "In maritime operations, surveying the seafloor produces massive side-scan waterfall imagery, often tens of thousands of pixels tall. Operators have to stare at these monochrome acoustic swaths for hours. Natural rock ridges and seafloor ripples frequently mimic ship debris, leading to operator fatigue and missed targets."
- **Hinglish explanation**:
  > *"Sonar images bahut lambe hote hain aur monochrome hote hain. Pathar aur debris ek jaise lagte hain. Operator ghanton screen dekh kar thak jaate hain aur important debris miss ho jata hai."*
- **Likely judge question**: *"Why not just use standard computer vision like ordinary camera images?"*
- **Best short answer**: *"Optical vision fails underwater due to zero visibility and turbidity. Sonar uses acoustic pressure waves, creating bright highlights and trailing acoustic shadows with unique grazing geometry that standard object detectors struggle with."*

---

### Slide 3 — Proposed Solution
- **What is shown**: Assistive co-pilot model, multi-scale detection, three-tier intelligence (ML Confidence, Acoustic Evidence, Risk), and physical honesty.
- **What to say**:
  > "MarineEye acts as a second set of expert eyes. Instead of outputting a single opaque number, MarineEye separates detection into three distinct, transparent tiers: first, the raw ML detection confidence; second, physical image-derived acoustic evidence like texture entropy and shadow length; and third, an operational risk score based on hazard and depth. Crucially, we enforce zero GPS fabrication."
- **Hinglish explanation**:
  > *"MarineEye operator ko confuse nahi karta. Hum AI confidence, acoustic evidence, aur risk score ko alag-alag dikhate hain taaki operator ko clear transparency mile."*
- **Likely judge question**: *"What is the difference between ML confidence and risk score?"*
- **Best short answer**: *"ML confidence is the neural network's statistical feature activation. Risk score is operational impact—combining target hazard, dimensions, vessel draft clearance, and acoustic relief."*

---

### Slide 4 — System Architecture
- **What is shown**: End-to-end flowchart from image upload, optional telemetry, preprocessing, hybrid YOLO anchor + tiling, evidence extraction, 5-factor risk engine, and operator dossier.
- **What to say**:
  > "Here is our complete architecture. An uploaded sonar swath undergoes grayscale normalization and contrast enhancement. It then passes in parallel through our full-swath YOLOv8 anchor and our native 768-pixel sliding tile pipeline. Bounding boxes are filtered and merged via IoU suppression. We then extract acoustic evidence metrics, compute the 5-factor operational risk, attach verified navigation metadata if present, and present a complete audit dossier with JSON and CSV exports."
- **Hinglish explanation**:
  > *"Image aati hai, preprocess hoti hai, phir full-swath aur tiled models dono se analyze hoti hai. Uske baad acoustic shadow aur backscatter calculate hota hai, risk engine score deta hai, aur final report generate hoti hai."*
- **Likely judge question**: *"Why do you have two parallel detection streams?"*
- **Best short answer**: *"Full-swath detects large, sprawling shipwreck structures, while native 768 tiling preserves high resolution to detect smaller debris without downsampling blur."*

---

### Slide 5 — Dataset & Methodology
- **What is shown**: AI4Shipwrecks dataset specifications, NOAA Thunder Bay National Marine Sanctuary, train (137 swaths, 72 targets), val (29 swaths, 15 targets), test (120 swaths, 75 targets across 13 unseen sites).
- **What to say**:
  > "We train and evaluate exclusively on the verified AI4Shipwrecks benchmark dataset from NOAA's Thunder Bay National Marine Sanctuary. To prevent data leakage, we enforce strict site-level disjoint splitting. The 120 test swaths contain 13 completely unseen shipwreck sites, such as the W.H. Gilbert, meaning the model is evaluated on unfamiliar seafloor geography."
- **Hinglish explanation**:
  > *"Hum NOAA ka real AI4Shipwrecks dataset use karte hain. Jo wrecks test set me hain, wo training me bilkul nahi the. Isse hum real-world generalization test karte hain bina kisi data leakage ke."*
- **Likely judge question**: *"Did you augment the test dataset?"*
- **Best short answer**: *"No sir. Augmentations were applied strictly to the training split during training. The test split remained completely untouched and was evaluated exactly once."*

---

### Slide 6 — AI Detection Model
- **What is shown**: YOLOv8n detector, 3.01M parameters, frozen weights, and the distinction between Detection, Confidence, and Accuracy.
- **What to say**:
  > "Our primary detector uses a fused 72-layer YOLOv8n architecture with 3.01 million parameters. We want to be technically precise: our model outputs spatial coordinates and an ML detection confidence. We never label this confidence as 'accuracy'. A single detection confidence of 11.7% represents statistical activation near threshold, not the overall accuracy of the system."
- **Hinglish explanation**:
  > *"Model YOLOv8n par based hai jisme 3 million parameters hain. Hum confidence score ko 'accuracy' nahi bolte, kyunki accuracy pure dataset ka statistical measure hota hai, single prediction ka nahi."*
- **Likely judge question**: *"Why did you choose YOLOv8n over heavier models like YOLOv8x or Transformers?"*
- **Best short answer**: *"YOLOv8n has only 3.01M parameters and 20.7 GFLOPs, making it lightweight enough for edge SBC deployment on survey vessels while providing sufficient capacity for single-class debris detection."*

---

### Slide 7 — Multi-Scale Hybrid Detection
- **What is shown**: Downsampling flaw diagram (32px collapses to 2.2px blur), native 768 tiling, 2% border margin filter, area gating $\le 0.10$, duplicate suppression IoU 0.30.
- **What to say**:
  > "Here is our core algorithmic innovation. Downsampling a 15,000-pixel waterfall swath to 1024 collapses a 32-pixel object into a 2.2-pixel blur, making acoustic detection impossible. By tiling at native 768 resolution, that same target retains 43 by 55 pixels. We combine this with a 2% border margin cut and an area gate to suppress window-edge false positives."
- **Hinglish explanation**:
  > *"Badi sonar image ko resize karne par chota target sirf 2 pixel ka reh jata hai. Native 768 tiling se target apni asli resolution me rehta hai, aur border margin filter se tile ke kinare ke false alarms hat jaate hain."*
- **Likely judge question**: *"Doesn't tiling increase false alarms?"*
- **Best short answer**: *"Naive tiling does, producing 129 false positives in Step 24C. But our 2% border margin filter and area gate cut false positives down to 30—a 76.7% reduction."*

---

### Slide 8 — Acoustic Evidence Pipeline
- **What is shown**: Regional backscatter dB, Shannon texture entropy, contrast ratio, shadow length, deterministic evidence strength rule, and uncalibrated disclaimer.
- **What to say**:
  > "To provide explainability, MarineEye extracts physical acoustic evidence directly from the detection region. We calculate the target's backscatter intensity in decibels, Shannon entropy for texture complexity, highlight-to-seabed contrast ratio, and acoustic shadow length in meters. If three or more physical indicators are met, the evidence is deterministically classified as STRONG. We explicitly disclaim that these are image-derived metrics, not calibrated hydrographic sensor measurements."
- **Hinglish explanation**:
  > *"Hum explainable AI provide karte hain: target kitna bright hai (dB), shadow kitni lambi hai (meters), aur texture kitna complex hai (entropy). Agar ye sab strong hain to evidence rating STRONG aati hai."*
- **Likely judge question**: *"Are the decibel backscatter values physically calibrated?"*
- **Best short answer**: *"No sir. They are image-derived logarithmic pixel intensities. Without raw transducer gain files, claiming physical calibration would be scientifically dishonest, which is why our system explicitly displays an uncalibrated disclaimer."*

---

### Slide 9 — Operational Risk Engine
- **What is shown**: 5-factor risk equation, weights (30% hazard, 25% dimensions, 15% depth, 25% acoustic signature, 5% OOD uncertainty), score 0-100, and risk levels.
- **What to say**:
  > "Detection alone is not enough for an operator. Our existing 5-factor Risk Engine computes operational triage. It evaluates the intrinsic hazard of ship debris, physical bounding box dimensions, depth vulnerability relative to ship draft, acoustic signature relief, and out-of-distribution uncertainty. The resulting score from 0 to 100 categorizes risk into Low, Medium, High, or Critical with clear operational recommendations."
- **Hinglish explanation**:
  > *"Risk engine ye dekhta hai ki target ship ke navigational route ke liye kitna khatarnak hai. Object ka size, gehraai, aur shadow milakar 0 se 100 ka risk score banta hai."*
- **Likely judge question**: *"Why is the risk engine deterministic rather than a machine learning model?"*
- **Best short answer**: *"In safety-critical maritime hydrography, risk triage rules must be auditable and mathematically transparent. Deterministic weighting ensures operators know exactly why a target was flagged as High or Critical."*

---

### Slide 10 — Geolocation Integrity
- **What is shown**: Zero-Fabrication Geolocation Policy, honest UNAVAILABLE status vs. verified navigation metadata.
- **What to say**:
  > "One of our most important contributions is strict Geolocation Integrity. Standard sonar image files do not inherently contain GPS coordinates. Many prototypes fabricate fake coordinates, which is hazardous in marine navigation. MarineEye enforces a Zero-Fabrication Policy: if navigation telemetry is absent, latitude and longitude remain strictly null and marked UNAVAILABLE. When verified NMEA logs or GeoTIFF tags are provided, coordinates are verified and displayed."
- **Hinglish explanation**:
  > *"Sonar images me GPS data nahi hota. Hum fake coordinates kabhi fabricate nahi karte. Agar navigation telemetry available hai to VERIFIED dikhate hain, varna honestly UNAVAILABLE show karte hain."*
- **Likely judge question**: *"What happens if an operator uploads a plain PNG image without navigation logs?"*
- **Best short answer**: *"The detection, pixel bounding box, and acoustic metrics are displayed normally, but the geolocation status displays UNAVAILABLE, and latitude/longitude export as null."*

---

### Slide 11 — Verified Experimental Results
- **What is shown**: Test metrics table (Precision: 41.18%, Recall: 28%, F1: 33.33%, FP: 30, Clean BG: 88.89%, Large recall: 63.64%, Tiny recall: 0%).
- **What to say**:
  > "These are our verified results on the 120 held-out test swaths. Our Multi-Scale 768 Hybrid achieved 41.18% precision—a 92% relative gain over baseline—and an F1 score of 33.33%. False positives collapsed by 76.7% to only 30. Clean seabed background rejection reached 88.89%. For large wrecks, recall is 63.64%. We report with complete scientific honesty that tiny targets occupying less than 1% of swath area remain at 0% recall due to the acoustic pulse resolution limit on unseen survey sites."
- **Hinglish explanation**:
  > *"Held-out test set par precision 41.18% aayi, jo baseline se double hai. False alarms 76% kam ho gaye. Clean seabed par 88.89% clean rejection hai. Badi wrecks 63% detect hoti hain, par sub-1% tiny targets miss hote hain jo humne honestly document kiya hai."*
- **Likely judge question**: *"Why is recall only 28%?"*
- **Best short answer**: *"In hydrographic survey triage, an avalanche of false alarms renders an automated system unusable. We deliberately prioritized high precision (41.18%) and background suppression (88.89%) to give operators reliable detections rather than overwhelming noise."*

---

### Slide 12 — Edge Optimization Benchmark
- **What is shown**: PyTorch CPU (199.58 ms) vs. ONNX Runtime CPU (108.48 ms), 1.84x speedup, 9.22 FPS, 11.76 ms std dev, and model sizes (6.02 MB vs. 11.92 MB).
- **What to say**:
  > "In Phase 5, we evaluated edge readiness by exporting our frozen YOLOv8n model to ONNX. On a standard host CPU, ONNX Runtime reduced average latency from 199.58 milliseconds down to 108.48 milliseconds—a 1.84x speedup achieving 9.22 frames per second. Crucially, latency variance dropped by over 7x, with a standard deviation of only 11.76 ms, providing predictable real-time scheduling. We note that GPU ONNX was not benchmarked on this machine."
- **Hinglish explanation**:
  > *"ONNX export se latency 200 ms se ghat kar 108 ms ho gayi—1.84x speedup. CPU par 9.22 FPS milta hai, aur latency variation sirf 11 ms hai, jo survey vessel ke onboard computer ke liye ideal hai."*
- **Likely judge question**: *"Can this run on an NVIDIA Jetson onboard an autonomous underwater vehicle?"*
- **Best short answer**: *"Yes sir. At 108 ms on CPU and an 11.9 MB model size, it easily fits within the memory and compute budget of an entry-level edge SBC like a Jetson Orin Nano."*

---

### Slide 13 — Live Demonstration Sequence
- **What is shown**: The five deterministic demo scenarios (Wreck detection, Clean seabed, Subtle reef, High-aspect waterfall, Verified metadata).
- **What to say**:
  > "Our system is 100% demo ready. During our live demonstration, we show five deterministic scenarios: first, the W.H. Gilbert shipwreck showing 11.7% confidence, STRONG evidence, and medium risk; second, a clean seabed swath confirming zero false alarms; third, subtle artificial reef debris; fourth, a 3100-pixel vertical swath proving dimension invariance; and fifth, an end-to-end run with verified navigation telemetry producing full spatial audit exports."
- **Hinglish explanation**:
  > *"Hum live demo me 5 scenarios dikhate hain: shipwreck detection, clean seabed jisme zero false alarms hain, subtle reef, high-aspect vertical swath, aur verified telemetry run with JSON/CSV export."*
- **Likely judge question**: *"Can we see both the raw and annotated sonar image?"*
- **Best short answer**: *"Yes sir. The UI has a live toggle between 'Annotated Tactical View' with bounding boxes and 'Raw Acoustic Swath' for operator visual cross-checking."*

---

### Slide 14 — Known Limitations
- **What is shown**: Sub-1% tiny targets, uncalibrated gain, CPU-only edge benchmark, human verification required.
- **What to say**:
  > "We believe in complete scientific integrity, so we highlight four explicit limitations: first, targets occupying under 1% of swath area cannot be reliably separated from rocky clutter without multi-frequency sonar; second, acoustic gain is image-derived, not calibrated in absolute decibels; third, our edge benchmarks are CPU-only; and fourth, human operator verification remains mandatory."
- **Hinglish explanation**:
  > *"Humne apni limitations clearly acknowledge ki hain: sub-1% chote targets miss hote hain, dB values image-derived hain, benchmark CPU par hua hai, aur human operator ka verification hamesha zaroori hai."*
- **Likely judge question**: *"Why do tiny targets fail?"*
- **Best short answer**: *"At low grazing angles, tiny objects cast shadows of only 5 to 15 pixels. Without multi-frequency acoustic phase data, their high-frequency signature is indistinguishable from seabed speckle noise."*

---

### Slide 15 — Future Scope & Road Ahead
- **What is shown**: Multi-frequency sonar fusion, calibrated hydrographic `.xtf`/`.jsf` telemetry, tiny-target attention heads, Jetson INT8 quantization, active learning feedback loop.
- **What to say**:
  > "Looking ahead, MarineEye's modular architecture is ready for: multi-frequency sonar fusion combining 455 kHz and 900 kHz channels; native ingestion of hydrographic XTF and JSF survey files with sensor calibration curves; deformable attention heads for tiny micro-shadows; and field deployment on NVIDIA Jetson hardware with operator active learning."
- **Hinglish explanation**:
  > *"Future me hum multi-frequency sonar support, raw XTF hydrographic file parsing, Jetson INT8 acceleration, aur operator feedback se active learning model upgrade add karenge."*
- **Likely judge question**: *"How will you improve tiny-target detection without increasing false alarms?"*
- **Best short answer**: *"By training multi-head attention networks on high-frequency 900 kHz sonar channels where acoustic shadows are 3x sharper, combined with bathymetric phase angle verification."*
