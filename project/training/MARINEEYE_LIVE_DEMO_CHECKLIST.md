# MarineEye — Live Presentation & Demo Execution Checklist

Follow this checklist strictly during technical evaluations, Minor Project demonstrations, and judge presentations to ensure a 100% flawless, zero-glitch demonstration.

---

## 1. Pre-Demo Verification Protocol (15 Minutes Before)

Execute these checks before the judges arrive:

- [ ] **Step 1: Check Python & Node Environment**
  - Open terminal: verify `python --version` (3.14 or 3.12) and `node --version`.
- [ ] **Step 2: Start Backend Server**
  - Navigate to: `project/backend/`
  - Run: `uvicorn main:app --host 127.0.0.1 --port 8000`
  - Verify terminal output: `Uvicorn running on http://127.0.0.1:8000`
- [ ] **Step 3: Start Frontend Server**
  - Navigate to: `project/frontend/`
  - Run: `npm run dev -- --host 127.0.0.1 --port 5173`
  - Verify terminal output: `Local: http://127.0.0.1:5173/`
- [ ] **Step 4: Browser Pre-Flight Check**
  - Open Chrome or Edge to: `http://localhost:5173/`
  - Press `F12` -> Check Console tab -> Ensure **0 red errors**.
  - Navigate to **"Sonar Analysis"** in the navigation bar.
- [ ] **Step 5: Verify Quick Presets**
  - Click **"Wreck Swath"** -> Click **"Analyze with AI Detector"**.
  - Verify inference completes in <2 seconds.
  - Verify annotated image loads with green bounding box.
  - Click **"Download JSON Report"** -> Confirm `.json` file downloads.
  - Click **"Download CSV Report"** -> Confirm `.csv` file downloads.
  - Click **"Clean Swath"** -> Click **"Analyze with AI Detector"** -> Confirm "Clean Background — Zero Debris Targets Detected".
- [ ] **Step 6: Reset View**
  - Switch back to **"Wreck Swath"** preset so the screen is primed and ready.

---

## 2. Live Demo Script & Click Order (Step-by-Step)

Follow this exact 11-step sequence during the live presentation:

### Step 1: High-Level Pitch (30 seconds)
- Point to the screen title:
  > *"Judges, this is MarineEye, an assistive anomaly intelligence system for side-scan sonar hydrographic surveys. It separates statistical AI confidence from physical acoustic evidence and operational navigational risk."*

### Step 2: Select/Upload Shipwreck Swath (`WH_Gilbert_01.png`)
- Click the **"Wreck Swath"** button (or drag and drop `WH_Gilbert_01.png`).
- Point out the viewport:
  > *"Here we load a held-out test swath from the NOAA Thunder Bay dataset—the historical shipwreck W.H. Gilbert. Notice the high-aspect ratio and dark seafloor clutter."*

### Step 3: Trigger Inference
- Click the gradient button: **"Analyze with AI Detector"**.
- Watch the progress ring spin (takes ~1.5s).
- Point out:
  > *"The system executes our Multi-Scale 768 Hybrid inference, running both full-swath and sliding 768 native tiles."*

### Step 4: Show Annotated Tactical View vs. Raw Toggle
- Point to the green bounding box on the shipwreck.
- Click **"Raw Acoustic Swath"** button, then click back to **"Annotated Tactical View"**.
  > *"Notice how the operator can instantly toggle between the annotated tactical detection overlay and the raw acoustic backscatter to cross-verify the target."*

### Step 5: Explain Metric Separation (Confidence vs. Evidence vs. Risk)
- Walk your finger across the 5 metric cards:
  1. **DETECTION**: *"Classified as Ship Debris."*
  2. **ML CONFIDENCE (11.7%)**: *"Notice this is labeled ML CONFIDENCE, not accuracy. It is the exact probability output from our YOLOv8 head on an unseen test site."*
  3. **ACOUSTIC EVIDENCE (STRONG)**: *"Next is our deterministic acoustic evidence. Notice the highlight backscatter (-7.0 dB), high contrast ratio (45.25), and prominent 33.4-meter acoustic shadow."*
  4. **RISK (MEDIUM — 48/100)**: *"Our 5-factor Risk Engine scores this as Medium Risk because of its large physical dimensions and acoustic relief. Notice that Risk Score (48) is completely independent of ML Confidence (11.7%)."*
  5. **GEOLOCATION (DEMO REFERENCE)**: *"Notice the geolocation card clearly flags this as Demo Reference coordinates."*

### Step 6: Highlight Geolocation Honesty & Audit Policy
- Point to the **GEOLOCATION AUDIT POLICY** card:
  > *"MarineEye enforces strict Geolocation Honesty: because this raw PNG has no embedded satellite telemetry, coordinates are strictly marked as UNAVAILABLE in the audit export. We never fabricate GPS fixes."*

### Step 7: Inspect Bounding Box Pixel Coordinates
- Scroll down slightly to the **Bounding Box Pixel Coordinates Table**:
  > *"Every target is logged in native survey pixel coordinates: $x_1=686, y_1=199, x_2=1694, y_2=616$ with a total footprint of $1008 \times 418$ pixels."*

### Step 8: Demonstrate Clean Seabed Background Suppression
- Scroll back up. Click **"Clean Swath"** preset (`Artificial_Reef_01.png`).
- Click **"Analyze with AI Detector"**.
- Point to the result:
  > *"Now watch what happens on empty seafloor. The AI detects zero anomalies. The clean background banner confirms 0 false alarms. On our test set, clean seabed rejection is 88.89%."*

### Step 9: Demonstrate Verified Navigation Telemetry Ingestion
- Open the telemetry verification test or show the JSON with navigation payload:
  > *"When an operator provides verified navigation logs—including vehicle depth, heading, and ping ID—our Phase 3 pipeline ingests the telemetry and upgrades the badge to 'VERIFIED METADATA'."*

### Step 10: Demonstrate Export Dossiers (JSON & CSV)
- Click **"Download JSON Report"** and **"Download CSV Report"**.
- Open the downloaded CSV or JSON in notepad for 5 seconds:
  > *"Every run exports an auditable manifest containing native pixel coordinates, acoustic shadow metrics, risk breakdowns, and verified spatial tags for hydrographic GIS integration."*

### Step 11: Conclude with Human-in-the-Loop Safety
- Point to the amber banner:
  > *"To conclude: MarineEye is strictly a Human-in-the-Loop Decision Support System. Autonomous vessel control is disabled by protocol. It empowers human hydrographers with fast, transparent, and auditable acoustic intelligence."*

---

## 3. Contingency & Backup Plan (Failure Recovery)

If anything unexpected happens during the presentation, remain calm and follow these immediate contingency steps:

| Scenario | Immediate Action |
| :--- | :--- |
| **Backend doesn't start or throws port conflict** | Kill existing process in PowerShell: `Get-Process python \| Stop-Process -Force`, then run `uvicorn main:app --host 127.0.0.1 --port 8000`. |
| **Frontend doesn't load on port 5173** | Check Vite terminal. If port 5173 is occupied, it may be on `http://localhost:5174/`. Open browser to the URL printed in the Vite terminal. |
| **Inference takes longer than 5 seconds** | Explain calmly: *"The first inference initializes the multi-scale tiling pipeline into system RAM. Subsequent swaths run in under 2 seconds."* (This is completely normal on cold start). |
| **An image produces unexpected bounding box** | Point to the metric separation: *"This demonstrates exactly why MarineEye is designed with separate tiers. If the ML model is uncertain, the operator immediately cross-checks the Acoustic Evidence and the Raw Swath toggle to confirm whether an anomaly exists."* |
| **Wi-Fi or network disconnects** | Both frontend and backend run **100% locally on localhost (`127.0.0.1`)**. MarineEye requires zero internet access to execute full hybrid AI inference and report generation. |
