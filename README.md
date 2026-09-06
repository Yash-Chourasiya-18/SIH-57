# MarineEye — Autonomous Marine Intelligence Platform

**Team:** Alpha Regiment  
**Version:** 2.0.0

---

## Overview

MarineEye is an AI-Powered Automated Underwater Marine Debris and Anomaly Detection System using Side-Scan Sonar Imagery. It provides a full-stack intelligence platform for marine scientists, defense hydrographers, and port authorities.

## Tech Stack

- **Backend:** FastAPI (Python), SQLAlchemy, SQLite, Uvicorn
- **Frontend:** React 18, TypeScript, Vite, TailwindCSS, Leaflet GIS
- **AI Engine:** Explainable AI Risk Scoring, Acoustic Backscatter Analysis

## Getting Started

### Backend
```bash
cd project/backend
pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

### Frontend
```bash
cd project/frontend
npm install
npm run dev
```

Frontend runs at: http://localhost:5173  
Backend API Docs: http://127.0.0.1:8000/docs

---

&copy; 2026 MarineEye.AI — Team Alpha Regiment. All rights reserved.
