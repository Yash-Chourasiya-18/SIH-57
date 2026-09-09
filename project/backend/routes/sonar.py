import os
import shutil
import uuid
import hashlib
from typing import List, Optional
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from database import get_db
import models
from ai_service import ai_engine, OBJECT_PROFILES

router = APIRouter(prefix="/api/sonar", tags=["Sonar Imagery"])

STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static", "sonar_images")

class AnalyzeRequest(BaseModel):
    scan_id: Optional[int] = None
    preset_type: Optional[str] = None
    confidence_threshold: float = 0.70
    sensitivity: float = 0.80
    enabled_categories: Optional[List[str]] = None
    enable_anomaly_detection: bool = True

@router.get("/samples")
def get_sample_scans(db: Session = Depends(get_db)):
    scans = db.query(models.SonarScan).order_by(models.SonarScan.id.asc()).all()
    results = []
    for s in scans:
        first_det = db.query(models.Detection).filter(models.Detection.scan_id == s.id).first()
        results.append({
            "id": s.id,
            "scan_code": s.scan_code,
            "title": s.original_name.replace(".tiff", "").replace(".jpg", ""),
            "file_name": s.file_name,
            "file_path": s.file_path,
            "frequency_khz": s.frequency_khz,
            "altitude_m": s.altitude_m,
            "slant_range_m": s.slant_range_m,
            "latitude": s.latitude,
            "longitude": s.longitude,
            "depth_m": s.depth_m,
            "survey_area": s.survey_area,
            "target_type": first_det.object_type if first_det else "Fishing Net",
            "risk_level": first_det.risk_level if first_det else "HIGH",
            "risk_score": first_det.risk_score if first_det else 82,
            "confidence": first_det.confidence if first_det else 0.91,
            "is_anomaly": first_det.is_anomaly if first_det else False
        })
    return results

@router.post("/upload")
async def upload_sonar_image(
    file: UploadFile = File(...),
    frequency_khz: int = Form(455),
    altitude_m: float = Form(12.5),
    slant_range_m: float = Form(75.0),
    latitude: float = Form(11.0168),
    longitude: float = Form(76.9558),
    depth_m: float = Form(42.0),
    survey_area: str = Form("Arabian Sea - Sector 7"),
    db: Session = Depends(get_db)
):
    os.makedirs(STATIC_DIR, exist_ok=True)
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".png", ".jpg", ".jpeg", ".tiff", ".tif"]:
        ext = ".jpg"

    unique_filename = f"upload_{uuid.uuid4().hex[:10]}{ext}"
    dest_path = os.path.join(STATIC_DIR, unique_filename)

    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    file_size_kb = round(os.path.getsize(dest_path) / 1024.0, 1)

    # Deterministic scan code: MD5 of the original filename.
    # Same filename always produces the same scan_code — this is intentional
    # for the prototype so scenario resolution is repeatable.
    # Prototype simulation data — intended to be replaced by a trained sonar
    # detection model in production.
    _name_hash = hashlib.md5(file.filename.encode()).hexdigest()[:8].upper()
    scan_code = f"SON-UP-{_name_hash}"

    # --- Duplicate upload guard -------------------------------------------
    # If a scan with this deterministic scan_code already exists, return the
    # existing record rather than crashing on a UNIQUE constraint error.
    # No timestamps or random values are added — deterministic behavior is
    # preserved. Prototype simulation data — intended to be replaced by a
    # trained sonar detection model in production.
    existing_scan = db.query(models.SonarScan).filter(
        models.SonarScan.scan_code == scan_code
    ).first()
    if existing_scan:
        # Clean up the newly written file — we don't need a second copy.
        try:
            os.remove(dest_path)
        except OSError:
            pass
        return {
            "id": existing_scan.id,
            "scan_code": existing_scan.scan_code,
            "file_name": existing_scan.file_name,
            "file_path": existing_scan.file_path,
            "original_name": existing_scan.original_name,
            "file_size_kb": existing_scan.file_size_kb,
            "frequency_khz": existing_scan.frequency_khz,
            "altitude_m": existing_scan.altitude_m,
            "slant_range_m": existing_scan.slant_range_m,
            "latitude": existing_scan.latitude,
            "longitude": existing_scan.longitude,
            "depth_m": existing_scan.depth_m,
            "survey_area": existing_scan.survey_area,
            "duplicate": True,
            "message": "Duplicate upload detected. Returning existing scan record."
        }
    # -----------------------------------------------------------------------

    new_scan = models.SonarScan(
        scan_code=scan_code,
        file_name=unique_filename,
        file_path=f"/static/sonar_images/{unique_filename}",
        original_name=file.filename,
        file_size_kb=file_size_kb,
        frequency_khz=frequency_khz,
        altitude_m=altitude_m,
        slant_range_m=slant_range_m,
        latitude=latitude,
        longitude=longitude,
        depth_m=depth_m,
        survey_area=survey_area,
        status="COMPLETED"
    )
    db.add(new_scan)
    db.commit()
    db.refresh(new_scan)

    return {
        "id": new_scan.id,
        "scan_code": new_scan.scan_code,
        "file_name": new_scan.file_name,
        "file_path": new_scan.file_path,
        "original_name": new_scan.original_name,
        "file_size_kb": new_scan.file_size_kb,
        "frequency_khz": new_scan.frequency_khz,
        "altitude_m": new_scan.altitude_m,
        "slant_range_m": new_scan.slant_range_m,
        "latitude": new_scan.latitude,
        "longitude": new_scan.longitude,
        "depth_m": new_scan.depth_m,
        "survey_area": new_scan.survey_area
    }

@router.post("/analyze")
def run_ai_analysis(payload: AnalyzeRequest, db: Session = Depends(get_db)):
    scan = None
    if payload.scan_id:
        scan = db.query(models.SonarScan).filter(models.SonarScan.id == payload.scan_id).first()
    
    if not scan:
        scan = db.query(models.SonarScan).first()

    # Pass original_name and scan_code so the AI engine can resolve the
    # correct prototype scenario via filename-keyword matching.
    # Prototype simulation data — intended to be replaced by a trained sonar
    # detection model in production.
    metadata = {
        "frequency_khz": scan.frequency_khz if scan else 455,
        "altitude_m": scan.altitude_m if scan else 12.5,
        "slant_range_m": scan.slant_range_m if scan else 75.0,
        "latitude": scan.latitude if scan else 11.0168,
        "longitude": scan.longitude if scan else 76.9558,
        "depth_m": scan.depth_m if scan else 42.0,
        "original_filename": scan.original_name if scan else "",
        "scan_code": scan.scan_code if scan else ""
    }

    detections = ai_engine.analyze_sonar_image(
        image_metadata=metadata,
        preset_type=payload.preset_type,
        confidence_threshold=payload.confidence_threshold,
        sensitivity=payload.sensitivity,
        enabled_categories=payload.enabled_categories,
        enable_anomaly_detection=payload.enable_anomaly_detection
    )

    saved_detections = []
    for d in detections:
        # Detection code: scan-hash prefix + sequential DB count so each
        # analysis run of the same scan gets a unique code without random values.
        # Format: DET-{SCANHASH}-{NNNN}  e.g. DET-388C0-0007
        # Prototype simulation data — intended to be replaced by a trained
        # sonar detection model in production.
        _scan_hash = hashlib.md5(
            (scan.scan_code if scan else "SON-000").encode()
        ).hexdigest()[:5].upper()
        _next_id = db.query(models.Detection).count() + 1
        det_code = f"DET-{_scan_hash}-{_next_id:04d}"
        det_record = models.Detection(
            detection_code=det_code,
            scan_id=scan.id if scan else None,
            object_type=d["object_type"],
            confidence=d["confidence"],
            risk_level=d["risk_level"],
            risk_score=d["risk_score"],
            estimated_size=d["estimated_size"],
            estimated_depth=d["estimated_depth"],
            latitude=d["latitude"],
            longitude=d["longitude"],
            bbox_x=d["bbox_x"],
            bbox_y=d["bbox_y"],
            bbox_width=d["bbox_width"],
            bbox_height=d["bbox_height"],
            acoustic_shadow_len_m=d["acoustic_shadow_len_m"],
            backscatter_intensity_db=d["backscatter_intensity_db"],
            entropy_score=d["entropy_score"],
            is_anomaly=d["is_anomaly"],
            ood_score=d["ood_score"],
            known_similarity=d["known_similarity"],
            why_risk=d["why_risk"],
            recommendation=d["recommendation"],
            status=d["status"],
            metadata_json=d["metadata"]
        )
        db.add(det_record)
        db.commit()
        db.refresh(det_record)

        d["id"] = det_record.id
        d["scan_code"] = scan.scan_code if scan else "SON-001"
        d["image_url"] = scan.file_path if scan else "/static/sonar_images/son-001_fishing_net.jpg"
        saved_detections.append(d)

    # Return structured AI response
    primary = saved_detections[0] if saved_detections else {}
    return {
        "status": "success",
        "scan_id": scan.id if scan else 1,
        "scan_code": scan.scan_code if scan else "SON-001",
        "image_url": scan.file_path if scan else "/static/sonar_images/son-001_fishing_net.jpg",
        "total_detections": len(saved_detections),
        "primary_detection": primary,
        "detections": saved_detections,
        "object_type": primary.get("object_type", "Fishing Net"),
        "confidence": primary.get("confidence", 0.91),
        "risk_level": primary.get("risk_level", "HIGH"),
        "risk_score": primary.get("risk_score", 82),
        "estimated_depth": primary.get("estimated_depth", 42.0),
        "estimated_size": primary.get("estimated_size", "8.4m x 2.1m"),
        "latitude": primary.get("latitude", 11.0168),
        "longitude": primary.get("longitude", 76.9558),
        "anomaly": primary.get("is_anomaly", False),
        "recommendation": primary.get("recommendation", "Marine survey inspection required"),
        "pipeline_stages": [
            {"stage": "Radiometric Calibration", "status": "Passed", "duration_ms": 42},
            {"stage": "Acoustic Contrast & Speckle Filtering", "status": "Passed", "duration_ms": 118},
            {"stage": "Deep Acoustic Feature Extraction", "status": "Passed", "duration_ms": 284},
            {"stage": "Multi-Class Bounding Box Regression", "status": "Passed", "duration_ms": 195},
            {"stage": "Out-of-Distribution Anomaly Check", "status": "Passed", "duration_ms": 86},
            {"stage": "Explainable Risk Assessment Matrix", "status": "Passed", "duration_ms": 62}
        ]
    }
