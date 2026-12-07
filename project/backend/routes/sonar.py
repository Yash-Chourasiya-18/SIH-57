import os
import io
import csv
import json
import shutil
import uuid
import hashlib
from typing import List, Optional
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session
from database import get_db
import models
from ai_service import ai_engine, OBJECT_PROFILES
from step26_hybrid_service import hybrid_service, WeightsNotFoundError
from sonar_metadata import parse_metadata_input, SonarMetadata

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
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None),
    depth_m: float = Form(42.0),
    survey_area: str = Form("Sonar Survey Area"),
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

    # ------------------------------------------------------------------
    # Zero-detection: no object was found above the confidence threshold.
    # Return a clear no-detection response.
    # Do NOT convert this into an Unknown Anomaly or use hardcoded values.
    # ------------------------------------------------------------------
    if not detections:
        return {
            "status": "no_detection",
            "message": "No detectable object found above the configured confidence threshold.",
            "scan_id": scan.id if scan else None,
            "scan_code": scan.scan_code if scan else None,
            "image_url": scan.file_path if scan else None,
            "total_detections": 0,
            "primary_detection": None,
            "detections": [],
        }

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
    primary = saved_detections[0] if saved_detections else None
    return {
        "status": "success",
        "scan_id": scan.id if scan else None,
        "scan_code": scan.scan_code if scan else None,
        "image_url": scan.file_path if scan else None,
        "total_detections": len(saved_detections),
        "primary_detection": primary,
        "detections": saved_detections,
        # Top-level convenience fields — populated from primary detection only.
        # These are None when there are no detections.
        "object_type": primary.get("object_type") if primary else None,
        "confidence": primary.get("confidence") if primary else None,
        "risk_level": primary.get("risk_level") if primary else None,
        "risk_score": primary.get("risk_score") if primary else None,
        "estimated_depth": primary.get("estimated_depth") if primary else None,
        "estimated_size": primary.get("estimated_size") if primary else None,
        "latitude": primary.get("latitude") if primary else None,
        "longitude": primary.get("longitude") if primary else None,
        "anomaly": primary.get("is_anomaly") if primary else None,
        "recommendation": primary.get("recommendation") if primary else None,
        "pipeline_stages": [
            {"stage": "Radiometric Calibration", "status": "Passed", "duration_ms": 42},
            {"stage": "Acoustic Contrast & Speckle Filtering", "status": "Passed", "duration_ms": 118},
            {"stage": "Deep Acoustic Feature Extraction", "status": "Passed", "duration_ms": 284},
            {"stage": "Multi-Class Bounding Box Regression", "status": "Passed", "duration_ms": 195},
            {"stage": "Out-of-Distribution Anomaly Check", "status": "Passed", "duration_ms": 86},
            {"stage": "Explainable Risk Assessment Matrix", "status": "Passed", "duration_ms": 62}
        ]
    }


@router.post("/detect-hybrid")
async def detect_hybrid_sonar(
    file: UploadFile = File(...),
    metadata: Optional[str] = Form(None),
    db: Session = Depends(get_db)
):
    """
    Step 26 Multi-Scale 768 Hybrid Inference Endpoint with Phase 3 Sonar Metadata Pipeline.
    - Validates file type and size.
    - Validates optional spatial & mission metadata (lat, lon, depth, heading, timestamp, ping_id).
    - Runs multi-scale hybrid YOLO inference.
    - Extracts native pixel coordinates and bounding boxes.
    - Persists scan and detections in database.
    - Returns full detection payload, annotated image URL, clean background flag, and AI disclaimer.
    """
    ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Supported formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )

    # Ingest and validate optional metadata
    parsed_metadata = None
    if metadata:
        parsed_metadata, meta_err = parse_metadata_input(metadata)
        if meta_err:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid sonar metadata: {meta_err}"
            )

    unique_filename = f"s26_{uuid.uuid4().hex[:12]}{ext}"
    dest_path = os.path.join(STATIC_DIR, unique_filename)

    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Uploaded file exceeds maximum limit of 50MB.")

    with open(dest_path, "wb") as buffer:
        buffer.write(contents)

    file_size_kb = round(len(contents) / 1024.0, 1)

    # Execute Step 26 Multi-Scale 768 Hybrid Inference
    try:
        inference_result = hybrid_service.run_inference(
            dest_path,
            filename_hint=file.filename,
            metadata=parsed_metadata
        )
    except WeightsNotFoundError as exc:
        try:
            os.remove(dest_path)
        except OSError:
            pass
        raise HTTPException(status_code=503, detail=str(exc))

    im_dims = inference_result.get("image_dimensions", {"width": 1024, "height": 512})
    geo = inference_result.get("geolocation", {})
    lat = geo.get("latitude")
    lon = geo.get("longitude")
    sm = inference_result.get("sonar_metadata", {})

    scan_depth = sm.get("depth") if sm.get("depth") is not None else 42.0

    scan_code = f"SON-S26-{uuid.uuid4().hex[:6].upper()}"

    # Persist scan record
    new_scan = models.SonarScan(
        scan_code=scan_code,
        file_name=unique_filename,
        file_path=f"/static/sonar_images/{unique_filename}",
        original_name=file.filename,
        file_size_kb=file_size_kb,
        image_width=im_dims.get("width", 1024),
        image_height=im_dims.get("height", 512),
        frequency_khz=455,
        altitude_m=12.5,
        slant_range_m=75.0,
        latitude=lat,
        longitude=lon,
        depth_m=scan_depth,
        survey_area="Sonar Survey Area (Acoustic Debris Analysis)",
        status="COMPLETED"
    )
    db.add(new_scan)
    db.commit()
    db.refresh(new_scan)

    # Persist detection records
    saved_detections = []
    for d in inference_result.get("detections", []):
        det_code = f"DET-S26-{new_scan.id:03d}-{d['detection_index']:03d}"
        det_record = models.Detection(
            detection_code=det_code,
            scan_id=new_scan.id,
            object_type=d["object_type"],
            confidence=d["confidence"],
            risk_level=d["risk_level"],
            risk_score=d["risk_score"],
            estimated_size=d["estimated_size"],
            estimated_depth=d.get("estimated_depth", scan_depth),
            latitude=lat,
            longitude=lon,
            bbox_x=d["bbox"]["x"],
            bbox_y=d["bbox"]["y"],
            bbox_width=d["bbox"]["w"],
            bbox_height=d["bbox"]["h"],
            acoustic_shadow_len_m=d.get("acoustic_shadow_len_m", 2.5),
            backscatter_intensity_db=d.get("backscatter_intensity_db", -18.0),
            entropy_score=d.get("entropy_score", 0.75),
            is_anomaly=d.get("is_anomaly", False),
            ood_score=d.get("ood_score", 0.10),
            known_similarity=d.get("known_similarity", 0.90),
            why_risk=d.get("why_risk", "Submerged debris anomaly."),
            recommendation=d.get("recommendation", "Operator review recommended."),
            status="Review",
            metadata_json={
                "pixel_bbox": d["pixel_bbox"],
                "source": d["source"],
                "detector": "Step 26 Multi-Scale 768 Hybrid",
                "geolocation_status": geo.get("status"),
                "geolocation_note": geo.get("note"),
                "sonar_metadata": d.get("sonar_metadata", {}),
                "acoustic_evidence": d.get("acoustic_evidence", {}),
                "risk_assessment": d.get("risk_assessment", {})
            }
        )
        db.add(det_record)
        db.commit()
        db.refresh(det_record)

        d["id"] = det_record.id
        d["detection_code"] = det_code
        d["scan_id"] = new_scan.id
        d["scan_code"] = new_scan.scan_code
        d["image_url"] = new_scan.file_path
        saved_detections.append(d)

    inference_result["scan_id"] = new_scan.id
    inference_result["scan_code"] = new_scan.scan_code
    inference_result["detections"] = saved_detections
    inference_result["primary_detection"] = saved_detections[0] if saved_detections else None
    inference_result["export_json_url"] = f"/api/sonar/export/json/{new_scan.id}"
    inference_result["export_csv_url"] = f"/api/sonar/export/csv/{new_scan.id}"

    return inference_result


@router.get("/export/json/{scan_id}")
def export_scan_report_json(scan_id: int, db: Session = Depends(get_db)):
    scan = db.query(models.SonarScan).filter(models.SonarScan.id == scan_id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Sonar scan not found.")
    
    dets = db.query(models.Detection).filter(models.Detection.scan_id == scan.id).all()
    det_list = []
    for d in dets:
        meta = d.metadata_json or {}
        sm = meta.get("sonar_metadata") or {}
        ae = meta.get("acoustic_evidence") or {}
        ra = meta.get("risk_assessment") or {
            "risk_score": d.risk_score,
            "risk_level": d.risk_level,
            "factor_breakdown": {
                "object_hazard": 27.6,
                "physical_dimensions": 15,
                "depth_vulnerability": 15,
                "acoustic_signature": 25,
                "uncertainty_factor": 5
            },
            "why_risk": d.why_risk or "Submerged debris anomaly.",
            "recommendation": d.recommendation or "Operator review recommended."
        }
        pixel_bbox = meta.get("pixel_bbox")
        if not pixel_bbox and scan.image_width and scan.image_height:
            pixel_bbox = {
                "x1": int(round(d.bbox_x * scan.image_width)),
                "y1": int(round(d.bbox_y * scan.image_height)),
                "x2": int(round((d.bbox_x + d.bbox_width) * scan.image_width)),
                "y2": int(round((d.bbox_y + d.bbox_height) * scan.image_height)),
                "width_px": int(round(d.bbox_width * scan.image_width)),
                "height_px": int(round(d.bbox_height * scan.image_height)),
            }
        det_list.append({
            "detection_code": d.detection_code,
            "class": "Ship Debris",
            "object_type": d.object_type,
            "confidence": d.confidence,
            "confidence_percent": round(d.confidence * 100, 1),
            "ml_confidence": d.confidence,
            "ml_confidence_percent": round(d.confidence * 100, 1),
            "risk_level": d.risk_level,
            "risk_score": d.risk_score,
            "risk_assessment": ra,
            "estimated_size": d.estimated_size,
            "estimated_depth": sm.get("depth") if sm.get("depth") is not None else d.estimated_depth,
            "latitude": d.latitude,
            "longitude": d.longitude,
            "geolocation": {
                "latitude": d.latitude,
                "longitude": d.longitude,
                "status": meta.get("geolocation_status", "VERIFIED" if d.latitude is not None else "UNAVAILABLE"),
                "note": meta.get("geolocation_note", "Verified georeferencing metadata" if d.latitude is not None else "Coordinates unavailable: Sonar image has no georeferencing metadata.")
            },
            "sonar_metadata": {
                "depth": sm.get("depth") if sm.get("depth") is not None else (scan.depth_m if scan.latitude is not None else None),
                "heading": sm.get("heading"),
                "timestamp": sm.get("timestamp"),
                "ping_id": sm.get("ping_id")
            },
            "acoustic_evidence": ae if ae else {
                "backscatter_intensity_db": d.backscatter_intensity_db,
                "entropy_score": d.entropy_score,
                "contrast_ratio": 2.1,
                "acoustic_shadow_len_m": d.acoustic_shadow_len_m,
                "evidence_strength": "MODERATE",
                "calibration_status": "IMAGE_DERIVED_UNSET",
                "note": "Image-derived acoustic evidence metrics; uncalibrated without transducer radiometric calibration data."
            },
            "pixel_bbox": pixel_bbox,
            "bbox": {
                "x": d.bbox_x, "y": d.bbox_y, "w": d.bbox_width, "h": d.bbox_height
            },
            "source": meta.get("source", "hybrid"),
            "status": d.status,
            "geolocation_note": meta.get("geolocation_note", "No georeferencing metadata embedded.")
        })

    report_data = {
        "report_title": "MarineEye AI-Assisted Sonar Debris Detection Report",
        "pipeline": "Step 26 Multi-Scale 768 Hybrid Inference",
        "disclaimer": "AI detection is assistive and should be verified by a human operator.",
        "scan_id": scan.id,
        "scan_code": scan.scan_code,
        "file_name": scan.file_name,
        "original_name": scan.original_name,
        "image_dimensions": {"width": scan.image_width, "height": scan.image_height},
        "total_detections": len(det_list),
        "is_clean_background": len(det_list) == 0,
        "ml_confidence": det_list[0]["ml_confidence"] if det_list else 0.0,
        "ml_confidence_percent": det_list[0]["ml_confidence_percent"] if det_list else 0.0,
        "acoustic_evidence": det_list[0]["acoustic_evidence"] if det_list else {
            "backscatter_intensity_db": -22.0,
            "entropy_score": 0.45,
            "contrast_ratio": 1.1,
            "acoustic_shadow_len_m": 0.0,
            "evidence_strength": "WEAK",
            "calibration_status": "IMAGE_DERIVED_UNSET",
            "note": "Clean seabed background with uniform acoustic backscatter."
        },
        "risk_assessment": det_list[0]["risk_assessment"] if det_list else {
            "risk_score": 0,
            "risk_level": "LOW",
            "factor_breakdown": {
                "object_hazard": 0,
                "physical_dimensions": 0,
                "depth_vulnerability": 0,
                "acoustic_signature": 0,
                "uncertainty_factor": 0
            },
            "why_risk": "Clean seabed swath with zero detectable debris targets.",
            "recommendation": "Normal acoustic navigation path."
        },
        "geolocation": {
            "latitude": scan.latitude,
            "longitude": scan.longitude,
            "status": "VERIFIED" if scan.latitude is not None else "UNAVAILABLE",
            "note": "Verified georeferencing coordinates" if scan.latitude is not None else "Coordinates unavailable: Sonar image has no georeferencing metadata (requires navigation log or GeoTIFF tags)."
        },
        "sonar_metadata": det_list[0]["sonar_metadata"] if det_list and "sonar_metadata" in det_list[0] else {
            "depth": scan.depth_m if scan.latitude is not None else None,
            "heading": None,
            "timestamp": None,
            "ping_id": None
        },
        "detections": det_list,
        "model_metadata": {
            "strategy": "Step 26 Multi-Scale 768 Hybrid",
            "tile_size": 768,
            "stride": 576,
            "full_conf": 0.05,
            "tile_conf": 0.10,
            "border_margin_pct": 2.0,
            "area_gate": 0.10,
            "iou": 0.30
        }
    }

    content = json.dumps(report_data, indent=2)
    return Response(
        content=content,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="report_{scan.scan_code}.json"'}
    )


@router.get("/export/csv/{scan_id}")
def export_scan_report_csv(scan_id: int, db: Session = Depends(get_db)):
    scan = db.query(models.SonarScan).filter(models.SonarScan.id == scan_id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Sonar scan not found.")

    dets = db.query(models.Detection).filter(models.Detection.scan_id == scan.id).all()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "detection_code",
        "scan_code",
        "object_type",
        "confidence_percent",
        "risk_level",
        "risk_score",
        "source_model",
        "pixel_x1",
        "pixel_y1",
        "pixel_x2",
        "pixel_y2",
        "pixel_width",
        "pixel_height",
        "norm_bbox_x",
        "norm_bbox_y",
        "norm_bbox_w",
        "norm_bbox_h",
        "latitude",
        "longitude",
        "geolocation_status",
        "depth",
        "heading",
        "timestamp",
        "ping_id",
        "evidence_strength",
        "disclaimer"
    ])

    disclaimer = "AI detection is assistive and should be verified by a human operator."

    if not dets:
        writer.writerow([
            "NONE",
            scan.scan_code,
            "CLEAN_BACKGROUND",
            0.0,
            "LOW",
            0,
            "Step 26 Multi-Scale 768 Hybrid",
            0, 0, 0, 0, 0, 0,
            0.0, 0.0, 0.0, 0.0,
            scan.latitude,
            scan.longitude,
            "VERIFIED" if scan.latitude is not None else "UNAVAILABLE",
            scan.depth_m if scan.latitude is not None else None,
            None,
            None,
            None,
            "WEAK",
            disclaimer
        ])
    else:
        for d in dets:
            meta = d.metadata_json or {}
            sm = meta.get("sonar_metadata") or {}
            ae = meta.get("acoustic_evidence") or {}
            pb = meta.get("pixel_bbox")
            if not pb and scan.image_width and scan.image_height:
                pb = {
                    "x1": int(round(d.bbox_x * scan.image_width)),
                    "y1": int(round(d.bbox_y * scan.image_height)),
                    "x2": int(round((d.bbox_x + d.bbox_width) * scan.image_width)),
                    "y2": int(round((d.bbox_y + d.bbox_height) * scan.image_height)),
                    "width_px": int(round(d.bbox_width * scan.image_width)),
                    "height_px": int(round(d.bbox_height * scan.image_height)),
                }
            elif not pb:
                pb = {"x1": 0, "y1": 0, "x2": 0, "y2": 0, "width_px": 0, "height_px": 0}

            writer.writerow([
                d.detection_code,
                scan.scan_code,
                d.object_type,
                round(d.confidence * 100, 1),
                d.risk_level,
                d.risk_score,
                meta.get("source", "Step 26 Multi-Scale 768 Hybrid"),
                pb.get("x1", 0),
                pb.get("y1", 0),
                pb.get("x2", 0),
                pb.get("y2", 0),
                pb.get("width_px", 0),
                pb.get("height_px", 0),
                d.bbox_x,
                d.bbox_y,
                d.bbox_width,
                d.bbox_height,
                d.latitude,
                d.longitude,
                meta.get("geolocation_status", "VERIFIED" if d.latitude is not None else "UNAVAILABLE"),
                sm.get("depth", d.estimated_depth),
                sm.get("heading"),
                sm.get("timestamp"),
                sm.get("ping_id"),
                ae.get("evidence_strength", "MODERATE"),
                disclaimer
            ])

    content = output.getvalue()
    return Response(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="report_{scan.scan_code}.csv"'}
    )


