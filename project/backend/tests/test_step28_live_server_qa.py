"""
Step 28 Live End-to-End Server QA Test
Tests against the live running FastAPI backend on http://127.0.0.1:8000:
1. Complete flow for Wreck Swath (W.H. Gilbert)
2. Complete flow for Clean Swath (Zero Targets)
3. Geolocation Honesty Rule verification (null lat/long)
4. AI-Assisted Labeling & Mandatory Disclaimer
5. Bounding box pixel coordinates & annotated image accessibility
6. JSON & CSV report exports
7. Upload safety validations
"""

import sys
import os
import io
import json
import urllib.request
import urllib.error
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BACKEND_DIR / "static" / "sonar_images"
BASE_URL = "http://127.0.0.1:8000"

def post_multipart(url: str, filename: str, file_bytes: bytes) -> dict:
    boundary = "----WebKitFormBoundaryStep28QA7MA4YWxkTrZu0gW"
    body = io.BytesIO()
    body.write(f"--{boundary}\r\n".encode())
    body.write(f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode())
    body.write(b"Content-Type: image/png\r\n\r\n")
    body.write(file_bytes)
    body.write(b"\r\n")
    body.write(f"--{boundary}--\r\n".encode())

    req = urllib.request.Request(url, data=body.getvalue())
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    
    try:
        with urllib.request.urlopen(req) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as e:
        err_content = e.read().decode()
        return {"status_code": e.code, "error": err_content}

def get_request(url: str):
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req) as response:
            content_type = response.headers.get("content-type", "")
            data = response.read()
            return response.status, content_type, data
    except urllib.error.HTTPError as e:
        return e.code, "", e.read()

def run_step28_live_server_qa():
    print("\n=======================================================")
    print("STEP 28 LIVE SERVER END-TO-END QA & PRESENTATION AUDIT")
    print(f"Target: {BASE_URL}")
    print("=======================================================\n")

    # 1. Health check
    status, _, data = get_request(f"{BASE_URL}/api/sonar/samples")
    assert status == 200, f"Server unreachable on {BASE_URL}: status {status}"
    print(f"[Check 1] Server is live on {BASE_URL} (HTTP 200)")

    # 2. Upload Validation Tests
    print("\n[Check 2] Testing upload validation on live server...")
    bad_res = post_multipart(f"{BASE_URL}/api/sonar/detect-hybrid", "script.exe", b"binary content")
    assert bad_res.get("status_code") == 400, f"Expected 400 for .exe, got {bad_res}"
    print("  [OK] Correctly rejected .exe file with 400 Bad Request")

    empty_res = post_multipart(f"{BASE_URL}/api/sonar/detect-hybrid", "empty.png", b"")
    assert empty_res.get("status_code") == 400, f"Expected 400 for empty file, got {empty_res}"
    print("  [OK] Correctly rejected empty file with 400 Bad Request")

    # 3. Test Flow 1: Wreck Swath — W.H. Gilbert (Positive Target)
    print("\n[Check 3] Executing complete flow for WRECK SWATH (W.H. Gilbert)...")
    wreck_path = STATIC_DIR / "held_out_test_swath_wreck.png"
    assert wreck_path.exists(), f"Wreck swath missing: {wreck_path}"
    with open(wreck_path, "rb") as f:
        wreck_bytes = f.read()

    res = post_multipart(f"{BASE_URL}/api/sonar/detect-hybrid", "held_out_test_swath_wreck.png", wreck_bytes)
    assert res.get("status") == "success", f"Inference failed: {res}"
    assert res.get("total_detections") >= 1, f"Expected detections >= 1, got {res.get('total_detections')}"
    assert res.get("feature_label") == "AI-Assisted Marine Debris Detection"
    assert res.get("disclaimer") == "AI detection is assistive and should be verified by a human operator."

    print(f"  [OK] Total Detections: {res.get('total_detections')}")
    print(f"  [OK] Feature Label: '{res.get('feature_label')}'")
    print(f"  [OK] AI Disclaimer: '{res.get('disclaimer')}'")

    # Geolocation check
    geo = res.get("geolocation", {})
    assert geo.get("latitude") is None, f"Expected latitude=None, got {geo.get('latitude')}"
    assert geo.get("longitude") is None, f"Expected longitude=None, got {geo.get('longitude')}"
    assert geo.get("status") == "UNAVAILABLE"
    assert "Coordinates unavailable" in geo.get("note", "")
    print("  [OK] Geolocation Honesty: latitude=null, longitude=null, status=UNAVAILABLE (NO fake coordinates)")

    # Bounding box coordinates
    prim = res.get("primary_detection", {})
    assert prim.get("object_type") == "Ship Debris"
    assert prim.get("confidence") >= 0.05
    pb = prim.get("pixel_bbox", {})
    assert all(k in pb for k in ["x1", "y1", "x2", "y2", "width_px", "height_px"])
    assert pb["width_px"] > 0 and pb["height_px"] > 0
    print(f"  [OK] Target Classification: {prim.get('object_type')}")
    print(f"  [OK] Confidence Percentage: {prim.get('confidence_percent')}%")
    print(f"  [OK] Pixel Coordinates: [{pb['x1']}, {pb['y1']}, {pb['x2']}, {pb['y2']}] | Dimensions: {pb['width_px']}x{pb['height_px']}px")

    # Annotated image accessibility
    annotated_url = res.get("annotated_image_url")
    assert annotated_url
    img_status, img_ctype, img_data = get_request(f"{BASE_URL}{annotated_url}")
    assert img_status == 200 and "image" in img_ctype
    assert len(img_data) > 10000
    print(f"  [OK] Annotated Image accessible on live server: {annotated_url} ({len(img_data)} bytes)")

    # JSON report export
    scan_id = res.get("scan_id")
    json_status, json_ctype, json_bytes = get_request(f"{BASE_URL}/api/sonar/export/json/{scan_id}")
    assert json_status == 200 and "application/json" in json_ctype
    json_obj = json.loads(json_bytes.decode())
    assert json_obj.get("report_title") == "MarineEye AI-Assisted Sonar Debris Detection Report"
    assert json_obj.get("disclaimer") == "AI detection is assistive and should be verified by a human operator."
    assert len(json_obj.get("detections")) == res.get("total_detections")
    print(f"  [OK] JSON Report Export verified: {len(json_bytes)} bytes downloaded")

    # CSV report export
    csv_status, csv_ctype, csv_bytes = get_request(f"{BASE_URL}/api/sonar/export/csv/{scan_id}")
    assert csv_status == 200 and "text/csv" in csv_ctype
    csv_str = csv_bytes.decode()
    assert "detection_code,scan_code,object_type,confidence_percent" in csv_str
    assert "Ship Debris" in csv_str
    assert "AI detection is assistive and should be verified by a human operator." in csv_str
    print(f"  [OK] CSV Report Export verified: {len(csv_bytes)} bytes downloaded")

    # 4. Test Flow 2: Clean Swath — Zero Targets (Clean Seabed)
    print("\n[Check 4] Executing complete flow for CLEAN SWATH (Zero Targets)...")
    clean_path = STATIC_DIR / "step26_test_swath_01.png"
    assert clean_path.exists(), f"Clean swath missing: {clean_path}"
    with open(clean_path, "rb") as f:
        clean_bytes = f.read()

    clean_res = post_multipart(f"{BASE_URL}/api/sonar/detect-hybrid", "step26_test_swath_01.png", clean_bytes)
    assert clean_res.get("status") == "success"
    assert clean_res.get("total_detections") == 0, f"Expected 0 detections on clean swath, got {clean_res.get('total_detections')}"
    assert clean_res.get("is_clean_background") is True
    assert clean_res.get("primary_detection") is None
    clean_geo = clean_res.get("geolocation", {})
    assert clean_geo.get("latitude") is None and clean_geo.get("longitude") is None
    print("  [OK] Zero detections on clean swath (0 false alarms)")
    print(f"  [OK] is_clean_background = {clean_res.get('is_clean_background')}")
    print("  [OK] Geolocation Honesty: latitude=null, longitude=null")

    # Clean CSV export
    clean_id = clean_res.get("scan_id")
    c_status, c_ctype, c_bytes = get_request(f"{BASE_URL}/api/sonar/export/csv/{clean_id}")
    assert c_status == 200
    assert "CLEAN_BACKGROUND" in c_bytes.decode()
    print("  [OK] Clean background CSV export verified with CLEAN_BACKGROUND row")

    print("\n=======================================================")
    print("ALL LIVE SERVER QA CHECKS PASSED (100% OPERATIONAL)!")
    print("=======================================================\n")

if __name__ == "__main__":
    run_step28_live_server_qa()
