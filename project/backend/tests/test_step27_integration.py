"""
Step 27 Automated Backend Integration Test
Validates:
1. Safe image upload validation
2. Model loading & Step 26 Multi-Scale 768 Hybrid inference
3. Detection schema, pixel coordinates, and bounding box regression
4. Strict Geolocation Rule: zero invented coordinates (latitude=None, longitude=None)
5. JSON report generation and export endpoint
6. CSV report generation and export endpoint
7. AI-assisted disclaimer and feature labels
"""

import sys
import os
from pathlib import Path

# Add backend directory to sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from database import init_db
from main import app
import models

# Ensure database tables exist
init_db()

client = TestClient(app)

def test_step27_end_to_end_pipeline():
    print("\n=======================================================")
    print("STEP 27 BACKEND INTEGRATION TEST: FULL PIPELINE AUDIT")
    print("=======================================================\n")

    # 1. Test image upload validation
    print("[Test 1] Validating file upload safety...")
    bad_res = client.post(
        "/api/sonar/detect-hybrid",
        files={"file": ("malicious_script.exe", b"echo 'bad'", "application/octet-stream")}
    )
    assert bad_res.status_code == 400, f"Expected 400 for .exe file, got {bad_res.status_code}"
    print("  ✓ Correctly rejected invalid file extension (.exe) with 400 Bad Request.")

    empty_res = client.post(
        "/api/sonar/detect-hybrid",
        files={"file": ("empty.png", b"", "image/png")}
    )
    assert empty_res.status_code == 400, f"Expected 400 for empty file, got {empty_res.status_code}"
    print("  ✓ Correctly rejected empty file with 400 Bad Request.")

    # 2. Test Step 26 inference on held-out test swath
    print("\n[Test 2] Running Step 26 Multi-Scale 768 Hybrid inference on held-out test swath...")
    test_swath_path = BACKEND_DIR / "static" / "sonar_images" / "held_out_test_swath_wreck.png"
    assert test_swath_path.exists(), f"Test swath not found at: {test_swath_path}"

    with open(test_swath_path, "rb") as f:
        response = client.post(
            "/api/sonar/detect-hybrid",
            files={"file": ("held_out_test_swath_wreck.png", f, "image/png")}
        )

    assert response.status_code == 200, f"Expected 200 OK, got {response.status_code}: {response.text}"
    data = response.json()

    print("  ✓ Status 200 OK received from /api/sonar/detect-hybrid")
    print(f"  ✓ Scan Code: {data.get('scan_code')} | Scan ID: {data.get('scan_id')}")
    print(f"  ✓ Total Detections: {data.get('total_detections')}")
    print(f"  ✓ Feature Label: '{data.get('feature_label')}'")
    assert data.get("feature_label") == "AI-Assisted Marine Debris Detection", "Incorrect feature label"

    # 3. Verify AI Disclaimer
    print("\n[Test 3] Verifying mandatory AI Disclaimer...")
    expected_disclaimer = "AI detection is assistive and should be verified by a human operator."
    assert data.get("disclaimer") == expected_disclaimer, f"Disclaimer mismatch: {data.get('disclaimer')}"
    print(f"  ✓ Verified Disclaimer: '{data.get('disclaimer')}'")

    # 4. Verify Strict Geolocation Rule
    print("\n[Test 4] Verifying Strict Geolocation Rule (NO invented coordinates)...")
    geo = data.get("geolocation", {})
    assert geo.get("latitude") is None, f"Expected latitude=None, got {geo.get('latitude')}"
    assert geo.get("longitude") is None, f"Expected longitude=None, got {geo.get('longitude')}"
    assert geo.get("status") == "UNAVAILABLE", f"Expected status=UNAVAILABLE, got {geo.get('status')}"
    assert "Coordinates unavailable" in geo.get("note", ""), "Missing note on why coordinates are unavailable"
    print("  ✓ Verified latitude=null and longitude=null (Strict physical honesty).")
    print(f"  ✓ Geolocation note: '{geo.get('note')}'")

    # 5. Verify Pixel Coordinates & Bounding Boxes
    print("\n[Test 5] Verifying Bounding Box Pixel Coordinates...")
    detections = data.get("detections", [])
    assert len(detections) > 0, "Expected at least 1 detection on historical wreck swath"
    for d in detections:
        pb = d.get("pixel_bbox", {})
        assert "x1" in pb and "y1" in pb and "x2" in pb and "y2" in pb, "Missing pixel coordinate fields"
        assert pb["x2"] > pb["x1"], "Invalid width (x2 <= x1)"
        assert pb["y2"] > pb["y1"], "Invalid height (y2 <= y1)"
        assert d.get("object_type") == "Ship Debris", f"Expected Ship Debris, got {d.get('object_type')}"
        assert d.get("confidence") >= 0.05, f"Confidence {d.get('confidence')} below threshold"
        print(f"  ✓ Target {d.get('detection_code')}: {d.get('object_type')} (conf: {d.get('confidence_percent')}%)")
        print(f"    Pixel BBox: [{pb['x1']}, {pb['y1']}, {pb['x2']}, {pb['y2']}] | Size: {pb['width_px']}x{pb['height_px']}px")
        print(f"    Normalized: {d.get('bbox')}")

    # 6. Verify Annotated Image was generated
    print("\n[Test 6] Verifying Annotated Image Generation...")
    annotated_url = data.get("annotated_image_url")
    assert annotated_url, "Missing annotated_image_url"
    annotated_file = BACKEND_DIR / annotated_url.lstrip("/")
    assert annotated_file.exists(), f"Annotated image file not found on disk: {annotated_file}"
    assert annotated_file.stat().st_size > 5000, "Annotated image appears empty or corrupt"
    print(f"  ✓ Verified annotated image generated on disk ({annotated_file.stat().st_size} bytes): {annotated_file.name}")

    # 7. Verify JSON Report Export Endpoint
    scan_id = data.get("scan_id")
    print(f"\n[Test 7] Testing JSON Report Export (/api/sonar/export/json/{scan_id})...")
    json_res = client.get(f"/api/sonar/export/json/{scan_id}")
    assert json_res.status_code == 200, f"Expected 200 OK, got {json_res.status_code}"
    assert "application/json" in json_res.headers.get("content-type", "")
    json_data = json_res.json()
    assert json_data.get("report_title") == "MarineEye AI-Assisted Sonar Debris Detection Report"
    assert json_data.get("disclaimer") == expected_disclaimer
    assert json_data.get("scan_id") == scan_id
    assert len(json_data.get("detections")) == len(detections)
    print("  ✓ JSON Report Export endpoint verified successfully with valid schema.")

    # 8. Verify CSV Report Export Endpoint
    print(f"\n[Test 8] Testing CSV Report Export (/api/sonar/export/csv/{scan_id})...")
    csv_res = client.get(f"/api/sonar/export/csv/{scan_id}")
    assert csv_res.status_code == 200, f"Expected 200 OK, got {csv_res.status_code}"
    assert "text/csv" in csv_res.headers.get("content-type", "")
    csv_text = csv_res.text
    assert "detection_code,scan_code,object_type" in csv_text
    assert "pixel_x1,pixel_y1,pixel_x2,pixel_y2" in csv_text
    assert expected_disclaimer in csv_text
    print("  ✓ CSV Report Export endpoint verified successfully with tabular CSV content.")

    # 9. Verify Clean Background Swath (0 false alarms)
    print("\n[Test 9] Testing Clean Seabed Background Swath (Zero Target Swath)...")
    clean_swath_path = BACKEND_DIR / "static" / "sonar_images" / "step26_test_swath_01.png"
    assert clean_swath_path.exists(), f"Clean swath not found at: {clean_swath_path}"

    with open(clean_swath_path, "rb") as f:
        clean_res = client.post(
            "/api/sonar/detect-hybrid",
            files={"file": ("step26_test_swath_01.png", f, "image/png")}
        )
    assert clean_res.status_code == 200
    clean_data = clean_res.json()
    assert clean_data.get("total_detections") == 0, f"Expected 0 detections, got {clean_data.get('total_detections')}"
    assert clean_data.get("is_clean_background") is True, "Expected is_clean_background=True"
    print(f"  ✓ Clean seabed verified with 0 false alarms (is_clean_background={clean_data.get('is_clean_background')})")

    clean_scan_id = clean_data.get("scan_id")
    clean_csv_res = client.get(f"/api/sonar/export/csv/{clean_scan_id}")
    assert clean_csv_res.status_code == 200
    assert "CLEAN_BACKGROUND" in clean_csv_res.text
    print("  ✓ Clean background CSV export verified with CLEAN_BACKGROUND row.")

    print("\n=======================================================")
    print("ALL STEP 27 BACKEND INTEGRATION TESTS PASSED (9/9)!")
    print("=======================================================\n")

if __name__ == "__main__":
    test_step27_end_to_end_pipeline()
