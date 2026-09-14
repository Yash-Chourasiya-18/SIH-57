"""
Phase 3 Sonar Metadata Pipeline Integration Test Suite
Validates:
A. Valid metadata -> coordinates and metadata correctly propagated, status=VERIFIED.
B. Missing metadata -> zero fabricated coordinates, status=UNAVAILABLE.
C. Invalid latitude/longitude -> safely rejected with HTTP 400 Bad Request.
D. Invalid depth/heading/timestamp -> safely rejected with HTTP 400 Bad Request.
E. Existing image-only inference -> still works identically.
F. Existing positive W.H. Gilbert test -> detector retains debris targets.
G. Existing Clean Seabed test -> zero false positives on clean swath.
H. JSON and CSV export verification with metadata fields.
"""

import sys
import os
import json
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from database import init_db
from main import app
from sonar_metadata import parse_metadata_input, parse_metadata_csv, SonarMetadata

init_db()
client = TestClient(app)

STATIC_DIR = BACKEND_DIR / "static" / "sonar_images"
WRECK_SWATH = STATIC_DIR / "held_out_test_swath_wreck.png"
CLEAN_SWATH = STATIC_DIR / "step26_test_swath_01.png"


def run_phase3_metadata_tests():
    print("\n=======================================================")
    print("MARINEEYE — PHASE 3: REAL SONAR METADATA PIPELINE TESTS")
    print("=======================================================\n")

    assert WRECK_SWATH.exists(), f"Wreck swath missing at {WRECK_SWATH}"
    assert CLEAN_SWATH.exists(), f"Clean swath missing at {CLEAN_SWATH}"

    # ── TEST A: Valid metadata propagation ────────────────────────────
    print("[Test A] Testing valid metadata ingestion and propagation...")
    valid_meta = {
        "latitude": -20.0000,
        "longitude": 80.0000,
        "depth": 42.5,
        "heading": 127.4,
        "timestamp": "2026-09-14T10:30:00Z",
        "ping_id": "PING_000123"
    }

    with open(WRECK_SWATH, "rb") as f:
        response_a = client.post(
            "/api/sonar/detect-hybrid",
            files={"file": ("held_out_test_swath_wreck.png", f, "image/png")},
            data={"metadata": json.dumps(valid_meta)}
        )

    assert response_a.status_code == 200, f"Expected 200, got {response_a.status_code}: {response_a.text}"
    data_a = response_a.json()

    # Top-level geolocation verification
    geo_a = data_a.get("geolocation", {})
    assert geo_a.get("latitude") == -20.0, f"Expected lat -20.0, got {geo_a.get('latitude')}"
    assert geo_a.get("longitude") == 80.0, f"Expected lon 80.0, got {geo_a.get('longitude')}"
    assert geo_a.get("status") == "VERIFIED", f"Expected status VERIFIED, got {geo_a.get('status')}"
    print(f"  ✓ Top-level Geolocation: lat={geo_a.get('latitude')}, lon={geo_a.get('longitude')}, status={geo_a.get('status')}")

    # Top-level sonar metadata verification
    sm_a = data_a.get("sonar_metadata", {})
    assert sm_a.get("depth") == 42.5, f"Expected depth 42.5, got {sm_a.get('depth')}"
    assert sm_a.get("heading") == 127.4, f"Expected heading 127.4, got {sm_a.get('heading')}"
    assert sm_a.get("timestamp") == "2026-09-14T10:30:00Z"
    assert sm_a.get("ping_id") == "PING_000123"
    print(f"  ✓ Top-level Sonar Metadata: depth={sm_a.get('depth')}, heading={sm_a.get('heading')}, ping_id={sm_a.get('ping_id')}")

    # Detection-level metadata attachment
    detections_a = data_a.get("detections", [])
    assert len(detections_a) >= 1, "Expected detections on wreck swath"
    for d in detections_a:
        assert d.get("class") == "Ship Debris", f"Expected class 'Ship Debris', got {d.get('class')}"
        d_geo = d.get("geolocation", {})
        assert d_geo.get("latitude") == -20.0
        assert d_geo.get("longitude") == 80.0
        assert d_geo.get("status") == "VERIFIED"
        d_sm = d.get("sonar_metadata", {})
        assert d_sm.get("depth") == 42.5
        assert d_sm.get("heading") == 127.4
        assert d_sm.get("ping_id") == "PING_000123"
    print("  ✓ Attached verified metadata and geolocation to every detection result.")

    # ── TEST B: Missing metadata (Zero fabricated coordinates) ─────────
    print("\n[Test B] Testing missing metadata (Physical honesty rule)...")
    with open(WRECK_SWATH, "rb") as f:
        response_b = client.post(
            "/api/sonar/detect-hybrid",
            files={"file": ("held_out_test_swath_wreck.png", f, "image/png")},
            data={"metadata": ""}
        )
    assert response_b.status_code == 200
    data_b = response_b.json()
    geo_b = data_b.get("geolocation", {})
    assert geo_b.get("latitude") is None, f"Expected lat None, got {geo_b.get('latitude')}"
    assert geo_b.get("longitude") is None, f"Expected lon None, got {geo_b.get('longitude')}"
    assert geo_b.get("status") == "UNAVAILABLE"
    sm_b = data_b.get("sonar_metadata", {})
    assert sm_b.get("depth") is None
    assert sm_b.get("heading") is None
    print("  ✓ Correctly returned latitude=null, longitude=null, status=UNAVAILABLE (zero fabricated metadata).")

    # ── TEST C: Invalid latitude/longitude rejection ──────────────────
    print("\n[Test C] Testing invalid latitude/longitude rejection...")
    bad_lat = {"latitude": 105.0, "longitude": 80.0}
    with open(WRECK_SWATH, "rb") as f:
        res_bad_lat = client.post(
            "/api/sonar/detect-hybrid",
            files={"file": ("held_out_test_swath_wreck.png", f, "image/png")},
            data={"metadata": json.dumps(bad_lat)}
        )
    assert res_bad_lat.status_code == 400, f"Expected 400 for lat 105.0, got {res_bad_lat.status_code}"
    print(f"  ✓ Rejected lat=105.0 with 400 Bad Request: '{res_bad_lat.json().get('detail')}'")

    bad_lon = {"latitude": -20.0, "longitude": -195.0}
    with open(WRECK_SWATH, "rb") as f:
        res_bad_lon = client.post(
            "/api/sonar/detect-hybrid",
            files={"file": ("held_out_test_swath_wreck.png", f, "image/png")},
            data={"metadata": json.dumps(bad_lon)}
        )
    assert res_bad_lon.status_code == 400, f"Expected 400 for lon -195.0, got {res_bad_lon.status_code}"
    print(f"  ✓ Rejected lon=-195.0 with 400 Bad Request: '{res_bad_lon.json().get('detail')}'")

    # ── TEST D: Invalid depth/heading/timestamp rejection ──────────────
    print("\n[Test D] Testing invalid depth, heading, and timestamp rejection...")
    bad_depth = {"depth": -12.5}
    with open(WRECK_SWATH, "rb") as f:
        res_bad_depth = client.post(
            "/api/sonar/detect-hybrid",
            files={"file": ("held_out_test_swath_wreck.png", f, "image/png")},
            data={"metadata": json.dumps(bad_depth)}
        )
    assert res_bad_depth.status_code == 400
    print(f"  ✓ Rejected depth=-12.5 with 400 Bad Request: '{res_bad_depth.json().get('detail')}'")

    bad_heading = {"heading": 380.0}
    with open(WRECK_SWATH, "rb") as f:
        res_bad_heading = client.post(
            "/api/sonar/detect-hybrid",
            files={"file": ("held_out_test_swath_wreck.png", f, "image/png")},
            data={"metadata": json.dumps(bad_heading)}
        )
    assert res_bad_heading.status_code == 400
    print(f"  ✓ Rejected heading=380.0 with 400 Bad Request: '{res_bad_heading.json().get('detail')}'")

    bad_timestamp = {"timestamp": "not-a-timestamp-2026"}
    with open(WRECK_SWATH, "rb") as f:
        res_bad_ts = client.post(
            "/api/sonar/detect-hybrid",
            files={"file": ("held_out_test_swath_wreck.png", f, "image/png")},
            data={"metadata": json.dumps(bad_timestamp)}
        )
    assert res_bad_ts.status_code == 400
    print(f"  ✓ Rejected invalid timestamp with 400 Bad Request: '{res_bad_ts.json().get('detail')}'")

    # ── TEST E: Existing image-only inference (Backward Compatibility) ─
    print("\n[Test E] Testing existing image-only inference (backward compatibility)...")
    with open(WRECK_SWATH, "rb") as f:
        res_e = client.post(
            "/api/sonar/detect-hybrid",
            files={"file": ("held_out_test_swath_wreck.png", f, "image/png")}
        )
    assert res_e.status_code == 200
    data_e = res_e.json()
    assert data_e.get("status") == "success"
    assert data_e.get("total_detections") >= 1
    assert data_e.get("geolocation", {}).get("status") == "UNAVAILABLE"
    print("  ✓ Image-only upload without metadata form-field succeeded with 200 OK.")

    # ── TEST F: Positive W.H. Gilbert Detection Verification ──────────
    print("\n[Test F] Testing positive W.H. Gilbert detection performance...")
    assert data_e.get("total_detections") >= 1
    prim_f = data_e.get("primary_detection", {})
    assert prim_f.get("object_type") == "Ship Debris"
    assert prim_f.get("confidence") >= 0.05
    print(f"  ✓ W.H. Gilbert wreck targets retained: {data_e.get('total_detections')} target(s), top confidence {prim_f.get('confidence_percent')}%.")

    # ── TEST G: Clean Seabed Swath Verification (Zero Detections) ──────
    print("\n[Test G] Testing Clean Seabed swath (Zero False Alarms)...")
    with open(CLEAN_SWATH, "rb") as f:
        res_g = client.post(
            "/api/sonar/detect-hybrid",
            files={"file": ("step26_test_swath_01.png", f, "image/png")}
        )
    assert res_g.status_code == 200
    data_g = res_g.json()
    assert data_g.get("total_detections") == 0, f"Expected 0 detections on clean swath, got {data_g.get('total_detections')}"
    assert data_g.get("is_clean_background") is True
    assert data_g.get("primary_detection") is None
    print("  ✓ Clean seabed remains exactly 0 detections (clean background = True).")

    # ── TEST H: Export Endpoints with Metadata ────────────────────────
    print("\n[Test H] Testing JSON and CSV export endpoints with verified metadata...")
    scan_id_a = data_a.get("scan_id")
    
    # JSON Export
    json_res = client.get(f"/api/sonar/export/json/{scan_id_a}")
    assert json_res.status_code == 200
    json_data = json_res.json()
    assert json_data.get("geolocation", {}).get("status") == "VERIFIED"
    assert json_data.get("geolocation", {}).get("latitude") == -20.0
    assert json_data.get("sonar_metadata", {}).get("depth") == 42.5
    assert json_data.get("sonar_metadata", {}).get("ping_id") == "PING_000123"
    print("  ✓ JSON export includes verified geolocation and sonar_metadata.")

    # CSV Export
    csv_res = client.get(f"/api/sonar/export/csv/{scan_id_a}")
    assert csv_res.status_code == 200
    csv_str = csv_res.text
    assert "depth,heading,timestamp,ping_id" in csv_str
    assert "-20.0,80.0,VERIFIED,42.5,127.4,2026-09-14T10:30:00Z,PING_000123" in csv_str
    print("  ✓ CSV export includes verified depth, heading, timestamp, and ping_id fields.")

    # Future CSV Parser unit check
    print("\n[Test I] Testing future-ready CSV metadata parser...")
    test_csv_record = "latitude,longitude,depth,heading,timestamp,ping_id\n-15.5,75.2,60.0,180.0,2026-09-14T12:00:00Z,PING_999"
    meta_from_csv, csv_err = parse_metadata_csv(test_csv_record)
    assert csv_err is None, f"CSV parsing error: {csv_err}"
    assert meta_from_csv.latitude == -15.5
    assert meta_from_csv.depth == 60.0
    assert meta_from_csv.ping_id == "PING_999"
    print("  ✓ Future-ready CSV metadata parser parsed successfully.")

    print("\n=======================================================")
    print("ALL PHASE 3 SONAR METADATA PIPELINE TESTS PASSED (100%)")
    print("=======================================================\n")


if __name__ == "__main__":
    run_phase3_metadata_tests()
