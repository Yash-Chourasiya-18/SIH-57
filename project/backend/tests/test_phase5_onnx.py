"""
MarineEye — Phase 5: ONNX Edge Inference Validation Test Suite
Tests:
A. ONNX file exists.
B. ONNX model can be loaded successfully.
C. ONNX graph is valid.
D. Input shape is correct.
E. ONNX inference executes successfully on a real held-out sonar image.
F. ONNX produces valid detection output.
G. Bounding boxes remain inside image boundaries.
H. Class output remains Ship Debris.
I. Confidence values are valid.
J. Clean Seabed image still produces the expected clean result.
K. PT vs ONNX consistency comparison.
L. Original marineeye_yolo.pt preservation.
"""

import os
import sys
from pathlib import Path
import numpy as np

# Ensure backend directory is in path
BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import onnx
import onnxruntime as ort
from ultralytics import YOLO

ONNX_MODEL_PATH = BACKEND_DIR / "models" / "marineeye_yolo.onnx"
ORIGINAL_PT_PATH = BACKEND_DIR / "models" / "marineeye_yolo.pt"
FROZEN_PT_PATH = REPO_ROOT / "project" / "training" / "runs" / "marineeye_yolov8n_acoustic" / "weights" / "best.pt"

TEST_IMAGES_DIR = REPO_ROOT / "dataset" / "raw" / "AI4Shipwrecks" / "yolo" / "images" / "test"
WRECK_IMAGE_PATH = TEST_IMAGES_DIR / "WH_Gilbert_01.png"
CLEAN_IMAGE_PATH = TEST_IMAGES_DIR / "Artificial_Reef_01.png"


def test_onnx_pipeline():
    print("=" * 66)
    print("MARINEEYE — PHASE 5: ONNX EDGE INFERENCE VALIDATION")
    print("=" * 66)

    # --- Test A: ONNX file exists ---
    print("\n[Test A] Verifying ONNX file existence...")
    assert ONNX_MODEL_PATH.exists(), f"ONNX file not found at {ONNX_MODEL_PATH}"
    onnx_size_bytes = os.path.getsize(ONNX_MODEL_PATH)
    print(f"  ✓ ONNX file exists: {ONNX_MODEL_PATH.name} ({onnx_size_bytes / (1024*1024):.2f} MB)")

    # --- Test B: ONNX model can be loaded successfully ---
    print("\n[Test B] Loading ONNX model...")
    model_proto = onnx.load(str(ONNX_MODEL_PATH))
    assert model_proto is not None, "Failed to load ONNX model proto"
    print(f"  ✓ Model loaded successfully with IR version {model_proto.ir_version}, opset {model_proto.opset_import[0].version}")

    # --- Test C: ONNX graph is valid ---
    print("\n[Test C] Checking ONNX graph validity...")
    onnx.checker.check_model(model_proto)
    print("  ✓ ONNX graph verification passed (onnx.checker.check_model)")

    # --- Test D: Input shape is correct ---
    print("\n[Test D] Verifying ONNX session inputs and input shape...")
    session = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    assert len(inputs) >= 1, "ONNX model has no inputs"
    input_tensor = inputs[0]
    shape = input_tensor.shape
    print(f"  ✓ Input name: '{input_tensor.name}', shape: {shape}, type: {input_tensor.type}")
    assert shape[1] == 3, f"Expected 3 color channels, got {shape[1]}"
    assert shape[2] == 1024 and shape[3] == 1024, f"Expected 1024x1024 input shape, got {shape[2]}x{shape[3]}"

    # --- Test E: ONNX inference executes successfully on real held-out sonar image ---
    print("\n[Test E] Running ONNX inference on real held-out sonar image (W.H. Gilbert)...")
    assert WRECK_IMAGE_PATH.exists(), f"Held-out test image missing: {WRECK_IMAGE_PATH}"
    onnx_yolo = YOLO(str(ONNX_MODEL_PATH), task="detect")
    wreck_result = onnx_yolo.predict(str(WRECK_IMAGE_PATH), imgsz=1024, conf=0.05, verbose=False)[0]
    print(f"  ✓ ONNX inference executed successfully: found {len(wreck_result.boxes)} candidate detections")

    # --- Test F: ONNX produces valid detection output ---
    print("\n[Test F] Verifying ONNX detection outputs...")
    assert len(wreck_result.boxes) > 0, "Expected at least 1 detection on wreck swath with conf>=0.05"
    top_box = wreck_result.boxes[0]
    print(f"  ✓ Top detection: conf={float(top_box.conf[0]):.4f}, xyxy={[round(float(v), 1) for v in top_box.xyxy[0]]}")

    # --- Test G: Bounding boxes remain inside image boundaries ---
    print("\n[Test G] Verifying bounding boxes remain inside image boundaries...")
    img_h, img_w = wreck_result.orig_shape
    for idx, box in enumerate(wreck_result.boxes):
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        assert x1 >= 0 and y1 >= 0, f"Box {idx} negative coordinates: [{x1}, {y1}]"
        assert x2 <= img_w + 1.0 and y2 <= img_h + 1.0, f"Box {idx} coordinates exceed image bounds ({img_w}x{img_h}): [{x2}, {y2}]"
        assert x2 > x1 and y2 > y1, f"Box {idx} invalid geometry: width={x2-x1}, height={y2-y1}"
    print(f"  ✓ All {len(wreck_result.boxes)} bounding boxes strictly within image bounds [0, 0, {img_w}, {img_h}]")

    # --- Test H: Class output remains Ship Debris ---
    print("\n[Test H] Verifying class output remains 'Ship Debris'...")
    for idx, box in enumerate(wreck_result.boxes):
        cls_id = int(box.cls[0])
        cls_name = onnx_yolo.names.get(cls_id, f"Unknown_{cls_id}")
        assert cls_name in ["Ship Debris", "ship_debris"], f"Unexpected class name: {cls_name}"
    print(f"  ✓ Target class confirmed: '{onnx_yolo.names[0]}'")

    # --- Test I: Confidence values are valid ---
    print("\n[Test I] Verifying confidence values are in valid probability range [0.0, 1.0]...")
    for idx, box in enumerate(wreck_result.boxes):
        conf = float(box.conf[0])
        assert 0.0 <= conf <= 1.0, f"Box {idx} has out-of-range confidence: {conf}"
        assert conf >= 0.05, f"Box {idx} is below the 0.05 threshold: {conf}"
    print(f"  ✓ Confidences verified: min={float(wreck_result.boxes.conf.min()):.4f}, max={float(wreck_result.boxes.conf.max()):.4f}")

    # --- Test J: Clean Seabed image produces clean result ---
    print("\n[Test J] Verifying Clean Seabed produces 0 false detections...")
    assert CLEAN_IMAGE_PATH.exists(), f"Clean test image missing: {CLEAN_IMAGE_PATH}"
    clean_result = onnx_yolo.predict(str(CLEAN_IMAGE_PATH), imgsz=1024, conf=0.05, verbose=False)[0]
    assert len(clean_result.boxes) == 0, f"Clean seabed expected 0 detections, got {len(clean_result.boxes)}"
    print("  ✓ Clean Seabed verified: 0 detections (clean background preserved)")

    # --- Test K: PT vs ONNX Consistency ---
    print("\n[Test K] Comparing PT vs ONNX consistency on held-out images...")
    assert FROZEN_PT_PATH.exists(), f"PyTorch frozen weights missing: {FROZEN_PT_PATH}"
    pt_yolo = YOLO(str(FROZEN_PT_PATH))
    pt_wreck = pt_yolo.predict(str(WRECK_IMAGE_PATH), imgsz=1024, conf=0.05, verbose=False)[0]
    pt_clean = pt_yolo.predict(str(CLEAN_IMAGE_PATH), imgsz=1024, conf=0.05, verbose=False)[0]

    # Clean background consistency:
    assert len(pt_clean.boxes) == len(clean_result.boxes) == 0, "Clean background mismatch between PT and ONNX"
    # Target detection consistency: both must detect targets
    assert len(pt_wreck.boxes) > 0 and len(wreck_result.boxes) > 0, "Both runtimes must detect wreck targets"
    pt_top_conf = float(pt_wreck.boxes[0].conf[0])
    onnx_top_conf = float(wreck_result.boxes[0].conf[0])
    conf_diff = abs(pt_top_conf - onnx_top_conf)
    print(f"  ✓ PT top conf: {pt_top_conf:.4f} | ONNX top conf: {onnx_top_conf:.4f} (diff: {conf_diff:.4f})")
    assert conf_diff < 0.05, f"Top confidence difference too large: {conf_diff}"
    print("  ✓ PyTorch vs ONNX detection consistency confirmed within acceptable numerical tolerance")

    # --- Test L: Original marineeye_yolo.pt untouched ---
    print("\n[Test L] Verifying original marineeye_yolo.pt remains untouched...")
    assert ORIGINAL_PT_PATH.exists(), f"Original {ORIGINAL_PT_PATH} missing!"
    pt_size = os.path.getsize(ORIGINAL_PT_PATH)
    assert pt_size == 22584227, f"Original file size changed! Expected 22584227 bytes, got {pt_size}"
    print(f"  ✓ Original marineeye_yolo.pt preserved untouched ({pt_size} bytes)")

    print("\n" + "=" * 66)
    print("ALL PHASE 5 ONNX TESTS PASSED (100% SPECIFICATION COMPLIANCE)")
    print("=" * 66 + "\n")


if __name__ == "__main__":
    test_onnx_pipeline()
