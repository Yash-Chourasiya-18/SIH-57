"""
detectors/yolo_detector.py
==========================
YOLO sonar object detection backend for MarineEye.

Implements the BaseDetector interface for real YOLO / ONNX model inference on
side-scan sonar (SSS) imagery.

Key Architectural Guarantees
-----------------------------
1. Strict Interface Conformance:
   Subclasses BaseDetector and returns List[RawDetection].
2. Fail-Fast on Missing Weights:
   If the configured model weights file does not exist on disk, raises
   DetectorError immediately during initialisation. No silent fallback to
   prototype mode.
3. Two-Threshold Decision Logic:
   - Threshold A (Inference Confidence Gate): Discards raw candidates below
     the detector's operational floor.
   - Threshold B (Low-Confidence Unknown Candidate Gate): Retained candidates
     with confidence below this threshold are flagged with
     is_low_confidence_candidate=True and object_type="Unknown Anomaly" for
     human operator review.
4. Scientific Integrity:
   Acoustic metrics (backscatter_intensity_db, entropy_score, acoustic_shadow_len_m)
   are explicitly set to None. They are NEVER backfilled from PROTOTYPE_SCENARIOS.
5. Zero Detections Contract:
   An empty detections list ([]) indicates that no targets exceeded the
   confidence threshold, which downstream routes present as a clear no-detection
   state rather than an anomaly.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from detectors.base import BaseDetector, DetectorError, RawDetection

logger = logging.getLogger("marineeye.detectors.yolo")

# Default class mapping from YOLO numeric class indices to MarineEye ontology (classes 0-4 only)
DEFAULT_CLASS_MAPPING: Dict[int, str] = {
    0: "Fishing Net",
    1: "Metal Debris",
    2: "Plastic Debris",
    3: "Ship Debris",
    4: "Rock / Natural Object",
}


class YoloDetector(BaseDetector):
    """
    YOLO / ONNX sonar object detector implementing BaseDetector.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        is_onnx: bool = False,
        class_mapping: Optional[Dict[int, str]] = None,
        inference_conf_threshold: float = 0.25,
        low_conf_candidate_threshold: float = 0.50,
    ) -> None:
        """
        Initialise the YOLO detector backend.

        Parameters
        ----------
        model_path : str, optional
            Path to the .pt or .onnx model weights.
            If None, resolves from YOLO_MODEL_PATH or ONNX_MODEL_PATH env vars.
        is_onnx : bool
            True if running under ONNX runtime, False for PyTorch (.pt).
        class_mapping : dict[int, str], optional
            Mapping from model class indices to MarineEye standard categories.
        inference_conf_threshold : float
            Threshold A: Minimal confidence to retain a candidate bounding box.
        low_conf_candidate_threshold : float
            Threshold B: Detections below this score are flagged as
            low-confidence unknown candidates.
        """
        self.is_onnx = is_onnx
        env_key = "ONNX_MODEL_PATH" if is_onnx else "YOLO_MODEL_PATH"
        default_path = os.getenv(env_key, "models/yolov8_marineeye.onnx" if is_onnx else "models/yolov8_marineeye.pt")
        self.model_path = os.path.abspath(model_path or default_path)

        # Threshold A: Inference gate (operational minimum)
        self.inference_conf_threshold = float(
            os.getenv("YOLO_INFERENCE_CONF_THRESHOLD", str(inference_conf_threshold))
        )

        # Threshold B: Candidate flagging threshold
        self.low_conf_candidate_threshold = float(
            os.getenv("YOLO_LOW_CONF_CANDIDATE_THRESHOLD", str(low_conf_candidate_threshold))
        )

        self.class_mapping = class_mapping or DEFAULT_CLASS_MAPPING
        self.model = None

        # Verify weights exist on disk — fail loudly if missing
        if not os.path.isfile(self.model_path):
            raise DetectorError(
                f"Model weights file not found at '{self.model_path}'. "
                f"Ensure weights are deployed or configure {env_key} correctly. "
                "Automatic fallback to prototype mode is strictly prohibited."
            )

        self._load_model()

    def _load_model(self) -> None:
        """Loads weights using either Ultralytics YOLO or ONNX Runtime."""
        try:
            if self.is_onnx:
                import onnxruntime as ort  # type: ignore
                logger.info("Loading ONNX model from %s", self.model_path)
                self.model = ort.InferenceSession(self.model_path)
            else:
                from ultralytics import YOLO  # type: ignore
                logger.info("Loading YOLO PyTorch model from %s", self.model_path)
                self.model = YOLO(self.model_path)
        except Exception as exc:
            raise DetectorError(
                f"Failed to load model from '{self.model_path}': {exc}"
            ) from exc

    def detect(
        self,
        image_path: str,
        image_metadata: Dict[str, Any],
        confidence_threshold: Optional[float] = None,
        enabled_categories: Optional[List[str]] = None,
    ) -> List[RawDetection]:
        """
        Run YOLO detection on a sonar image and map results to List[RawDetection].

        Parameters
        ----------
        image_path : str
            Path to the sonar image file on disk.
        image_metadata : dict
            Scan metadata containing geolocation, depth, frequency, slant range.
        confidence_threshold : float, optional
            Dynamically overrides Threshold B if YOLO_LOW_CONF_CANDIDATE_THRESHOLD
            is not explicitly configured in the environment.
        enabled_categories : list[str], optional
            Allowlist of class names. Detections outside this list are discarded
            or converted to Unknown Anomaly.
        """
        if not image_path or not os.path.isfile(image_path):
            raise DetectorError(f"Input image file not found: '{image_path}'")

        if self.model is None:
            raise DetectorError("Inference attempted with uninitialised model.")

        # Ensure YOLO_LOW_CONF_CANDIDATE_THRESHOLD environment configuration is
        # actually respected instead of being unintentionally overridden by detect() defaults
        if "YOLO_LOW_CONF_CANDIDATE_THRESHOLD" in os.environ:
            effective_low_conf_threshold = self.low_conf_candidate_threshold
        elif confidence_threshold is not None:
            effective_low_conf_threshold = confidence_threshold
        else:
            effective_low_conf_threshold = self.low_conf_candidate_threshold

        raw_boxes = self._run_inference(image_path)
        detections: List[RawDetection] = []

        # Telemetry extracted strictly from image_metadata — no hardcoded prototype defaults
        depth_m = image_metadata.get("depth_m")
        latitude = image_metadata.get("latitude")
        longitude = image_metadata.get("longitude")

        for box in raw_boxes:
            conf = float(box["confidence"])

            # Threshold A: Discard raw boxes below inference confidence gate
            if conf < self.inference_conf_threshold:
                continue

            class_id = int(box["class_id"])
            if class_id not in self.class_mapping:
                raise DetectorError(
                    f"Unsupported class ID {class_id} encountered from YOLO model. "
                    f"Expected approved class IDs 0-4: {list(self.class_mapping.keys())}."
                )
            detected_label = self.class_mapping[class_id]

            # Check category filter
            if enabled_categories and detected_label not in enabled_categories:
                detected_label = "Unknown Anomaly"

            # Threshold B: Flag low-confidence unknown candidate (heuristic review flag)
            is_low_conf = conf < effective_low_conf_threshold
            if is_low_conf:
                detected_label = "Unknown Anomaly"

            # YOLO bounding box normalisation: convert [cx, cy, w, h] to top-left [x, y, w, h]
            cx = float(box["cx"])
            cy = float(box["cy"])
            w = float(box["w"])
            h = float(box["h"])

            bbox_x = max(0.0, min(1.0, cx - (w / 2.0)))
            bbox_y = max(0.0, min(1.0, cy - (h / 2.0)))
            bbox_w = max(0.0, min(1.0 - bbox_x, w))
            bbox_h = max(0.0, min(1.0 - bbox_y, h))

            # Acoustic metrics and physical dimensions are strictly None in YOLO mode
            # (without a validated sonar calibration/geometry model, return None)
            detections.append(
                RawDetection(
                    object_type=detected_label,
                    confidence=round(conf, 4),
                    bbox_x=round(bbox_x, 4),
                    bbox_y=round(bbox_y, 4),
                    bbox_width=round(bbox_w, 4),
                    bbox_height=round(bbox_h, 4),
                    is_low_confidence_candidate=is_low_conf,
                    backscatter_intensity_db=None,
                    entropy_score=None,
                    acoustic_shadow_len_m=None,
                    width_m=None,
                    length_m=None,
                    depth_m=float(depth_m) if depth_m is not None else None,
                    latitude=round(float(latitude), 5) if latitude is not None else None,
                    longitude=round(float(longitude), 5) if longitude is not None else None,
                )
            )

        return detections

    def _run_inference(self, image_path: str) -> List[Dict[str, float]]:
        """
        Executes model inference and extracts normalized bounding boxes.
        Returns list of dicts: {'cx': float, 'cy': float, 'w': float, 'h': float, 'confidence': float, 'class_id': int}
        """
        results_list: List[Dict[str, float]] = []

        if self.is_onnx:
            # Fail fast on ONNX inference execution — no silent empty lists
            raise DetectorError(
                "ONNX runtime inference session is not yet implemented for YoloDetector. "
                "Use PyTorch mode (DETECTION_MODE=yolo) or provide ONNX tensor decoding."
            )
        else:
            # Ultralytics YOLO PyTorch inference
            results = self.model(image_path, verbose=False)
            for r in results:
                if not hasattr(r, "boxes") or r.boxes is None:
                    continue
                boxes = r.boxes
                for i in range(len(boxes)):
                    xywhn = boxes.xywhn[i].tolist()
                    conf = float(boxes.conf[i].item())
                    cls_id = int(boxes.cls[i].item())
                    results_list.append({
                        "cx": xywhn[0],
                        "cy": xywhn[1],
                        "w": xywhn[2],
                        "h": xywhn[3],
                        "confidence": conf,
                        "class_id": cls_id,
                    })

        return results_list


# Alias to satisfy both naming conventions
YOLODetector = YoloDetector
