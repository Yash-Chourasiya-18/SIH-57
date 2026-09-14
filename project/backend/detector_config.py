"""
detector_config.py
==================
Detector factory module.

Reads the DETECTION_MODE environment variable and returns the appropriate
BaseDetector implementation.

DETECTION_MODE values
---------------------
prototype (default)
    Returns PrototypeDetector — delegates to the existing deterministic
    scenario engine in ai_service.py. No model file required.

yolo
    Returns YoloDetector in PyTorch (.pt) mode.
    Requires YOLO_MODEL_PATH to point to a valid weights file.
    Raises DetectorError immediately if the file is missing or invalid.
    NOT IMPLEMENTED YET — raises DetectorError with a clear message (Sprint 3).

onnx
    Returns YoloDetector in ONNX Runtime mode.
    Requires ONNX_MODEL_PATH to point to a valid ONNX file.
    Raises DetectorError immediately if the file is missing or invalid.
    NOT IMPLEMENTED YET — raises DetectorError with a clear message (Sprint 3).

IMPORTANT — no silent fallback
-------------------------------
If DETECTION_MODE=yolo or onnx and the model cannot be loaded, this module
raises DetectorError. It does NOT fall back to PrototypeDetector.

Silent fallback is prohibited because it would cause the UI
to display YOLO-branded detections that are actually prototype data, which
is a data integrity and operator safety violation.
"""

from __future__ import annotations

import logging
import os

from detectors.base import BaseDetector, DetectorError

logger = logging.getLogger("marineeye.detector_config")


def get_detector() -> BaseDetector:
    """
    Factory function: returns the configured detector backend.

    Reads DETECTION_MODE from environment (default: "prototype").

    Returns
    -------
    BaseDetector
        Configured and ready-to-use detector instance.

    Raises
    ------
    DetectorError
        If DETECTION_MODE=yolo/onnx and the model cannot be loaded.
        NOT raised in prototype mode.
    """
    mode: str = os.getenv("DETECTION_MODE", "prototype").strip().lower()

    if mode == "prototype":
        from detectors.prototype_detector import PrototypeDetector
        logger.info("MarineEye detector: prototype mode (deterministic scenario engine)")
        return PrototypeDetector()

    elif mode == "yolo":
        from detectors.yolo_detector import YoloDetector
        logger.info("MarineEye detector: YOLO mode (PyTorch .pt backend)")
        return YoloDetector(is_onnx=False)

    elif mode == "onnx":
        logger.error(
            "DETECTION_MODE=onnx selected but ONNX runtime mode is not yet implemented."
        )
        raise DetectorError(
            "DETECTION_MODE=onnx is not implemented. ONNX model runtime integration is pending."
        )

    else:
        logger.error(
            "Unrecognised DETECTION_MODE=%r. "
            "Valid values: prototype, yolo, onnx. "
            "Defaulting to prototype mode.",
            mode,
        )
        from detectors.prototype_detector import PrototypeDetector
        return PrototypeDetector()
