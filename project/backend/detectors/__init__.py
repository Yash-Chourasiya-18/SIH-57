"""
detectors/__init__.py
=====================
Detector package initialisation.

Exports the public surface of the detectors package.
Only BaseDetector, RawDetection, and DetectorError need to be visible
to external callers; concrete detector classes are imported lazily inside
detector_config.py to avoid loading heavy dependencies at import time.
"""

from detectors.base import BaseDetector, DetectorError, RawDetection

__all__ = ["BaseDetector", "DetectorError", "RawDetection"]
