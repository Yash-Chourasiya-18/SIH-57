"""
detectors/base.py
=================
Abstract base classes and the shared data contract for all MarineEye
detector backends.

The RawDetection dataclass is the ONLY object that flows between a detector
backend and the existing MarineEye risk/GIS/report pipeline. Both
PrototypeDetector and YoloDetector must produce List[RawDetection].

NOTE on acoustic metrics
------------------------
backscatter_intensity_db, entropy_score, and acoustic_shadow_len_m are
Optional[float]. In prototype mode they are populated from PROTOTYPE_SCENARIOS.
In YOLO/ONNX mode they are set to None — a YOLO object-detection model does not
produce acoustic measurements. They must NEVER be back-filled from
PROTOTYPE_SCENARIOS when YOLO is active. A future Acoustic Analysis Module
will compute these from the raw sonar image pixel data.

NOTE on zero detections
-----------------------
An empty return list from detect() means "no object was detected above the
inference confidence gate". Callers MUST NOT convert an empty list into an
Unknown Anomaly detection. The two conditions are semantically distinct.

NOTE on the low-confidence unknown candidate mechanism
------------------------------------------------------
The flag is_low_confidence_candidate is set when a retained detection's
confidence is below YOLO_LOW_CONF_CANDIDATE_THRESHOLD. This is a heuristic
operational flag that routes uncertain detections to human review.
It is NOT a scientifically validated Out-of-Distribution detector.
Validated OOD detection requires feature-space distance metrics
(e.g. Mahalanobis distance, energy-based OOD scoring, ODIN).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class RawDetection:
    """
    Normalised detection output contract.

    Every detector backend must produce a list of RawDetection objects.
    The MarineEye adapter in ai_service.py consumes this list and feeds
    each entry into the existing calculate_risk_score() and response-dict
    construction pipeline — both of which remain completely unchanged.

    Fields
    ------
    object_type : str
        Must be a key in OBJECT_PROFILES (ai_service.py).
        Validated by the adapter before calling calculate_risk_score().
        Defaults to "Unknown Anomaly" if the class name is unrecognised.

    confidence : float
        Classifier confidence, range [0.0, 1.0].
        Clamped to this range by the adapter before use.
        Stored and displayed as 0.0-1.0; frontend multiplies x100 for %.

    bbox_x, bbox_y : float
        Top-left corner of the bounding box, normalised to [0, 1].
        Convention: (0, 0) is the top-left pixel of the image.
        YOLO xywhn conversion: bbox_x = cx - w/2, bbox_y = cy - h/2.

    bbox_width, bbox_height : float
        Bounding box dimensions, normalised to [0, 1].

    is_low_confidence_candidate : bool
        True when the detector's confidence is below
        YOLO_LOW_CONF_CANDIDATE_THRESHOLD. When True, object_type is set
        to "Unknown Anomaly" and the detection is flagged for human review.
        This is a heuristic flag, NOT a validated OOD detection.

    backscatter_intensity_db : Optional[float]
        Mean acoustic backscatter of the target region in dB (typ. -30 to 0).
        Populated from PROTOTYPE_SCENARIOS in prototype mode.
        None in YOLO/ONNX mode — not produced by object detection models.

    entropy_score : Optional[float]
        Shannon texture entropy of the target patch, range [0.0, 1.0].
        Populated from PROTOTYPE_SCENARIOS in prototype mode.
        None in YOLO/ONNX mode.

    acoustic_shadow_len_m : Optional[float]
        Estimated acoustic shadow length in metres.
        Populated from PROTOTYPE_SCENARIOS in prototype mode.
        None in YOLO/ONNX mode.
        IMPORTANT: AcousticEvidencePanel.tsx and DetectionResultsPage.tsx
        must null-guard this field before YOLO deployment (Sprint 2).

    width_m, length_m : Optional[float]
        Physical extent in metres, estimated from bbox + scan slant-range.
        None until the geometry estimation module is implemented.

    depth_m, latitude, longitude : Optional[float]
        GIS fields — populated from scan metadata, not from the detector.
    """

    # Core detection fields (required from all backends)
    object_type: str
    confidence: float  # 0.0 - 1.0

    # Bounding box (normalised, top-left convention)
    bbox_x: float       # top-left x in [0, 1]
    bbox_y: float       # top-left y in [0, 1]
    bbox_width: float   # width     in [0, 1]
    bbox_height: float  # height    in [0, 1]

    # Low-confidence unknown candidate flag (heuristic, NOT validated OOD)
    is_low_confidence_candidate: bool = False

    # Acoustic metrics (None in YOLO/ONNX mode — not produced by the detector)
    backscatter_intensity_db: Optional[float] = None
    entropy_score: Optional[float] = None
    acoustic_shadow_len_m: Optional[float] = None

    # Physical dimensions (estimated from bbox + scan metadata)
    width_m: Optional[float] = None
    length_m: Optional[float] = None

    # GIS fields (from scan metadata, not from the detector)
    depth_m: Optional[float] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None


class DetectorError(Exception):
    """
    Raised when a detector backend cannot be initialised or run inference.

    Callers MUST propagate this error in production.
    Silent fallback to prototype mode is PROHIBITED when
    DETECTION_MODE=yolo or DETECTION_MODE=onnx.

    Attributes
    ----------
    reason : str
        Human-readable explanation logged at ERROR level.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"DetectorError: {reason}")


class BaseDetector(ABC):
    """
    Abstract base class for all MarineEye detector backends.

    Concrete subclasses
    -------------------
    PrototypeDetector  -- delegates to the existing deterministic scenario engine.
    YoloDetector       -- YOLO/ONNX inference (Sprint 3).

    Contract
    --------
    detect() returns a (possibly empty) list of RawDetection objects.

    An EMPTY list means: no object was detected above the inference confidence
    gate. Callers must NOT convert an empty list to an Unknown Anomaly detection.

    detect() must raise DetectorError if inference cannot proceed (e.g. model
    file missing, corrupt weights, I/O error). It must NOT return an empty list
    to mask an error condition.
    """

    @abstractmethod
    def detect(
        self,
        image_path: str,
        image_metadata: Dict[str, Any],
        confidence_threshold: float = 0.50,
        enabled_categories: Optional[List[str]] = None,
    ) -> List[RawDetection]:
        """
        Run detection on a single sonar image.

        Parameters
        ----------
        image_path : str
            Absolute path to the sonar image on disk.
            Used by YOLO/ONNX backends. The prototype backend uses
            image_metadata (original_filename, scan_code) instead.

        image_metadata : dict
            Scan record fields: original_filename, scan_code, frequency_khz,
            altitude_m, slant_range_m, latitude, longitude, depth_m, file_path.

        confidence_threshold : float
            Passed from the API caller.
            Prototype: not used (scenario is always produced).
            YOLO: used as YOLO_LOW_CONF_CANDIDATE_THRESHOLD (Threshold B).

        enabled_categories : list[str] | None
            Allowlist of MarineEye class names. None means all enabled.

        Returns
        -------
        List[RawDetection]
            Possibly empty. Empty == no object detected, not an error.

        Raises
        ------
        DetectorError
            If the backend cannot run inference.
            Must NOT be swallowed by the caller in production.
        """
        ...
