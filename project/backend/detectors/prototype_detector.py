"""
detectors/prototype_detector.py
================================
Prototype detector backend.

This module wraps the existing deterministic scenario engine in ai_service.py
(PROTOTYPE_SCENARIOS + _resolve_scenario_key) and adapts its output into the
RawDetection contract.

Design decisions
----------------
1.  This module does NOT duplicate PROTOTYPE_SCENARIOS values.
    It imports and calls the existing _resolve_scenario_key() function and
    PROTOTYPE_SCENARIOS dict directly.  A single source of truth is maintained.

2.  Acoustic metrics (backscatter_intensity_db, entropy_score,
    acoustic_shadow_len_m) ARE populated here from PROTOTYPE_SCENARIOS.
    This is correct and expected for prototype mode — these are curated
    domain-realistic constants chosen to represent each scenario.
    They must NOT be used when YOLO/ONNX is active (see YoloDetector).

3.  detect() always returns exactly one RawDetection (the prototype engine
    is deterministic and always resolves to one scenario).

4.  The existing _resolve_scenario_key() function and PROTOTYPE_SCENARIOS
    are not modified in any way.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ai_service import OBJECT_PROFILES, PROTOTYPE_SCENARIOS, _resolve_scenario_key
from detectors.base import BaseDetector, RawDetection


class PrototypeDetector(BaseDetector):
    """
    Wraps the existing deterministic prototype scenario engine.

    The scenario resolution priority chain is unchanged:
      1. preset_type (explicit API override)
      2. filename keyword matching
      3. scan_code prefix lookup
      4. default: "Unknown Anomaly"

    Returns exactly one RawDetection populated from PROTOTYPE_SCENARIOS.
    The acoustic metrics (backscatter_intensity_db, entropy_score,
    acoustic_shadow_len_m) are populated from PROTOTYPE_SCENARIOS — this
    is appropriate for prototype mode only.
    """

    def detect(
        self,
        image_path: str,
        image_metadata: Dict[str, Any],
        confidence_threshold: float = 0.50,
        enabled_categories: Optional[List[str]] = None,
    ) -> List[RawDetection]:
        """
        Resolves a prototype scenario and returns it as a RawDetection.

        Parameters
        ----------
        image_path : str
            Not used by the prototype engine (it uses filename/scan_code).
        image_metadata : dict
            Must contain 'original_filename' and 'scan_code'.
            May contain 'latitude', 'longitude', 'depth_m'.
        confidence_threshold : float
            Not applied in prototype mode — the scenario confidence is fixed.
        enabled_categories : list[str] | None
            If the resolved scenario key is not in this list, falls back to
            "Unknown Anomaly" (matching the existing engine behaviour).

        Returns
        -------
        List[RawDetection]
            Always exactly one element (prototype is deterministic).
        """
        original_filename: str = image_metadata.get("original_filename", "")
        scan_code: str = image_metadata.get("scan_code", "")

        # Delegate to the existing, unmodified scenario resolution function.
        # preset_type is not available as a direct parameter here — the caller
        # (ai_service.analyze_sonar_image) applies it via the DETECTION_MODE
        # branch; in prototype mode the function is called with the full params.
        # For the scaffold the prototype_detector receives no preset_type.
        scenario_key: str = _resolve_scenario_key(
            preset_type=image_metadata.get("preset_type"),
            original_filename=original_filename,
            scan_code=scan_code,
        )

        # Respect enabled_categories filter — same logic as the existing engine.
        supported: List[str] = list(OBJECT_PROFILES.keys())
        allowed: List[str] = enabled_categories if enabled_categories else supported
        if scenario_key not in allowed:
            scenario_key = "Unknown Anomaly"

        # Load fixed scenario values — no modification of PROTOTYPE_SCENARIOS.
        scenario: Dict[str, Any] = PROTOTYPE_SCENARIOS[scenario_key]

        # GIS fields: caller-supplied metadata takes priority over scenario defaults,
        # preserving the same precedence as the existing engine (ai_service.py line 445).
        depth_m = image_metadata.get("depth_m") or scenario["depth_m"]
        latitude = image_metadata.get("latitude") or scenario["latitude"]
        longitude = image_metadata.get("longitude") or scenario["longitude"]

        # Acoustic metrics: populated from PROTOTYPE_SCENARIOS in prototype mode.
        # This is correct for prototype mode only. Do NOT copy this pattern to
        # YoloDetector — acoustic metrics must be None there.
        bbox = scenario["bbox"]

        is_unknown = scenario_key == "Unknown Anomaly"

        return [
            RawDetection(
                object_type=scenario_key,
                confidence=scenario["confidence"],
                bbox_x=bbox["x"],
                bbox_y=bbox["y"],
                bbox_width=bbox["w"],
                bbox_height=bbox["h"],
                is_low_confidence_candidate=False,  # prototype never triggers this flag
                backscatter_intensity_db=scenario["backscatter_intensity_db"],
                entropy_score=scenario["entropy_score"],
                acoustic_shadow_len_m=scenario["acoustic_shadow_len_m"],
                width_m=scenario["width_m"],
                length_m=scenario["length_m"],
                depth_m=depth_m,
                latitude=round(float(latitude), 5),
                longitude=round(float(longitude), 5),
            )
        ]
