import os
import math
from typing import List, Dict, Any, Optional

# ---------------------------------------------------------------------------
# Prototype simulation data — intended to be replaced by a trained sonar
# detection model (e.g., YOLO-v8 / SegFormer fine-tuned on SSS imagery)
# in production. All values below are curated domain-realistic constants
# chosen to demonstrate a representative output for each marine debris class.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Realistic Marine Object Knowledge Base & Risk Profiling
# (unchanged from original — used by calculate_risk_score)
# ---------------------------------------------------------------------------
OBJECT_PROFILES = {
    "Fishing Net": {
        "hazard_type": "Ghost Fishing Gear / Entanglement Hazard",
        "base_risk": 82,
        "risk_level": "HIGH",
        "description": "Discarded synthetic monofilament netting draped over benthic structure.",
        "environmental_impact": "High lethal entanglement risk for marine fauna, cetaceans, and sea turtles.",
        "navigation_threat": "Propeller fouling danger for surface vessels and submersibles.",
        "acoustic_signature": "Diffuse high-entropy backscatter with trailing acoustic shadow.",
        "recommendation": "Priority diver/ROV recovery operation recommended to mitigate ghost fishing."
    },
    "Metal Debris": { 
        "hazard_type": "Anthropogenic Metallic Obstruction",
        "base_risk": 68,
        "risk_level": "MEDIUM",
        "description": "Dense metallic cargo/container remnant with sharp acoustic reflection.",
        "environmental_impact": "Localized heavy metal leaching and seabed abrasion over time.",
        "navigation_threat": "Sub-surface hull collision hazard at shallow depths.",
        "acoustic_signature": "Specular high-amplitude reflection with prominent, hard-edged shadow.",
        "recommendation": "Log coordinates into NAVAREA marine hazard database and monitor displacement."
    },
    "Plastic Debris": {
        "hazard_type": "Synthetic Polymer Cluster",
        "base_risk": 55,
        "risk_level": "MEDIUM",
        "description": "High-density polymer packaging and synthetic trash accumulating on substrate.",
        "environmental_impact": "Microplastic degradation vector impacting benthic filter-feeding organisms.",
        "navigation_threat": "Low navigation danger; high ecological bio-accumulation risk.",
        "acoustic_signature": "Low backscatter intensity with irregular porous dispersion.",
        "recommendation": "Include in coastal environmental remediation and cleanup cycle."
    },
    "Ship Debris": {
        "hazard_type": "Wreckage / Structural Hull Obstacle",
        "base_risk": 92,
        "risk_level": "CRITICAL",
        "description": "Large-scale sunken vessel section / structural keel fragment.",
        "environmental_impact": "Potential residual fuel containment or heavy chemical leaching risk.",
        "navigation_threat": "Critical navigation hazard for commercial deep-draft vessels.",
        "acoustic_signature": "High contrast linear structural boundaries with extensive acoustic shadow.",
        "recommendation": "ROV/diver ground-truth survey recommended. Coordinate with port authority if wreckage confirmed as navigation hazard."
    },
    "Rock / Natural Object": {
        "hazard_type": "Natural Seabed Geological Feature",
        "base_risk": 22,
        "risk_level": "LOW",
        "description": "Benthic rock formation, coral outcrop, or glacial erratic boulder.",
        "environmental_impact": "Benign natural marine habitat structure.",
        "navigation_threat": "Minimal navigation risk outside charted bathymetry channels.",
        "acoustic_signature": "Gradual texture variation matching local seabed geomorphology.",
        "recommendation": "No intervention required. Retain as reference benthic geological landmark."
    },
    "Unknown Anomaly": {
        "hazard_type": "Unclassified Acoustic Anomaly (Out-of-Distribution)",
        "base_risk": 76,
        "risk_level": "HIGH",
        "description": "Unidentified acoustic signature with low similarity to known marine object classes.",
        "environmental_impact": "Unassessed potential benthic hazard or unexploded ordnance.",
        "navigation_threat": "Uncertain threat profile requiring visual ground-truthing.",
        "acoustic_signature": "Anomalous backscatter intensity with atypical geometric shadow ratio.",
        "recommendation": "Manual Marine Inspection & ROV camera survey strongly recommended."
    }
}

# ---------------------------------------------------------------------------
# PROTOTYPE SCENARIO DATASET
# Prototype simulation data — intended to be replaced by a trained sonar
# detection model in production.
#
# Each entry represents a canonical fixed-output scenario for one object
# class. These values are domain-realistic and were chosen to remain
# internally consistent (e.g. acoustic_shadow_len_m ≈ length_m × 1.45).
#
# Fields:
#   confidence            — classifier confidence score (0.0–1.0)
#   width_m               — cross-track extent of target in metres
#   length_m              — along-track extent of target in metres
#   depth_m               — bathymetric depth of target in metres
#   latitude              — WGS-84 latitude (decimal degrees)
#   longitude             — WGS-84 longitude (decimal degrees)
#   bbox                  — normalised bounding box {x, y, w, h} ∈ [0,1]
#   backscatter_intensity_db — mean acoustic backscatter in dB (negative)
#   entropy_score         — texture entropy of target patch (0.0–1.0)
#   acoustic_shadow_len_m — length of acoustic shadow cast by target
#   is_anomaly            — True only for Out-of-Distribution detections
#   ood_score             — OOD probability (0=known, 1=fully anomalous)
#   known_similarity      — cosine similarity to nearest known-class centroid
# ---------------------------------------------------------------------------
PROTOTYPE_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "Fishing Net": {
        # Prototype simulation data — intended to be replaced by a trained
        # sonar detection model in production.
        "confidence": 0.94,
        "width_m": 6.8,
        "length_m": 2.1,
        "depth_m": 42.6,
        "latitude": 11.01680,
        "longitude": 76.95580,
        "bbox": {"x": 0.37, "y": 0.24, "w": 0.22, "h": 0.24},
        "backscatter_intensity_db": -14.2,
        "entropy_score": 0.82,
        "acoustic_shadow_len_m": 3.0,
        "is_anomaly": False,
        "ood_score": 0.11,
        "known_similarity": 0.93,
    },
    "Metal Debris": {
        # Prototype simulation data — intended to be replaced by a trained
        # sonar detection model in production.
        "confidence": 0.87,
        "width_m": 4.8,
        "length_m": 2.4,
        "depth_m": 36.0,
        "latitude": 11.02310,
        "longitude": 76.96120,
        "bbox": {"x": 0.40, "y": 0.34, "w": 0.24, "h": 0.26},
        "backscatter_intensity_db": -12.8,
        "entropy_score": 0.71,
        "acoustic_shadow_len_m": 3.5,
        "is_anomaly": False,
        "ood_score": 0.09,
        "known_similarity": 0.91,
    },
    "Plastic Debris": {
        # Prototype simulation data — intended to be replaced by a trained
        # sonar detection model in production.
        "confidence": 0.85,
        "width_m": 3.2,
        "length_m": 1.8,
        "depth_m": 22.0,
        "latitude": 11.03400,
        "longitude": 76.97400,
        "bbox": {"x": 0.45, "y": 0.38, "w": 0.20, "h": 0.22},
        "backscatter_intensity_db": -21.5,
        "entropy_score": 0.68,
        "acoustic_shadow_len_m": 2.6,
        "is_anomaly": False,
        "ood_score": 0.13,
        "known_similarity": 0.89,
    },
    "Ship Debris": {
        # Prototype simulation data — intended to be replaced by a trained
        # sonar detection model in production.
        "confidence": 0.96,
        "width_m": 18.5,
        "length_m": 8.2,
        "depth_m": 28.5,
        "latitude": 11.01120,
        "longitude": 76.94900,
        "bbox": {"x": 0.28, "y": 0.22, "w": 0.44, "h": 0.48},
        "backscatter_intensity_db": -13.1,
        "entropy_score": 0.76,
        "acoustic_shadow_len_m": 11.9,
        "is_anomaly": False,
        "ood_score": 0.07,
        "known_similarity": 0.96,
    },
    "Rock / Natural Object": {
        # Prototype simulation data — intended to be replaced by a trained
        # sonar detection model in production.
        "confidence": 0.91,
        "width_m": 5.4,
        "length_m": 3.8,
        "depth_m": 18.0,
        "latitude": 11.00800,
        "longitude": 76.94100,
        "bbox": {"x": 0.38, "y": 0.30, "w": 0.28, "h": 0.30},
        "backscatter_intensity_db": -17.4,
        "entropy_score": 0.58,
        "acoustic_shadow_len_m": 5.5,
        "is_anomaly": False,
        "ood_score": 0.06,
        "known_similarity": 0.94,
    },
    "Unknown Anomaly": {
        # Prototype simulation data — intended to be replaced by a trained
        # sonar detection model in production.
        "confidence": 0.78,
        "width_m": 6.2,
        "length_m": 5.8,
        "depth_m": 51.0,
        "latitude": 11.02820,
        "longitude": 76.96710,
        "bbox": {"x": 0.35, "y": 0.28, "w": 0.30, "h": 0.36},
        "backscatter_intensity_db": -16.9,
        "entropy_score": 0.86,
        "acoustic_shadow_len_m": 8.4,
        "is_anomaly": True,
        "ood_score": 0.83,
        "known_similarity": 0.21,
    },
}

# ---------------------------------------------------------------------------
# Filename keyword → scenario class mapping
# (Prototype simulation data — intended to be replaced by a trained sonar
#  detection model in production.)
#
# Keys are lowercase substrings to match against the uploaded filename.
# Earlier entries take priority (first match wins).
# ---------------------------------------------------------------------------
_FILENAME_KEYWORD_MAP: List[tuple] = [
    ("fishing",  "Fishing Net"),
    ("net",      "Fishing Net"),
    ("metal",    "Metal Debris"),
    ("steel",    "Metal Debris"),
    ("iron",     "Metal Debris"),
    ("plastic",  "Plastic Debris"),
    ("polymer",  "Plastic Debris"),
    ("trash",    "Plastic Debris"),
    ("ship",     "Ship Debris"),
    ("hull",     "Ship Debris"),
    ("wreck",    "Ship Debris"),
    ("vessel",   "Ship Debris"),
    ("rock",     "Rock / Natural Object"),
    ("reef",     "Rock / Natural Object"),
    ("coral",    "Rock / Natural Object"),
    ("natural",  "Rock / Natural Object"),
    ("boulder",  "Rock / Natural Object"),
    ("unknown",  "Unknown Anomaly"),
    ("anomaly",  "Unknown Anomaly"),
    ("ood",      "Unknown Anomaly"),
    ("uxa",      "Unknown Anomaly"),
]

# Demo scan-code prefix → scenario class fallback
# (used when no filename and no preset_type is available)
_SCAN_CODE_MAP: Dict[str, str] = {
    "SON-001": "Fishing Net",
    "SON-002": "Metal Debris",
    "SON-003": "Unknown Anomaly",
    "SON-004": "Ship Debris",
    "SON-005": "Plastic Debris",
    "SON-006": "Rock / Natural Object",
}


def _resolve_scenario_key(
    preset_type: Optional[str],
    original_filename: str,
    scan_code: str,
) -> str:
    """
    Deterministically maps analysis inputs to one of the 6 prototype
    scenario classes.  No randomness — same inputs always return the
    same class key.

    STRICT priority chain — a higher-priority match ALWAYS wins and
    immediately returns.  A lower-priority rule can NEVER override a
    higher-priority match:

        1. preset_type   — explicit API caller override
        2. filename      — keyword matching on the original upload name
        3. scan_code     — SON-00x prefix fallback for demo scans only
        4. default       — "Unknown Anomaly" (safe, never random)

    Example (filename wins over scan_code):
        rock_test.png + SON-001  →  "Rock / Natural Object"   (step 2)
                         NOT     →  "Fishing Net"             (step 3, skipped)

    Prototype simulation data — intended to be replaced by a trained
    sonar detection model in production.
    """
    # Step 1 — Explicit preset_type from the API caller.
    # Highest priority. If provided and valid, the chain ends here.
    if preset_type and preset_type in PROTOTYPE_SCENARIOS:
        return preset_type

    # Step 2 — Filename keyword matching (case-insensitive, first match wins).
    # ALWAYS evaluated before scan_code. A filename match ends the chain —
    # the scan_code lookup (step 3) is NEVER reached when a keyword is found.
    fname_lower = original_filename.lower()
    for keyword, class_name in _FILENAME_KEYWORD_MAP:
        if keyword in fname_lower:
            return class_name  # chain ends here; step 3 is NOT reached

    # Step 3 — Scan-code prefix lookup.
    # Only reached when no filename keyword matched (step 2 found nothing).
    # Applies to the built-in demo scans SON-001 through SON-006.
    for prefix, class_name in _SCAN_CODE_MAP.items():
        if scan_code.startswith(prefix):
            return class_name

    # Step 4 — Safe default. Never random.
    return "Unknown Anomaly"


class SonarAIEngine:
    """
    Modular AI Acoustic Inference & Anomaly Detection Pipeline.

    PROTOTYPE NOTE: This class currently operates as a deterministic
    scenario simulation engine. Each supported object class maps to a
    fixed, curated set of output values defined in PROTOTYPE_SCENARIOS.
    The architecture is designed for a clean drop-in replacement by a
    real YOLO/SegFormer/ONNX inference pipeline once training data is
    available.

    Designed to interface with PyTorch/ONNX vision models in production.
    """

    def __init__(self):
        self.supported_categories = list(OBJECT_PROFILES.keys())

    def calculate_risk_score(
        self,
        object_type: str,
        size_m2: float,
        depth_m: float,
        is_unknown: bool = False,
        sensitivity: float = 0.8
    ) -> Dict[str, Any]:
        """
        Explainable AI (XAI) Risk Assessment Engine.
        Calculates 0-100 composite risk based on 5 quantifiable factors.

        This method is UNCHANGED from the original — only its inputs are
        now deterministic (sourced from PROTOTYPE_SCENARIOS).
        """
        profile = OBJECT_PROFILES.get(object_type, OBJECT_PROFILES["Unknown Anomaly"])
        base = profile["base_risk"]

        # Factor 1: Object Size Weight (Max 25 pts)
        size_factor = min(25, round((size_m2 / 20.0) * 25))

        # Factor 2: Depth Vulnerability (Max 20 pts)
        # Shallower depths (<50m) represent higher collision / fishing gear disruption risk
        depth_factor = 20 if depth_m < 30 else (15 if depth_m < 60 else 10)

        # Factor 3: Acoustic Backscatter & Environmental Hazard (Max 25 pts)
        hazard_factor = 25 if profile["risk_level"] in ["CRITICAL", "HIGH"] else 15

        # Factor 4: Out-of-Distribution Uncertainty (Max 15 pts)
        uncertainty_factor = 15 if is_unknown else 5

        # Factor 5: Sensitivity Calibration (Max 15 pts)
        calibration_factor = round(sensitivity * 15)

        # Composite Score (bounded 0 - 100)
        raw_score = round(
            (base * 0.4)
            + (size_factor * 0.2)
            + (depth_factor * 0.15)
            + (hazard_factor * 0.15)
            + (uncertainty_factor * 0.1)
        )
        final_score = max(5, min(98, raw_score))

        if final_score >= 85:
            level = "CRITICAL"
        elif final_score >= 70:
            level = "HIGH"
        elif final_score >= 40:
            level = "MEDIUM"
        else:
            level = "LOW"

        # Generate Explainable AI (XAI) Causal Breakdown
        reasons = [
            f"Classification as '{object_type}' carries a baseline hazard weighting of {base}/100 ({profile['hazard_type']}).",
            f"Physical dimensions ({math.sqrt(size_m2):.1f}m span) contribute {size_factor}/25 to structural obstruction rating.",
            f"Recorded bathymetric depth of {depth_m:.1f}m places the target within active commercial trawl and shallow navigation zones.",
            f"Environmental impact analysis: {profile['environmental_impact']}"
        ]

        if is_unknown:
            reasons.append("High Out-of-Distribution uncertainty elevates priority for ground-truth confirmation.")

        return {
            "risk_score": final_score,
            "risk_level": level,
            "factor_breakdown": {
                "object_hazard": round(base * 0.3, 1),
                "physical_dimensions": size_factor,
                "depth_vulnerability": depth_factor,
                "acoustic_signature": hazard_factor,
                "ood_uncertainty": uncertainty_factor
            },
            "why_risk": " ".join(reasons),
            "recommendation": profile["recommendation"]
        }

    def analyze_sonar_image(
        self,
        image_metadata: Dict[str, Any],
        preset_type: Optional[str] = None,
        confidence_threshold: float = 0.70,
        sensitivity: float = 0.80,
        enabled_categories: Optional[List[str]] = None,
        enable_anomaly_detection: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Executes multi-step AI sonar detection and returns structured detections.

        DETECTION_MODE routing
        ----------------------
        When DETECTION_MODE=prototype (default), the existing deterministic
        scenario engine runs exactly as before via PrototypeDetector.

        When DETECTION_MODE=yolo or onnx, a trained YOLO/ONNX model is used
        (not yet implemented — raises DetectorError).

        In all modes, Steps 3 (calculate_risk_score) and 4 (response dict)
        are unchanged — they consume a normalised detection dict produced
        from the RawDetection adapter below.

        PROTOTYPE NOTE: All output values are sourced from PROTOTYPE_SCENARIOS —
        a centralised deterministic configuration dataset. No random values are
        generated. The same input scenario will always produce identical output.

        Prototype simulation data — intended to be replaced by a trained sonar
        detection model in production.
        """
        import os
        from detector_config import get_detector
        from detectors.base import RawDetection

        detection_mode = os.getenv("DETECTION_MODE", "prototype").strip().lower()

        # ------------------------------------------------------------------
        # DETECTION_MODE branch — runs before the existing prototype Steps 1+2.
        # For prototype mode, PrototypeDetector delegates to the existing
        # _resolve_scenario_key() + PROTOTYPE_SCENARIOS — no duplication.
        #
        # For yolo/onnx, get_detector() raises DetectorError with a clear
        # message (not yet implemented in Sprint 3).
        # ------------------------------------------------------------------
        if True:  # always route through detector abstraction
            # Pass preset_type via image_metadata so PrototypeDetector can
            # forward it to _resolve_scenario_key() without API changes.
            augmented_meta = dict(image_metadata)
            if preset_type is not None:
                augmented_meta["preset_type"] = preset_type

            detector = get_detector()
            raw_list = detector.detect(
                image_path=image_metadata.get("file_path", ""),
                image_metadata=augmented_meta,
                confidence_threshold=confidence_threshold,
                enabled_categories=enabled_categories or self.supported_categories,
            )

            # Zero detections: return empty list — caller handles "no detection".
            # Do NOT convert this into an Unknown Anomaly.
            if not raw_list:
                return []

            # Build detection dicts from RawDetection objects and run
            # unchanged Steps 3+4 for each detection.
            results: List[Dict[str, Any]] = []
            for raw in raw_list:
                results.append(
                    self._build_detection_from_raw(raw, image_metadata, sensitivity)
                )
            return results

        # ------------------------------------------------------------------
        # Step 1: Resolve which scenario class to use — deterministically.
        # No randomness. Same inputs → same class key always.
        # ------------------------------------------------------------------
        original_filename = image_metadata.get("original_filename", "")
        scan_code = image_metadata.get("scan_code", "")

        scenario_key = _resolve_scenario_key(
            preset_type=preset_type,
            original_filename=original_filename,
            scan_code=scan_code,
        )

        # Respect enabled_categories filter — fall back to Unknown Anomaly
        # if the resolved class has been disabled by the caller.
        enabled = enabled_categories or self.supported_categories
        if scenario_key not in enabled:
            scenario_key = "Unknown Anomaly"

        # ------------------------------------------------------------------
        # Step 2: Load fixed scenario values — no random calls anywhere.
        # Prototype simulation data — intended to be replaced by a trained
        # sonar detection model in production.
        # ------------------------------------------------------------------
        scenario = PROTOTYPE_SCENARIOS[scenario_key]

        is_unknown = (scenario_key == "Unknown Anomaly")

        # Caller-supplied metadata takes priority over scenario defaults
        # (preserves backward-compat with depth/lat/lng from scan record)
        depth_m = image_metadata.get("depth_m") or scenario["depth_m"]
        lat     = image_metadata.get("latitude")  or scenario["latitude"]
        lng     = image_metadata.get("longitude") or scenario["longitude"]

        width_m  = scenario["width_m"]
        length_m = scenario["length_m"]
        size_m2  = width_m * length_m
        size_str = f"{width_m:.1f}m × {length_m:.1f}m"
        bbox     = scenario["bbox"]

        confidence      = scenario["confidence"]
        ood_score       = scenario["ood_score"]
        known_similarity = scenario["known_similarity"]
        backscatter_db  = scenario["backscatter_intensity_db"]
        entropy         = scenario["entropy_score"]
        shadow_len      = scenario["acoustic_shadow_len_m"]

        # ------------------------------------------------------------------
        # Step 3: Feed fixed values into the unchanged risk engine.
        # ------------------------------------------------------------------
        risk_data = self.calculate_risk_score(
            object_type=scenario_key,
            size_m2=size_m2,
            depth_m=depth_m,
            is_unknown=is_unknown,
            sensitivity=sensitivity
        )

        # ------------------------------------------------------------------
        # Step 4: Build the detection result dict.
        # Structure is identical to the original — API contract unchanged.
        # Prototype simulation data — intended to be replaced by a trained
        # sonar detection model in production.
        # ------------------------------------------------------------------
        detection_result = {
            "object_type": scenario_key,
            "confidence": confidence,
            "risk_level": risk_data["risk_level"],
            "risk_score": risk_data["risk_score"],
            "estimated_size": size_str,
            "estimated_depth": depth_m,
            "latitude": round(lat, 5),
            "longitude": round(lng, 5),
            "bbox_x": bbox["x"],
            "bbox_y": bbox["y"],
            "bbox_width": bbox["w"],
            "bbox_height": bbox["h"],
            "acoustic_shadow_len_m": shadow_len,
            "backscatter_intensity_db": backscatter_db,
            "entropy_score": entropy,
            "is_anomaly": scenario["is_anomaly"],
            "ood_score": ood_score,
            "known_similarity": known_similarity,
            "why_risk": risk_data["why_risk"],
            "recommendation": risk_data["recommendation"],
            "factor_breakdown": risk_data["factor_breakdown"],
            "status": "Review" if risk_data["risk_score"] > 65 else "Verified",
            "metadata": {
                "transducer_freq_khz": image_metadata.get("frequency_khz", 455),
                "altitude_m": image_metadata.get("altitude_m", 12.5),
                "slant_range_m": image_metadata.get("slant_range_m", 75.0),
                "acoustic_profile": OBJECT_PROFILES.get(scenario_key, {}).get(
                    "acoustic_signature", "Standard side-scan backscatter."
                ),
                "prototype_note": (
                    "Prototype simulation data — intended to be replaced by a "
                    "trained sonar detection model in production."
                )
            }
        }

        return [detection_result]

    def _build_detection_from_raw(
        self,
        raw: "RawDetection",
        image_metadata: Dict[str, Any],
        sensitivity: float,
    ) -> Dict[str, Any]:
        """
        Converts a RawDetection into the full detection dict expected by
        routes/sonar.py and the existing API contract.

        Steps 3 (calculate_risk_score) and 4 (response dict) are identical
        to the original analyze_sonar_image() implementation — the only
        change is that input values now come from RawDetection rather than
        directly from PROTOTYPE_SCENARIOS.

        This method must NEVER modify calculate_risk_score().
        """
        from detectors.base import RawDetection as _RD  # local import avoids circular

        scenario_key = raw.object_type
        is_unknown = (scenario_key == "Unknown Anomaly")

        # Physical dimensions for risk calculation
        width_m  = raw.width_m  or 1.0
        length_m = raw.length_m or 1.0
        size_m2  = width_m * length_m
        size_str = f"{width_m:.1f}m \u00d7 {length_m:.1f}m"

        # GIS — prefer RawDetection values (set from image_metadata by the
        # prototype detector), fall back to image_metadata directly.
        depth_m = raw.depth_m  or image_metadata.get("depth_m", 42.0)
        lat     = raw.latitude  or image_metadata.get("latitude", 11.0168)
        lng     = raw.longitude or image_metadata.get("longitude", 76.9558)

        # Validate object_type against OBJECT_PROFILES; fall back safely.
        if scenario_key not in OBJECT_PROFILES:
            scenario_key = "Unknown Anomaly"
            is_unknown = True

        # ------------------------------------------------------------------
        # Step 3: Unchanged risk engine — identical call signature.
        # ------------------------------------------------------------------
        risk_data = self.calculate_risk_score(
            object_type=scenario_key,
            size_m2=size_m2,
            depth_m=depth_m,
            is_unknown=is_unknown,
            sensitivity=sensitivity,
        )

        # ------------------------------------------------------------------
        # Step 4: Build detection result dict — identical structure and
        # field names to the original. API contract preserved.
        #
        # Acoustic metrics (backscatter_intensity_db, entropy_score,
        # acoustic_shadow_len_m) are None when YOLO/ONNX is active.
        # In prototype mode they are populated by PrototypeDetector.
        # They are NEVER backfilled from PROTOTYPE_SCENARIOS here.
        # ------------------------------------------------------------------

        # is_anomaly / ood_score — preserve API compat.
        # For low-confidence unknown candidates, is_anomaly=True.
        is_anomaly   = raw.is_low_confidence_candidate or is_unknown
        ood_score    = round(1.0 - raw.confidence, 4)
        known_sim    = round(raw.confidence, 4)

        # For prototype mode, restore the scenario's exact ood/known_sim values
        # so the API response is byte-identical to the pre-Sprint-2 response.
        if scenario_key in PROTOTYPE_SCENARIOS:
            sc = PROTOTYPE_SCENARIOS[scenario_key]
            is_anomaly   = sc["is_anomaly"]
            ood_score    = sc["ood_score"]
            known_sim    = sc["known_similarity"]

        return {
            "object_type": scenario_key,
            "confidence": max(0.0, min(1.0, float(raw.confidence))),
            "risk_level": risk_data["risk_level"],
            "risk_score": risk_data["risk_score"],
            "estimated_size": size_str,
            "estimated_depth": depth_m,
            "latitude": round(float(lat), 5),
            "longitude": round(float(lng), 5),
            "bbox_x": raw.bbox_x,
            "bbox_y": raw.bbox_y,
            "bbox_width": raw.bbox_width,
            "bbox_height": raw.bbox_height,
            "acoustic_shadow_len_m": raw.acoustic_shadow_len_m,    # None in YOLO mode
            "backscatter_intensity_db": raw.backscatter_intensity_db,  # None in YOLO mode
            "entropy_score": raw.entropy_score,                    # None in YOLO mode
            "is_anomaly": is_anomaly,
            "ood_score": ood_score,
            "known_similarity": known_sim,
            "why_risk": risk_data["why_risk"],
            "recommendation": risk_data["recommendation"],
            "factor_breakdown": risk_data["factor_breakdown"],
            "status": "Review" if risk_data["risk_score"] > 65 else "Verified",
            "metadata": {
                "transducer_freq_khz": image_metadata.get("frequency_khz", 455),
                "altitude_m": image_metadata.get("altitude_m", 12.5),
                "slant_range_m": image_metadata.get("slant_range_m", 75.0),
                "acoustic_profile": OBJECT_PROFILES.get(scenario_key, {}).get(
                    "acoustic_signature", "Standard side-scan backscatter."
                ),
                "detection_engine": os.getenv("DETECTION_MODE", "prototype"),
                "prototype_note": (
                    "Prototype simulation data — intended to be replaced by a "
                    "trained sonar detection model in production."
                ) if os.getenv("DETECTION_MODE", "prototype") == "prototype" else None,
                "acoustic_metrics_source": (
                    "prototype_scenarios"
                    if os.getenv("DETECTION_MODE", "prototype") == "prototype"
                    else "unavailable"
                ),
            },
        }


# Singleton instance
ai_engine = SonarAIEngine()

