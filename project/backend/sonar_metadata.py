"""
MarineEye Sonar Metadata Pipeline (Phase 3)
Provides validation, parsing, and serialization for spatial and mission metadata.

Validation Rules:
- latitude: float between -90.0 and 90.0
- longitude: float between -180.0 and 180.0
- depth: float >= 0.0
- heading: float between 0.0 and 360.0
- timestamp: valid ISO-8601 or parseable datetime string
- ping_id: non-empty string when provided

Strict Physical Honesty:
- Never fabricate real sonar metadata.
- Missing metadata yields None / "UNAVAILABLE" status.
- Valid metadata yields verified spatial coordinates with "VERIFIED" status.
"""

import json
import csv
import io
import re
from datetime import datetime
from typing import Dict, Any, Optional, Tuple, Union
from pydantic import BaseModel, Field, field_validator, model_validator


class SonarMetadata(BaseModel):
    latitude: Optional[float] = Field(None, description="Latitude in decimal degrees (-90 to +90)")
    longitude: Optional[float] = Field(None, description="Longitude in decimal degrees (-180 to +180)")
    depth: Optional[float] = Field(None, description="Sensor/seabed depth in meters (>= 0)")
    heading: Optional[float] = Field(None, description="Vessel or towfish heading in degrees (0 to 360)")
    timestamp: Optional[str] = Field(None, description="ISO-8601 timestamp string")
    ping_id: Optional[str] = Field(None, description="Acoustic ping identifier string")

    @field_validator("latitude", mode="before")
    @classmethod
    def validate_latitude(cls, v):
        if v is None or v == "":
            return None
        try:
            val = float(v)
        except (ValueError, TypeError):
            raise ValueError(f"Latitude must be a valid float, received: {v}")
        if val < -90.0 or val > 90.0:
            raise ValueError(f"Latitude must be between -90.0 and 90.0 degrees, received: {val}")
        return round(val, 6)

    @field_validator("longitude", mode="before")
    @classmethod
    def validate_longitude(cls, v):
        if v is None or v == "":
            return None
        try:
            val = float(v)
        except (ValueError, TypeError):
            raise ValueError(f"Longitude must be a valid float, received: {v}")
        if val < -180.0 or val > 180.0:
            raise ValueError(f"Longitude must be between -180.0 and 180.0 degrees, received: {val}")
        return round(val, 6)

    @field_validator("depth", mode="before")
    @classmethod
    def validate_depth(cls, v):
        if v is None or v == "":
            return None
        try:
            val = float(v)
        except (ValueError, TypeError):
            raise ValueError(f"Depth must be a valid float, received: {v}")
        if val < 0.0:
            raise ValueError(f"Depth must be >= 0.0 meters, received: {val}")
        return round(val, 2)

    @field_validator("heading", mode="before")
    @classmethod
    def validate_heading(cls, v):
        if v is None or v == "":
            return None
        try:
            val = float(v)
        except (ValueError, TypeError):
            raise ValueError(f"Heading must be a valid float, received: {v}")
        if val < 0.0 or val > 360.0:
            raise ValueError(f"Heading must be between 0.0 and 360.0 degrees, received: {val}")
        return round(val, 2)

    @field_validator("timestamp", mode="before")
    @classmethod
    def validate_timestamp(cls, v):
        if v is None or v == "":
            return None
        if not isinstance(v, str):
            v = str(v)
        v = v.strip()
        # Parse ISO-8601 or common datetime formats
        parsed = False
        # Normalize trailing Z to +00:00 for fromisoformat compatibility in Python 3.10
        norm_ts = v
        if norm_ts.endswith("Z") or norm_ts.endswith("z"):
            norm_ts = norm_ts[:-1] + "+00:00"
        try:
            datetime.fromisoformat(norm_ts)
            parsed = True
        except ValueError:
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
                try:
                    datetime.strptime(v, fmt)
                    parsed = True
                    break
                except ValueError:
                    pass
        if not parsed:
            raise ValueError(f"Timestamp must be a valid ISO-8601 or datetime string, received: {v}")
        return v

    @field_validator("ping_id", mode="before")
    @classmethod
    def validate_ping_id(cls, v):
        if v is None or v == "":
            return None
        if not isinstance(v, (str, int)):
            raise ValueError(f"ping_id must be a string, received: {type(v).__name__}")
        return str(v).strip()

    def has_spatial_coordinates(self) -> bool:
        """Returns True if both latitude and longitude are valid and present."""
        return self.latitude is not None and self.longitude is not None

    def to_geolocation_dict(self) -> Dict[str, Any]:
        """Formats spatial coordinates according to the MarineEye Geolocation Contract."""
        if self.has_spatial_coordinates():
            return {
                "latitude": self.latitude,
                "longitude": self.longitude,
                "status": "VERIFIED",
                "note": f"Verified sonar telemetry (Ping: {self.ping_id or 'N/A'})"
            }
        return {
            "latitude": None,
            "longitude": None,
            "status": "UNAVAILABLE",
            "note": "Coordinates unavailable: Sonar image has no verified georeferencing metadata."
        }

    def to_sonar_metadata_dict(self) -> Dict[str, Any]:
        """Formats auxiliary mission/sensor metadata."""
        return {
            "depth": self.depth,
            "heading": self.heading,
            "timestamp": self.timestamp,
            "ping_id": self.ping_id,
        }


def parse_metadata_input(
    raw: Optional[Union[str, bytes, Dict[str, Any], SonarMetadata]]
) -> Tuple[Optional[SonarMetadata], Optional[str]]:
    """
    Parses and validates raw metadata supplied as a JSON string, dictionary, or bytes.
    
    Returns:
        (SonarMetadata, None) on success
        (None, error_message) on validation/parsing error
        (None, None) if input is empty/None (safe backward-compatible missing metadata)
    """
    if raw is None:
        return None, None

    if isinstance(raw, SonarMetadata):
        return raw, None

    # Handle string or bytes
    if isinstance(raw, (str, bytes)):
        if isinstance(raw, bytes):
            try:
                raw = raw.decode("utf-8")
            except UnicodeDecodeError as e:
                return None, f"Encoding error decoding metadata bytes: {e}"
        raw = raw.strip()
        if not raw or raw == "null" or raw == "{}":
            return None, None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            return None, f"Invalid JSON format for metadata: {e.msg}"
    elif isinstance(raw, dict):
        data = raw
    else:
        return None, f"Unsupported metadata payload type: {type(raw).__name__}"

    if not isinstance(data, dict):
        return None, "Metadata JSON payload must be an object/dictionary."

    # Validate through Pydantic
    try:
        metadata = SonarMetadata(**data)
        return metadata, None
    except Exception as e:
        # Extract clear error messages from validation error
        err_msg = str(e)
        if hasattr(e, "errors") and callable(e.errors):
            errors = e.errors()
            if errors:
                err_msg = errors[0].get("msg", str(e))
        return None, err_msg


def parse_metadata_csv(csv_content: Union[str, bytes]) -> Tuple[Optional[SonarMetadata], Optional[str]]:
    """
    Future-ready parser for CSV metadata records (e.g. from nav log or sonar swath log).
    Expected columns: latitude, longitude, depth, heading, timestamp, ping_id (case-insensitive).
    """
    if isinstance(csv_content, bytes):
        csv_content = csv_content.decode("utf-8", errors="replace")
    
    stream = io.StringIO(csv_content.strip())
    reader = csv.DictReader(stream)
    if not reader.fieldnames:
        return None, "Empty CSV metadata or missing header row."
    
    # Lowercase field mapping
    normalized_row = None
    for row in reader:
        normalized_row = {k.strip().lower(): v.strip() for k, v in row.items() if k}
        break  # Take first record for single-swath metadata
    
    if not normalized_row:
        return None, "No data rows found in metadata CSV."

    data: Dict[str, Any] = {}
    for field in ["latitude", "longitude", "depth", "heading", "timestamp", "ping_id"]:
        if field in normalized_row and normalized_row[field] != "":
            data[field] = normalized_row[field]

    return parse_metadata_input(data)
