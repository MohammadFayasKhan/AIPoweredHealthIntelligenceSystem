"""
Data contracts for ESP32 IoT telemetry, signal quality, thresholds, alerts, and analytics.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class DeviceRegistrationRequest(BaseModel):
    device_id: str = Field(..., min_length=2, max_length=64)
    firmware_version: str = Field(..., min_length=1, max_length=32)
    board_model: str = Field(default="ESP32-DevKit")
    sensors: List[str] = Field(default_factory=lambda: ["MAX30102", "MLX90614ESF", "DHT11", "SSD1306"])
    wifi_rssi_dbm: Optional[int] = Field(default=None, ge=-120, le=0)
    ip_address: Optional[str] = None


class ESP32SensorPayload(BaseModel):
    """
    Canonical JSON payload emitted by the ESP32 HealthMonitor firmware.
    Strictly distinguishes ambient temperature (`ambient_temp_c` from DHT11 / MLX die)
    from non-contact skin surface IR temperature (`skin_surface_temp_c` from MLX90614ESF).
    """

    device_id: str = Field(default="esp32-health-node-01", min_length=2, max_length=64)
    firmware_version: str = Field(default="1.0.0", max_length=32)
    board_model: Optional[str] = Field(default=None, max_length=64)
    recorded_at: Optional[str] = None
    sequence_no: Optional[int] = Field(default=None, ge=0)
    wifi_rssi_dbm: Optional[int] = Field(default=None, ge=-120, le=0)

    # DHT11 Ambient Environment
    ambient_temp_c: Optional[float] = Field(default=None, ge=-20.0, le=70.0)
    ambient_humidity_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)

    # MLX90614ESF Non-Contact Infrared Thermometer
    skin_surface_temp_c: Optional[float] = Field(default=None, ge=15.0, le=50.0)
    mlx_ambient_temp_c: Optional[float] = Field(default=None, ge=-20.0, le=70.0)

    # MAX30102 Optical Pulse Oximetry
    heart_rate_bpm: Optional[float] = Field(default=None, ge=25.0, le=240.0)
    spo2_pct: Optional[float] = Field(default=None, ge=50.0, le=100.0)
    ir_raw: Optional[int] = Field(default=None, ge=0)
    red_raw: Optional[int] = Field(default=None, ge=0)
    perfusion_index_pct: Optional[float] = Field(default=None, ge=0.0, le=30.0)
    finger_detected: bool = False

    # Sensor health flags (simulated payloads are rejected)
    sensor_status: Dict[str, str] = Field(default_factory=dict)
    is_simulated: bool = False

    @field_validator("device_id")
    @classmethod
    def clean_device_id(cls, v: str) -> str:
        return v.strip()

    @field_validator("recorded_at")
    @classmethod
    def validate_recorded_at(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        raw = v.strip()
        if not raw:
            return None
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("recorded_at must be a valid ISO-8601 timestamp.") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if dt > datetime.now(timezone.utc) + timedelta(seconds=120):
            raise ValueError("recorded_at timestamp cannot be significantly in the future.")
        return dt.isoformat()

    @model_validator(mode="after")
    def reject_simulated_payload(self) -> "ESP32SensorPayload":
        if self.is_simulated:
            raise ValueError(
                "Simulated telemetry payloads are not accepted. Connect genuine ESP32 hardware or enter a manual reading."
            )
        return self


class ProcessedObservationResponse(BaseModel):
    id: int
    raw_telemetry_id: int
    device_id: str
    observed_at: str
    ambient_temp_c: Optional[float]
    ambient_humidity_pct: Optional[float]
    skin_surface_temp_c: Optional[float]
    heart_rate_bpm: Optional[float]
    spo2_pct: Optional[float]
    filtered_hr_bpm: Optional[float]
    filtered_spo2_pct: Optional[float]
    filtered_skin_temp_c: Optional[float]
    signal_quality_score: float
    quality_flags: List[str]
    outlier_flags: List[str]
    missing_sensors: List[str]
    is_simulated: bool
    source_mode: str
    freshness: str
    age_seconds: Optional[float]
    observation_summary: str
    temperature_disclaimer: str = (
        "Ambient temperature (DHT11) and non-contact IR skin surface temperature (MLX90614ESF) "
        "are distinct from core body temperature. Consumer-grade modules are not clinically validated."
    )


class ThresholdUpdateRequest(BaseModel):
    low_warning: Optional[float] = None
    low_critical: Optional[float] = None
    high_warning: Optional[float] = None
    high_critical: Optional[float] = None
    hysteresis_count: int = Field(default=2, ge=1, le=20)
    enabled: bool = True

    @model_validator(mode="after")
    def validate_threshold_ordering(self) -> "ThresholdUpdateRequest":
        ordered = [
            ("low_critical", self.low_critical),
            ("low_warning", self.low_warning),
            ("high_warning", self.high_warning),
            ("high_critical", self.high_critical),
        ]
        present = [(name, val) for name, val in ordered if val is not None]
        for (name_a, val_a), (name_b, val_b) in zip(present, present[1:]):
            if val_a > val_b:
                raise ValueError(
                    f"Threshold ordering invalid: {name_a} ({val_a}) must not exceed {name_b} ({val_b})."
                )
        return self


class ManualVitalEntryRequest(BaseModel):
    """Explicit user-entered vital or ambient measurement (distinct from live ESP32 hardware)."""

    heart_rate_bpm: Optional[float] = Field(default=None, ge=25.0, le=240.0)
    spo2_pct: Optional[float] = Field(default=None, ge=50.0, le=100.0)
    skin_surface_temp_c: Optional[float] = Field(default=None, ge=15.0, le=50.0)
    ambient_temp_c: Optional[float] = Field(default=None, ge=-20.0, le=70.0)
    ambient_humidity_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    notes: Optional[str] = Field(default=None, max_length=240)

    @model_validator(mode="after")
    def require_at_least_one_metric(self) -> "ManualVitalEntryRequest":
        vals = (
            self.heart_rate_bpm,
            self.spo2_pct,
            self.skin_surface_temp_c,
            self.ambient_temp_c,
            self.ambient_humidity_pct,
        )
        if all(v is None for v in vals):
            raise ValueError("Enter at least one vital or ambient measurement.")
        return self


class TelemetryAnalyticsResponse(BaseModel):
    window: str
    sample_count: int
    completeness_pct: float
    metrics: Dict[str, Dict[str, Optional[float]]]
    notes: List[str]
    raw_vs_derived_note: str = (
        "All min/max/mean/slope values are derived statistics computed over persisted raw observations "
        "within the selected time window."
    )
