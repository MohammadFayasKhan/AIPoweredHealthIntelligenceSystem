"""
IoT sensor acquisition pipeline, signal-quality assessment, rolling median/EMA
filtering, outlier detection, freshness tracking, and WebSocket broadcast manager.
"""

from __future__ import annotations

import logging
import statistics
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from fastapi import WebSocket

from backend.app.config import settings
from backend.app.db.repositories import AuditAndSettingsRepository, TelemetryRepository
from backend.app.schemas.common import FreshnessEnum
from backend.app.schemas.iot import ESP32SensorPayload, ManualVitalEntryRequest
from backend.app.services.alert_engine import AlertEngine

logger = logging.getLogger("health_monitor.iot")


class DashboardWSManager:
    """Manages active dashboard WebSocket connections for live telemetry & alert push."""

    def __init__(self) -> None:
        self._connections: Set[WebSocket] = set()
        self._lock = threading.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        with self._lock:
            self._connections.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        with self._lock:
            self._connections.discard(websocket)

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._connections)

    async def broadcast(self, event_type: str, data: Any) -> None:
        payload = {
            "event": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": data,
        }
        with self._lock:
            targets = list(self._connections)
        dead: List[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        if dead:
            with self._lock:
                for ws in dead:
                    self._connections.discard(ws)


def compute_freshness(
    observed_at: Optional[str],
    is_simulated: bool = False,
    source_mode: str = "LIVE_DEVICE",
) -> Tuple[str, Optional[float]]:
    if not observed_at:
        return FreshnessEnum.NO_DATA.value, None
    try:
        dt = datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds())
    except Exception:
        return FreshnessEnum.NO_DATA.value, None

    if source_mode == "USER_ENTERED":
        return FreshnessEnum.USER_ENTERED.value, round(age, 1)
    if age < 15.0:
        return FreshnessEnum.LIVE.value, round(age, 1)
    if age <= settings.IOT_STALE_AFTER_SECONDS:
        return FreshnessEnum.RECENT.value, round(age, 1)
    if age <= settings.IOT_OFFLINE_AFTER_SECONDS:
        return FreshnessEnum.STALE.value, round(age, 1)
    return FreshnessEnum.OFFLINE.value, round(age, 1)


class IoTIngestionService:
    """
    Processes ESP32 JSON payloads:
    - Separates raw measurements from filtered/derived fields
    - Evaluates MAX30102 optical signal quality (finger_detected, IR amplitude, perfusion index)
    - Detects sudden physiological outliers (>35 BPM jump or >6% SpO2 jump in 1 sample)
    - Persists atomically to SQLite and triggers alert hysteresis engine
    """

    def __init__(
        self,
        telemetry_repo: TelemetryRepository | None = None,
        alert_engine: AlertEngine | None = None,
        audit_repo: AuditAndSettingsRepository | None = None,
    ) -> None:
        self.telemetry_repo = telemetry_repo or TelemetryRepository()
        self.alert_engine = alert_engine or AlertEngine()
        self.audit_repo = audit_repo or AuditAndSettingsRepository()
        self.ws_manager = DashboardWSManager()
        self._lock = threading.Lock()
        self._hr_window: Dict[str, Deque[float]] = {}
        self._spo2_window: Dict[str, Deque[float]] = {}
        self._skin_window: Dict[str, Deque[float]] = {}

    def reset_filters(self) -> None:
        with self._lock:
            self._hr_window.clear()
            self._spo2_window.clear()
            self._skin_window.clear()
        self.alert_engine.reset_state()

    def _rolling_median_ema(
        self, store: Dict[str, Deque[float]], key: str, value: Optional[float], max_jump: float
    ) -> Tuple[Optional[float], bool]:
        if value is None:
            return None, False
        buf = store.setdefault(key, deque(maxlen=5))
        is_outlier = False
        if len(buf) >= 2:
            med = statistics.median(buf)
            if abs(value - med) > max_jump:
                is_outlier = True
        buf.append(value)
        med_now = statistics.median(buf)
        # Blend 70% rolling median with 30% current reading (or hold median if flagged outlier)
        filtered = med_now if is_outlier else round(0.7 * med_now + 0.3 * value, 2)
        return round(filtered, 2), is_outlier

    def ingest_payload(
        self,
        payload: ESP32SensorPayload,
        client_ip: Optional[str] = None,
    ) -> Dict[str, Any]:
        if payload.is_simulated:
            raise ValueError("Simulated telemetry payloads are not permitted.")
        now_iso = datetime.now(timezone.utc).isoformat()
        recorded_at = payload.recorded_at or now_iso
        source_mode = "LIVE_DEVICE"

        missing_sensors: List[str] = []
        quality_flags: List[str] = []
        outlier_flags: List[str] = []

        if payload.ambient_temp_c is None or payload.ambient_humidity_pct is None:
            missing_sensors.append("DHT11")
            quality_flags.append("dht11_missing")

        if payload.skin_surface_temp_c is None:
            missing_sensors.append("MLX90614ESF")
            quality_flags.append("mlx90614_missing")

        # Optical Pulse Quality Gating (supports both MAX30102 HR+SpO2 and HW-227 HR-only)
        uses_hw227 = "HW227" in payload.sensor_status
        hr_valid = payload.heart_rate_bpm
        spo2_valid = payload.spo2_pct
        signal_quality = 1.0

        if not payload.finger_detected:
            hr_valid = None
            spo2_valid = None
            quality_flags.append("no_finger_on_hw227" if uses_hw227 else "no_finger_on_max30102")
            if uses_hw227:
                # Score overall multi-sensor node reliability when GY-906 & DHT11 are streaming live
                base_q = 0.0
                if payload.skin_surface_temp_c is not None:
                    base_q += 0.35
                if payload.ambient_temp_c is not None and payload.ambient_humidity_pct is not None:
                    base_q += 0.35
                signal_quality = base_q
            else:
                signal_quality = 0.0
        elif uses_hw227:
            if hr_valid is None:
                missing_sensors.append("HW227")
                signal_quality = 0.2
                quality_flags.append("hw227_incomplete")
        else:
            if payload.ir_raw is not None and payload.ir_raw < 50000:
                signal_quality -= 0.45
                quality_flags.append("low_ir_amplitude")
            if payload.perfusion_index_pct is not None and payload.perfusion_index_pct < 0.2:
                signal_quality -= 0.35
                quality_flags.append("low_perfusion_index")
            if hr_valid is None or spo2_valid is None:
                missing_sensors.append("MAX30102")
                signal_quality = min(signal_quality, 0.2)
                quality_flags.append("max30102_incomplete")

        signal_quality = round(max(0.0, min(1.0, signal_quality)), 2)

        with self._lock:
            win_key = f"{payload.device_id}::{source_mode}"
            filtered_hr, hr_outlier = self._rolling_median_ema(self._hr_window, win_key, hr_valid, max_jump=35.0)
            filtered_spo2, spo2_outlier = self._rolling_median_ema(self._spo2_window, win_key, spo2_valid, max_jump=6.0)
            filtered_skin, skin_outlier = self._rolling_median_ema(
                self._skin_window, win_key, payload.skin_surface_temp_c, max_jump=3.5
            )

        if hr_outlier:
            outlier_flags.append("hr_transient_spike")
        if spo2_outlier:
            outlier_flags.append("spo2_transient_drop")
        if skin_outlier:
            outlier_flags.append("skin_temp_spike")

        summary_parts = []
        if filtered_hr is not None:
            summary_parts.append(f"HR {filtered_hr:.0f} BPM (quality {signal_quality:.2f})")
        else:
            summary_parts.append("Pulse sensor inactive (place finger gently on HW-227)")
        if filtered_skin is not None:
            summary_parts.append(f"IR skin surface {filtered_skin:.1f}°C")
        if payload.ambient_temp_c is not None and payload.ambient_humidity_pct is not None:
            summary_parts.append(f"Ambient {payload.ambient_temp_c:.1f}°C / {payload.ambient_humidity_pct:.0f}% RH")

        summary = "; ".join(summary_parts)

        raw_record = {
            "device_id": payload.device_id,
            "recorded_at": recorded_at,
            "ingested_at": now_iso,
            "ambient_temp_c": payload.ambient_temp_c,
            "ambient_humidity_pct": payload.ambient_humidity_pct,
            "skin_surface_temp_c": payload.skin_surface_temp_c,
            "mlx_ambient_temp_c": payload.mlx_ambient_temp_c,
            "heart_rate_bpm": hr_valid,
            "spo2_pct": spo2_valid,
            "ir_raw": payload.ir_raw,
            "red_raw": payload.red_raw,
            "perfusion_index_pct": payload.perfusion_index_pct,
            "finger_detected": payload.finger_detected,
            "wifi_rssi_dbm": payload.wifi_rssi_dbm,
            "sequence_no": payload.sequence_no,
            "is_simulated": payload.is_simulated,
            "source_mode": source_mode,
            "raw_payload": payload.model_dump(),
        }

        processed_record = {
            "device_id": payload.device_id,
            "observed_at": now_iso,
            "ambient_temp_c": payload.ambient_temp_c,
            "ambient_humidity_pct": payload.ambient_humidity_pct,
            "skin_surface_temp_c": payload.skin_surface_temp_c,
            "heart_rate_bpm": hr_valid,
            "spo2_pct": spo2_valid,
            "filtered_hr_bpm": filtered_hr,
            "filtered_spo2_pct": filtered_spo2,
            "filtered_skin_temp_c": filtered_skin,
            "signal_quality_score": signal_quality,
            "quality_flags": quality_flags,
            "outlier_flags": outlier_flags,
            "missing_sensors": missing_sensors,
            "is_simulated": payload.is_simulated,
            "source_mode": source_mode,
            "observation_summary": summary,
        }

        display_sensor = (
            "LCD1602_I2C"
            if "LCD1602_I2C" in payload.sensor_status
            else "SSD1306"
        )
        pulse_sensor = "HW227" if uses_hw227 else "MAX30102"
        sensors = [s for s in (pulse_sensor, "MLX90614ESF", "DHT11") if s not in missing_sensors]
        if payload.sensor_status.get(display_sensor) != "NOT_FOUND":
            sensors.append(display_sensor)

        board_model = payload.board_model or (
            "ESP8266-NodeMCU" if "esp8266" in payload.device_id.lower() else "ESP32-DevKit"
        )
        self.telemetry_repo.upsert_device(
            device_id=payload.device_id,
            firmware_version=payload.firmware_version,
            board_model=board_model,
            sensors=sensors,
            wifi_rssi_dbm=payload.wifi_rssi_dbm,
            ip_address=client_ip,
            status="ONLINE",
        )

        obs_id = self.telemetry_repo.insert_telemetry_pair(raw_record, processed_record)
        hydrated = self.telemetry_repo.get_latest_observation()
        if hydrated is None:
            hydrated = processed_record
            hydrated["id"] = obs_id
            hydrated["raw_telemetry_id"] = obs_id

        freshness, age_sec = compute_freshness(
            hydrated["observed_at"], source_mode=hydrated.get("source_mode", "LIVE_DEVICE")
        )
        hydrated["freshness"] = freshness
        hydrated["age_seconds"] = age_sec

        alerts = self.alert_engine.evaluate_observation(hydrated, observation_id=obs_id)
        if alerts:
            self.audit_repo.log_event(
                event_type="ALERT_EMITTED",
                severity=alerts[0]["severity"],
                component="alert_engine",
                message=f"Emitted {len(alerts)} alert(s) for device {payload.device_id}",
                details={"alert_ids": [a["id"] for a in alerts]},
            )

        return {"observation": hydrated, "alerts_triggered": alerts}

    def ingest_manual_entry(self, entry: ManualVitalEntryRequest) -> Dict[str, Any]:
        """Records an explicit user-entered measurement without registering a fake hardware device."""
        now_iso = datetime.now(timezone.utc).isoformat()
        missing_sensors: List[str] = []
        if entry.heart_rate_bpm is None and entry.spo2_pct is None:
            missing_sensors.append("MAX30102")
        if entry.skin_surface_temp_c is None:
            missing_sensors.append("MLX90614ESF")
        if entry.ambient_temp_c is None or entry.ambient_humidity_pct is None:
            missing_sensors.append("DHT11")

        summary_parts = []
        if entry.heart_rate_bpm is not None:
            summary_parts.append(f"HR {entry.heart_rate_bpm:.0f} BPM")
        if entry.skin_surface_temp_c is not None:
            summary_parts.append(f"Surface temp {entry.skin_surface_temp_c:.1f}°C")
        if entry.ambient_temp_c is not None or entry.ambient_humidity_pct is not None:
            t_s = f"{entry.ambient_temp_c:.1f}°C" if entry.ambient_temp_c is not None else "--"
            h_s = f"{entry.ambient_humidity_pct:.0f}% RH" if entry.ambient_humidity_pct is not None else "--"
            summary_parts.append(f"Room {t_s} / {h_s}")
        if entry.notes and entry.notes.strip():
            summary_parts.append(entry.notes.strip())

        raw_record = {
            "device_id": "manual-user-entry",
            "recorded_at": now_iso,
            "ingested_at": now_iso,
            "ambient_temp_c": entry.ambient_temp_c,
            "ambient_humidity_pct": entry.ambient_humidity_pct,
            "skin_surface_temp_c": entry.skin_surface_temp_c,
            "mlx_ambient_temp_c": None,
            "heart_rate_bpm": entry.heart_rate_bpm,
            "spo2_pct": entry.spo2_pct,
            "ir_raw": None,
            "red_raw": None,
            "perfusion_index_pct": None,
            "finger_detected": entry.heart_rate_bpm is not None or entry.spo2_pct is not None,
            "wifi_rssi_dbm": None,
            "sequence_no": None,
            "is_simulated": False,
            "source_mode": "USER_ENTERED",
            "raw_payload": entry.model_dump(),
        }
        processed_record = {
            "device_id": "manual-user-entry",
            "observed_at": now_iso,
            "ambient_temp_c": entry.ambient_temp_c,
            "ambient_humidity_pct": entry.ambient_humidity_pct,
            "skin_surface_temp_c": entry.skin_surface_temp_c,
            "heart_rate_bpm": entry.heart_rate_bpm,
            "spo2_pct": entry.spo2_pct,
            "filtered_hr_bpm": entry.heart_rate_bpm,
            "filtered_spo2_pct": entry.spo2_pct,
            "filtered_skin_temp_c": entry.skin_surface_temp_c,
            "signal_quality_score": 1.0,
            "quality_flags": ["user_entered"],
            "outlier_flags": [],
            "missing_sensors": missing_sensors,
            "is_simulated": False,
            "source_mode": "USER_ENTERED",
            "observation_summary": "; ".join(summary_parts) or "Manual health entry recorded",
        }
        obs_id = self.telemetry_repo.insert_telemetry_pair(raw_record, processed_record)
        hydrated = self.telemetry_repo.get_latest_observation() or {
            **processed_record,
            "id": obs_id,
            "raw_telemetry_id": obs_id,
        }
        freshness, age_sec = compute_freshness(
            hydrated["observed_at"], source_mode=hydrated.get("source_mode", "USER_ENTERED")
        )
        hydrated["freshness"] = freshness
        hydrated["age_seconds"] = age_sec
        alerts = self.alert_engine.evaluate_observation(hydrated, observation_id=obs_id)
        return {"observation": hydrated, "alerts_triggered": alerts}


iot_ingestion_service = IoTIngestionService()
