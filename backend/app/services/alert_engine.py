"""
Clinically cautious event & alert engine with configurable thresholds,
hysteresis persistence (N consecutive breaches), sensor-quality gating,
missing-data detection, and clear separation between device warnings and
clinical threshold notices.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.app.db.repositories import AlertRepository


class AlertEngine:
    """Evaluates processed vital observations against persisted thresholds with hysteresis."""

    def __init__(self, repo: AlertRepository | None = None) -> None:
        self.repo = repo or AlertRepository()
        self._lock = threading.Lock()
        # Tracks consecutive breaches per (device_id, metric_key, direction)
        self._breach_counts: Dict[str, int] = defaultdict(int)
        # Tracks consecutive missing readings per (device_id, sensor_name)
        self._missing_counts: Dict[str, int] = defaultdict(int)

    def reset_state(self) -> None:
        with self._lock:
            self._breach_counts.clear()
            self._missing_counts.clear()

    def evaluate_observation(self, obs: Dict[str, Any], observation_id: int) -> List[Dict[str, Any]]:
        """
        Evaluates one processed observation. Returns newly emitted alert records.
        Applies hysteresis and suppresses vital threshold alerts when sensor signal quality is invalid
        (emitting a DEVICE_WARNING instead when a sensor repeatedly drops out).
        """
        device_id = obs["device_id"]
        is_sim = bool(obs.get("is_simulated", False))
        thresholds = {t["metric_key"]: t for t in self.repo.get_thresholds()}
        missing_sensors = set(obs.get("missing_sensors", []))
        quality_score = float(obs.get("signal_quality_score", 0.0))

        created_alerts: List[Dict[str, Any]] = []

        with self._lock:
            # 1. Missing-sensor / device-health warnings (after 3 consecutive missing packets)
            for sensor in ("DHT11", "MLX90614ESF", "MAX30102"):
                mkey = f"{device_id}::missing::{sensor}"
                if sensor in missing_sensors:
                    self._missing_counts[mkey] += 1
                    if self._missing_counts[mkey] == 3:
                        alert = {
                            "observation_id": observation_id,
                            "device_id": device_id,
                            "metric_key": sensor.lower(),
                            "alert_category": "DEVICE_WARNING",
                            "severity": "WARNING",
                            "title": f"{sensor} Signal Unavailable",
                            "message": (
                                f"Sensor {sensor} reported missing/unreadable data for 3 consecutive intervals. "
                                "Verify I2C/GPIO wiring and 3.3V power stability."
                            ),
                            "measured_value": None,
                            "threshold_value": None,
                            "consecutive_breaches": 3,
                            "is_simulated": is_sim,
                            "created_at": datetime.now(timezone.utc).isoformat(),
                        }
                        alert["id"] = self.repo.insert_alert(alert)
                        created_alerts.append(alert)
                else:
                    self._missing_counts[mkey] = 0

            # 2. Metric threshold checks with hysteresis
            metric_values: Dict[str, Optional[float]] = {
                "heart_rate_bpm": obs.get("filtered_hr_bpm") if quality_score >= 0.4 else None,
                "spo2_pct": obs.get("filtered_spo2_pct") if quality_score >= 0.4 else None,
                "skin_surface_temp_c": obs.get("filtered_skin_temp_c"),
                "ambient_temp_c": obs.get("ambient_temp_c"),
                "ambient_humidity_pct": obs.get("ambient_humidity_pct"),
            }

            for metric_key, value in metric_values.items():
                cfg = thresholds.get(metric_key)
                if not cfg or not cfg["enabled"] or value is None:
                    # Reset breach counters when reading is absent or disabled so transient dropouts don't stack falsely
                    self._breach_counts[f"{device_id}::{metric_key}::high"] = 0
                    self._breach_counts[f"{device_id}::{metric_key}::low"] = 0
                    continue

                hyst = max(1, int(cfg.get("hysteresis_count", 2)))
                high_crit = cfg.get("high_critical")
                high_warn = cfg.get("high_warning")
                low_crit = cfg.get("low_critical")
                low_warn = cfg.get("low_warning")

                # High breach check
                hkey = f"{device_id}::{metric_key}::high"
                if (high_crit is not None and value >= high_crit) or (
                    high_warn is not None and value >= high_warn
                ):
                    self._breach_counts[hkey] += 1
                    is_crit = high_crit is not None and value >= high_crit
                    thresh = high_crit if is_crit else high_warn
                    if self._breach_counts[hkey] == hyst:
                        alert = self._build_threshold_alert(
                            observation_id=observation_id,
                            device_id=device_id,
                            metric_key=metric_key,
                            display_name=cfg["display_name"],
                            unit=cfg["unit"],
                            direction="High",
                            severity="CRITICAL" if is_crit else "WARNING",
                            measured=value,
                            threshold=float(thresh),
                            breaches=self._breach_counts[hkey],
                            is_sim=is_sim,
                        )
                        alert["id"] = self.repo.insert_alert(alert)
                        created_alerts.append(alert)
                else:
                    self._breach_counts[hkey] = 0

                # Low breach check
                lkey = f"{device_id}::{metric_key}::low"
                if (low_crit is not None and value <= low_crit) or (
                    low_warn is not None and value <= low_warn
                ):
                    self._breach_counts[lkey] += 1
                    is_crit = low_crit is not None and value <= low_crit
                    thresh = low_crit if is_crit else low_warn
                    if self._breach_counts[lkey] == hyst:
                        alert = self._build_threshold_alert(
                            observation_id=observation_id,
                            device_id=device_id,
                            metric_key=metric_key,
                            display_name=cfg["display_name"],
                            unit=cfg["unit"],
                            direction="Low",
                            severity="CRITICAL" if is_crit else "WARNING",
                            measured=value,
                            threshold=float(thresh),
                            breaches=self._breach_counts[lkey],
                            is_sim=is_sim,
                        )
                        alert["id"] = self.repo.insert_alert(alert)
                        created_alerts.append(alert)
                else:
                    self._breach_counts[lkey] = 0

        return created_alerts

    @staticmethod
    def _build_threshold_alert(
        observation_id: int,
        device_id: str,
        metric_key: str,
        display_name: str,
        unit: str,
        direction: str,
        severity: str,
        measured: float,
        threshold: float,
        breaches: int,
        is_sim: bool,
    ) -> Dict[str, Any]:
        is_ambient = metric_key.startswith("ambient_")
        category = (
            "DEVICE_WARNING"
            if is_ambient
            else ("URGENT_ESCALATION" if severity == "CRITICAL" else "CLINICAL_THRESHOLD_NOTICE")
        )
        guidance = (
            "Environmental condition outside comfort band; verify ventilation or sensor placement."
            if is_ambient
            else (
                "Threshold persisted across consecutive readings. Re-seat sensor to rule out motion artifact; "
                "if symptoms such as shortness of breath, chest pain, or dizziness are present, seek urgent clinical care."
                if severity == "CRITICAL"
                else "Observed reading crossed configured monitoring notice band across consecutive samples."
            )
        )
        return {
            "observation_id": observation_id,
            "device_id": device_id,
            "metric_key": metric_key,
            "alert_category": category,
            "severity": severity,
            "title": f"{direction} {display_name} ({measured:.1f} {unit})",
            "message": f"{display_name} measured {measured:.1f} {unit} (threshold {threshold:.1f} {unit}) for {breaches} consecutive readings. {guidance}",
            "measured_value": round(measured, 2),
            "threshold_value": round(threshold, 2),
            "consecutive_breaches": breaches,
            "is_simulated": is_sim,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
