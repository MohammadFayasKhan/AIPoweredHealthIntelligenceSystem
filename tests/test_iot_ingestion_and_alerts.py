"""Tests for ESP32 IoT telemetry validation, signal quality, hysteresis alerts, manual entry, and device connection verification."""

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from backend.app.schemas.iot import ESP32SensorPayload, ManualVitalEntryRequest
from backend.app.services.iot_ingestion import IoTIngestionService


def test_finger_detached_suppresses_fake_hr_and_spo2(isolated_iot_service: IoTIngestionService):
    payload = ESP32SensorPayload(
        device_id="esp32-test",
        ambient_temp_c=24.5,
        ambient_humidity_pct=50.0,
        skin_surface_temp_c=33.8,
        heart_rate_bpm=75.0,
        spo2_pct=98.0,
        ir_raw=3000,
        finger_detected=False,
        is_simulated=False,
    )
    res = isolated_iot_service.ingest_payload(payload)
    obs = res["observation"]
    assert obs["heart_rate_bpm"] is None
    assert obs["spo2_pct"] is None
    assert obs["signal_quality_score"] == 0.0
    assert "no_finger_on_max30102" in obs["quality_flags"]


def test_hysteresis_prevents_single_transient_alert(isolated_iot_service: IoTIngestionService):
    # First hypoxic reading should NOT emit alert because default hysteresis_count = 2
    p1 = ESP32SensorPayload(
        device_id="esp32-hyst",
        ambient_temp_c=24.0,
        ambient_humidity_pct=45.0,
        skin_surface_temp_c=34.0,
        heart_rate_bpm=120.0,
        spo2_pct=88.0,
        ir_raw=90000,
        perfusion_index_pct=1.8,
        finger_detected=True,
    )
    r1 = isolated_iot_service.ingest_payload(p1)
    assert r1["alerts_triggered"] == []

    # Second consecutive breach triggers the alert
    r2 = isolated_iot_service.ingest_payload(p1)
    assert len(r2["alerts_triggered"]) >= 1
    assert any(a["metric_key"] == "spo2_pct" and a["severity"] == "CRITICAL" for a in r2["alerts_triggered"])


def test_simulated_payload_rejected_and_manual_entry_verified(isolated_iot_service: IoTIngestionService):
    with pytest.raises(ValidationError, match="Simulated telemetry"):
        ESP32SensorPayload(device_id="esp32-sim", heart_rate_bpm=72.0, is_simulated=True)

    # Fresh DB has no observations and no connected devices
    assert isolated_iot_service.telemetry_repo.get_latest_observation() is None
    assert isolated_iot_service.telemetry_repo.get_devices() == []

    # Manual entry records USER_ENTERED observation without registering a fake ESP32 device
    manual = isolated_iot_service.ingest_manual_entry(
        ManualVitalEntryRequest(heart_rate_bpm=74.0, spo2_pct=98.0, notes="Finger oximeter check")
    )
    obs = manual["observation"]
    assert obs["source_mode"] == "USER_ENTERED"
    assert obs["freshness"] == "USER_ENTERED"
    assert isolated_iot_service.telemetry_repo.get_devices() == []


def test_device_connection_state_verified_by_timestamp(isolated_iot_service: IoTIngestionService):
    isolated_iot_service.telemetry_repo.upsert_device(
        device_id="esp32-stale-node",
        firmware_version="1.0.0",
        board_model="ESP32-DevKit",
        sensors=["MAX30102"],
        wifi_rssi_dbm=-62,
        ip_address="192.168.1.40",
        status="ONLINE",
    )
    devices = isolated_iot_service.telemetry_repo.get_devices()
    assert len(devices) == 1
    assert devices[0]["connected"] is False or devices[0]["connection_state"] in ("ONLINE", "RECENT")

    # Backdate last_seen_at beyond offline threshold -> must report OFFLINE / connected=False
    old_ts = (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat()
    with isolated_iot_service.telemetry_repo.engine.transaction() as conn:
        conn.execute(
            "UPDATE devices SET last_seen_at = ? WHERE device_id = ?",
            (old_ts, "esp32-stale-node"),
        )
    devices_after = isolated_iot_service.telemetry_repo.get_devices()
    assert devices_after[0]["connection_state"] == "OFFLINE"
    assert devices_after[0]["connected"] is False


def test_missing_sensor_emits_device_warning_after_3_cycles(isolated_iot_service: IoTIngestionService):
    p_missing = ESP32SensorPayload(
        device_id="esp32-miss",
        ambient_temp_c=None,
        ambient_humidity_pct=None,
        skin_surface_temp_c=33.5,
        finger_detected=False,
    )
    for _ in range(2):
        res = isolated_iot_service.ingest_payload(p_missing)
        assert res["alerts_triggered"] == []
    res3 = isolated_iot_service.ingest_payload(p_missing)
    assert any(a["alert_category"] == "DEVICE_WARNING" and a["metric_key"] == "dht11" for a in res3["alerts_triggered"])
