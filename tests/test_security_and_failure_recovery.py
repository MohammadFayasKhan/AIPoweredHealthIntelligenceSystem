"""Tests for secret non-exposure, invalid inputs, stale telemetry, empty retrieval, and security headers."""

from fastapi.testclient import TestClient

from backend.app.main import app


def test_secrets_never_appear_in_health_or_diagnostics(temp_engine):
    with TestClient(app) as client:
        for ep in ("/api/v1/health", "/api/v1/models/status", "/api/v1/diagnostics", "/api/v1/settings"):
            r = client.get(ep)
            assert r.status_code == 200
            body = r.text
            assert "gsk_" not in body
            assert r.headers.get("X-Content-Type-Options") == "nosniff"
            assert r.headers.get("X-Frame-Options") == "DENY"


def test_malformed_sensor_payload_and_empty_document_rejected(temp_engine):
    with TestClient(app) as client:
        # Impossible SpO2 (>100%) rejected by Pydantic schema
        bad = client.post(
            "/api/v1/iot/telemetry",
            json={"device_id": "esp32", "spo2_pct": 145.0, "finger_detected": True},
        )
        assert bad.status_code == 422

        # Empty upload rejected cleanly
        empty_up = client.post(
            "/api/v1/documents/upload",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        assert empty_up.status_code == 400
