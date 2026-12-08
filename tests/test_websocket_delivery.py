"""Tests for dashboard WebSocket live updates and API integration."""

from fastapi.testclient import TestClient

from backend.app.main import app


def test_dashboard_websocket_initial_state_and_ping(temp_engine):
    with TestClient(app) as client:
        with client.websocket_connect("/api/v1/iot/live-ws") as ws:
            init_msg = ws.receive_json()
            assert init_msg["event"] == "INITIAL_STATE"
            ws.send_json({"type": "PING"})
            pong = ws.receive_json()
            assert pong["event"] == "PONG"
