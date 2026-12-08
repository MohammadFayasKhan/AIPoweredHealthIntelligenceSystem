"""
IoT endpoints: ESP32 device registration, telemetry ingestion, explicit user-entered readings,
live WebSocket stream, historical time-range queries, and analytics.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import APIRouter, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect

from backend.app.config import settings
from backend.app.db.repositories import AuditAndSettingsRepository, TelemetryRepository
from backend.app.schemas.iot import (
    DeviceRegistrationRequest,
    ESP32SensorPayload,
    ManualVitalEntryRequest,
)
from backend.app.services.analytics_service import WINDOW_DELTAS, analytics_service
from backend.app.services.iot_ingestion import compute_freshness, iot_ingestion_service

logger = logging.getLogger("health_monitor.api.iot")
router = APIRouter()


def _verify_device_token(authorization: Optional[str]) -> None:
    expected = settings.IOT_DEVICE_TOKEN.strip()
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing ESP32 device Bearer token.")
    if authorization.split(" ", 1)[1].strip() != expected:
        raise HTTPException(status_code=401, detail="Invalid ESP32 device Bearer token.")


@router.post("/register")
async def register_device(
    req: DeviceRegistrationRequest,
    request: Request,
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    _verify_device_token(authorization)
    repo = TelemetryRepository()
    client_ip = req.ip_address or (request.client.host if request.client else None)
    repo.upsert_device(
        device_id=req.device_id,
        firmware_version=req.firmware_version,
        board_model=req.board_model,
        sensors=req.sensors,
        wifi_rssi_dbm=req.wifi_rssi_dbm,
        ip_address=client_ip,
        status="ONLINE",
    )
    AuditAndSettingsRepository().log_event(
        "DEVICE_REGISTERED", "INFO", "iot", f"Device {req.device_id} registered ({req.firmware_version})"
    )
    return {"status": "registered", "device_id": req.device_id, "ip_address": client_ip}


@router.post("/telemetry")
async def ingest_telemetry(
    payload: ESP32SensorPayload,
    request: Request,
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    _verify_device_token(authorization)
    client_ip = request.client.host if request.client else None
    result = iot_ingestion_service.ingest_payload(payload, client_ip=client_ip)

    await iot_ingestion_service.ws_manager.broadcast("TELEMETRY_UPDATE", result["observation"])
    if result["alerts_triggered"]:
        await iot_ingestion_service.ws_manager.broadcast("ALERT_TRIGGERED", result["alerts_triggered"])

    return {
        "status": "ingested",
        "observation": result["observation"],
        "alerts_triggered": result["alerts_triggered"],
    }


@router.post("/manual")
async def ingest_manual_reading(req: ManualVitalEntryRequest) -> Dict[str, Any]:
    result = iot_ingestion_service.ingest_manual_entry(req)
    await iot_ingestion_service.ws_manager.broadcast("TELEMETRY_UPDATE", result["observation"])
    if result["alerts_triggered"]:
        await iot_ingestion_service.ws_manager.broadcast("ALERT_TRIGGERED", result["alerts_triggered"])
    return {
        "status": "ingested",
        "observation": result["observation"],
        "alerts_triggered": result["alerts_triggered"],
    }


@router.get("/latest")
async def get_latest_observation() -> Dict[str, Any]:
    repo = TelemetryRepository()
    obs = repo.get_latest_observation()
    devices = repo.get_devices()
    if not obs:
        return {
            "available": False,
            "freshness": "NO_DATA",
            "observation": None,
            "devices": devices,
        }
    freshness, age = compute_freshness(
        obs["observed_at"], source_mode=obs.get("source_mode", "LIVE_DEVICE")
    )
    obs["freshness"] = freshness
    obs["age_seconds"] = age
    return {
        "available": True,
        "freshness": freshness,
        "observation": obs,
        "devices": devices,
    }


@router.get("/history")
async def get_telemetry_history(
    window: str = Query(default="1h", pattern="^(5m|1h|6h|24h|7d)$"),
    limit: int = Query(default=120, ge=1, le=500),
) -> Dict[str, Any]:
    since_iso = (datetime.now(timezone.utc) - WINDOW_DELTAS[window]).isoformat()
    rows = TelemetryRepository().get_recent_observations(limit=limit, since_iso=since_iso)
    return {
        "window": window,
        "count": len(rows),
        "observations": rows,
    }


@router.get("/analytics")
async def get_telemetry_analytics(
    window: str = Query(default="1h", pattern="^(5m|1h|6h|24h|7d)$"),
) -> Dict[str, Any]:
    return analytics_service.compute_window_analytics(window=window)


@router.websocket("/live-ws")
async def dashboard_live_websocket(websocket: WebSocket) -> None:
    await iot_ingestion_service.ws_manager.connect(websocket)
    try:
        repo = TelemetryRepository()
        obs = repo.get_latest_observation()
        if obs:
            freshness, age = compute_freshness(
                obs["observed_at"], source_mode=obs.get("source_mode", "LIVE_DEVICE")
            )
            obs["freshness"] = freshness
            obs["age_seconds"] = age
        await websocket.send_json({"event": "INITIAL_STATE", "data": obs})

        while True:
            msg = await websocket.receive_json()
            if isinstance(msg, dict) and msg.get("type") == "PING":
                await websocket.send_json({"event": "PONG", "timestamp": datetime.now(timezone.utc).isoformat()})
    except WebSocketDisconnect:
        iot_ingestion_service.ws_manager.disconnect(websocket)
    except Exception:
        iot_ingestion_service.ws_manager.disconnect(websocket)
