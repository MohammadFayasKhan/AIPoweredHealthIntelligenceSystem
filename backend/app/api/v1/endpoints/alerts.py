"""
Alert timeline, acknowledgement, and configurable threshold endpoints.
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query

from backend.app.db.repositories import AlertRepository, AuditAndSettingsRepository
from backend.app.schemas.iot import ThresholdUpdateRequest

router = APIRouter()


@router.get("")
async def list_alerts(
    limit: int = Query(default=100, ge=1, le=500),
    unacknowledged_only: bool = Query(default=False),
) -> Dict[str, Any]:
    alerts = AlertRepository().list_alerts(limit=limit, unacknowledged_only=unacknowledged_only)
    return {"count": len(alerts), "alerts": alerts}


@router.post("/{alert_id}/acknowledge")
async def acknowledge_alert(alert_id: int) -> Dict[str, Any]:
    ok = AlertRepository().acknowledge_alert(alert_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")
    AuditAndSettingsRepository().log_event("ALERT_ACKNOWLEDGED", "INFO", "alerts", f"Acknowledged alert #{alert_id}")
    return {"status": "acknowledged", "alert_id": alert_id}


@router.get("/thresholds")
async def list_thresholds() -> Dict[str, Any]:
    return {"thresholds": AlertRepository().get_thresholds()}


@router.put("/thresholds/{metric_key}")
async def update_threshold(metric_key: str, req: ThresholdUpdateRequest) -> Dict[str, Any]:
    updated = AlertRepository().update_threshold(metric_key, req.model_dump())
    if not updated:
        raise HTTPException(status_code=404, detail=f"Unknown threshold metric '{metric_key}'.")
    AuditAndSettingsRepository().log_event(
        "THRESHOLD_UPDATED", "INFO", "alerts", f"Updated thresholds for {metric_key}", req.model_dump()
    )
    return {"status": "updated", "threshold": updated}
