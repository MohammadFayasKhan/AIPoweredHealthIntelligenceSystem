"""
Single-user settings, SQLite backup/restore, and retention control endpoints.
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.db.backup import create_backup, list_backups, prune_retention, restore_backup
from backend.app.db.repositories import AuditAndSettingsRepository

router = APIRouter()


class SettingsUpdateRequest(BaseModel):
    theme: str | None = Field(default=None, pattern="^(system|light|dark)$")
    tts_provider: str | None = Field(default=None, pattern="^(groq|fish_audio)$")
    tts_fallback_enabled: bool | None = None
    default_tts_voice: str | None = Field(default=None, pattern="^(troy|autumn|diana|hannah|austin|daniel)$")
    fish_tts_reference_id: str | None = Field(default=None, max_length=64)
    preferred_language: str | None = None
    telemetry_retention_days: int | None = Field(default=None, ge=1, le=3650)


class BackupRequest(BaseModel):
    label: str = Field(default="manual", max_length=40)


class RestoreRequest(BaseModel):
    filename: str = Field(..., min_length=3, max_length=120)


class RetentionPruneRequest(BaseModel):
    retention_days: int = Field(default=30, ge=1, le=3650)


@router.get("/settings")
async def get_settings() -> Dict[str, Any]:
    return {"settings": AuditAndSettingsRepository().get_all_settings()}


@router.put("/settings")
async def update_settings(req: SettingsUpdateRequest) -> Dict[str, Any]:
    repo = AuditAndSettingsRepository()
    for k, v in req.model_dump(exclude_none=True).items():
        repo.set_setting(k, v)
    return {"status": "updated", "settings": repo.get_all_settings()}


@router.get("/admin/backups")
async def get_backups() -> Dict[str, Any]:
    items = list_backups()
    return {"count": len(items), "backups": items}


@router.post("/admin/backup")
async def run_backup(req: BackupRequest) -> Dict[str, Any]:
    info = create_backup(label=req.label)
    AuditAndSettingsRepository().log_event("DB_BACKUP", "INFO", "sqlite", f"Created backup {info['filename']}")
    return {"status": "backed_up", "backup": info}


@router.post("/admin/restore")
async def run_restore(req: RestoreRequest) -> Dict[str, Any]:
    try:
        info = restore_backup(req.filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    AuditAndSettingsRepository().log_event("DB_RESTORE", "WARNING", "sqlite", f"Restored DB from {req.filename}")
    return {"status": "restored", **info}


@router.post("/admin/retention/prune")
async def run_retention_prune(req: RetentionPruneRequest) -> Dict[str, Any]:
    res = prune_retention(req.retention_days)
    AuditAndSettingsRepository().log_event("RETENTION_PRUNE", "INFO", "sqlite", f"Pruned records older than {req.retention_days}d", res)
    return {"status": "pruned", **res}
