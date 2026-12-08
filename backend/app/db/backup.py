"""
Online SQLite backup, restore verification, and retention pruning services.
"""

from __future__ import annotations

import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

from backend.app.config import settings
from backend.app.db.engine import SQLiteEngine, get_engine
from backend.app.db.migrations import run_migrations


def create_backup(label: str = "manual", engine: SQLiteEngine | None = None, backup_dir: Path | None = None) -> Dict[str, Any]:
    """Creates a consistent snapshot using SQLite's online backup API."""
    eng = engine or get_engine()
    target_dir = backup_dir or settings.sqlite_backup_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_label = "".join(ch for ch in label if ch.isalnum() or ch in ("-", "_")) or "manual"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"health_monitor_{stamp}_{safe_label}.db"
    dest_path = target_dir / filename

    src = eng.connect()
    dst = sqlite3.connect(str(dest_path))
    try:
        src.backup(dst)
        dst.commit()
    finally:
        dst.close()
        src.close()

    size_bytes = dest_path.stat().st_size
    return {
        "filename": filename,
        "path": str(dest_path),
        "size_bytes": size_bytes,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def list_backups(backup_dir: Path | None = None) -> List[Dict[str, Any]]:
    target_dir = backup_dir or settings.sqlite_backup_dir
    if not target_dir.exists():
        return []
    items: List[Dict[str, Any]] = []
    for f in sorted(target_dir.glob("*.db"), key=lambda p: p.stat().st_mtime, reverse=True):
        st = f.stat()
        items.append(
            {
                "filename": f.name,
                "size_bytes": st.st_size,
                "modified_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    return items


def restore_backup(filename: str, engine: SQLiteEngine | None = None, backup_dir: Path | None = None) -> Dict[str, Any]:
    """Validates and restores an existing SQLite backup file atomically."""
    eng = engine or get_engine()
    target_dir = backup_dir or settings.sqlite_backup_dir
    safe_name = Path(filename).name
    src_path = target_dir / safe_name

    if not src_path.exists() or not src_path.is_file():
        raise FileNotFoundError(f"Backup file not found: {safe_name}")

    # Integrity check before replacing active DB
    check_conn = sqlite3.connect(str(src_path))
    try:
        res = check_conn.execute("PRAGMA integrity_check;").fetchone()
        if not res or res[0] != "ok":
            raise ValueError(f"Backup failed SQLite integrity_check: {res}")
    finally:
        check_conn.close()

    # Safety snapshot of current DB prior to restore
    pre_restore = create_backup(label="pre_restore", engine=eng, backup_dir=target_dir)

    with eng._lock:
        shutil.copy2(src_path, eng.db_path)
        # Remove stale WAL/SHM sidecar files so restored main DB opens cleanly
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(eng.db_path) + suffix)
            if sidecar.exists():
                sidecar.unlink()
        run_migrations(eng)

    return {
        "restored_from": safe_name,
        "pre_restore_snapshot": pre_restore["filename"],
        "restored_at": datetime.now(timezone.utc).isoformat(),
    }


def prune_retention(retention_days: int, engine: SQLiteEngine | None = None) -> Dict[str, int]:
    """Deletes telemetry and event records older than `retention_days`."""
    if retention_days < 1:
        raise ValueError("retention_days must be >= 1")
    eng = engine or get_engine()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()

    with eng.transaction() as conn:
        obs_del = conn.execute(
            "DELETE FROM processed_observations WHERE observed_at < ?", (cutoff,)
        ).rowcount
        raw_del = conn.execute(
            "DELETE FROM raw_telemetry WHERE recorded_at < ?", (cutoff,)
        ).rowcount
        ev_del = conn.execute(
            "DELETE FROM system_events WHERE created_at < ?", (cutoff,)
        ).rowcount
        tool_del = conn.execute(
            "DELETE FROM tool_execution_logs WHERE created_at < ?", (cutoff,)
        ).rowcount

    return {
        "retention_days": retention_days,
        "deleted_observations": obs_del,
        "deleted_raw_telemetry": raw_del,
        "deleted_system_events": ev_del,
        "deleted_tool_logs": tool_del,
    }
