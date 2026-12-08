"""Tests for SQLite migrations, transactional writes, backup/restore, and retention pruning."""

from pathlib import Path

from backend.app.db.backup import create_backup, list_backups, prune_retention, restore_backup
from backend.app.db.engine import SQLiteEngine
from backend.app.db.migrations import MIGRATIONS, run_migrations
from backend.app.db.repositories import AuditAndSettingsRepository, TelemetryRepository


def test_migrations_are_idempotent(tmp_path: Path):
    eng = SQLiteEngine(db_path=tmp_path / "mig.db")
    first = run_migrations(eng)
    second = run_migrations(eng)
    assert len(first) == len(MIGRATIONS)
    assert second == []


def test_backup_restore_and_retention(tmp_path: Path):
    eng = SQLiteEngine(db_path=tmp_path / "main.db")
    run_migrations(eng)
    backup_dir = tmp_path / "backups"

    settings_repo = AuditAndSettingsRepository(eng)
    settings_repo.set_setting("theme", "dark")

    snap = create_backup(label="unit", engine=eng, backup_dir=backup_dir)
    assert Path(snap["path"]).exists()
    assert len(list_backups(backup_dir)) == 1

    # Mutate setting after backup, then restore
    settings_repo.set_setting("theme", "light")
    assert settings_repo.get_all_settings()["theme"] == "light"

    restore_info = restore_backup(snap["filename"], engine=eng, backup_dir=backup_dir)
    assert restore_info["restored_from"] == snap["filename"]
    assert settings_repo.get_all_settings()["theme"] == "dark"

    # Insert an old telemetry row and prune retention
    tel_repo = TelemetryRepository(eng)
    tel_repo.insert_telemetry_pair(
        raw_record={
            "device_id": "esp32-old",
            "recorded_at": "2020-01-01T00:00:00+00:00",
            "ingested_at": "2020-01-01T00:00:00+00:00",
            "raw_payload": {"device_id": "esp32-old"},
        },
        processed_record={
            "device_id": "esp32-old",
            "observed_at": "2020-01-01T00:00:00+00:00",
            "observation_summary": "old",
        },
    )
    pruned = prune_retention(30, engine=eng)
    assert pruned["deleted_raw_telemetry"] == 1
    assert pruned["deleted_observations"] == 1
