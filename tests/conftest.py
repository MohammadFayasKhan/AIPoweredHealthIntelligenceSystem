"""
Isolated PyTest fixtures using temporary SQLite DBs and temporary FAISS directories
so tests never pollute production state in `data/sqlite/` or `data/faiss/`.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from backend.app.db.engine import SQLiteEngine, set_engine
from backend.app.db.migrations import run_migrations
from backend.app.db.repositories import (
    AlertRepository,
    AuditAndSettingsRepository,
    DocumentRepository,
    TelemetryRepository,
)
from backend.app.rag.vector_store import FaissVectorStore
from backend.app.services.alert_engine import AlertEngine
from backend.app.services.iot_ingestion import IoTIngestionService


@pytest.fixture
def temp_engine(tmp_path: Path):
    db_file = tmp_path / "test_health.db"
    eng = SQLiteEngine(db_path=db_file)
    run_migrations(eng)
    prev_engine = eng
    set_engine(eng)
    yield eng
    set_engine(prev_engine)


@pytest.fixture
def isolated_iot_service(temp_engine: SQLiteEngine) -> IoTIngestionService:
    tel_repo = TelemetryRepository(temp_engine)
    alert_repo = AlertRepository(temp_engine)
    audit_repo = AuditAndSettingsRepository(temp_engine)
    alert_engine = AlertEngine(alert_repo)
    return IoTIngestionService(
        telemetry_repo=tel_repo,
        alert_engine=alert_engine,
        audit_repo=audit_repo,
    )


@pytest.fixture
def isolated_faiss_store(tmp_path: Path, temp_engine: SQLiteEngine) -> FaissVectorStore:
    return FaissVectorStore(
        index_path=tmp_path / "test.index",
        meta_path=tmp_path / "test_meta.json",
        doc_repo=DocumentRepository(temp_engine),
    )
