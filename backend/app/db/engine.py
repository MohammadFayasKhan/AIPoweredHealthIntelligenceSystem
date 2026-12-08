"""
Thread-safe SQLite database engine with WAL mode, foreign-key enforcement,
and explicit transactional write blocks.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from backend.app.config import settings


class SQLiteEngine:
    """Manages local SQLite connections safely across FastAPI worker threads."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.sqlite_db_file
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            isolation_level=None,  # Explicit transaction control
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Provides an exclusive, atomic transaction block."""
        with self._lock:
            conn = self.connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    @contextmanager
    def read_only(self) -> Iterator[sqlite3.Connection]:
        """Provides a connection for read queries."""
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()


_default_engine: SQLiteEngine | None = None


def get_engine() -> SQLiteEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = SQLiteEngine()
    return _default_engine


def set_engine(engine: SQLiteEngine) -> None:
    """Replaces the module-level engine (primarily used by isolated test fixtures)."""
    global _default_engine
    _default_engine = engine
