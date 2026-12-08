"""
Typed SQLite repositories separating raw telemetry, derived observations,
alerts, medical documents, conversations, tool audit logs, and system settings.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.app.config import settings
from backend.app.db.engine import SQLiteEngine, get_engine


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class _BaseRepo:
    def __init__(self, engine: SQLiteEngine | None = None) -> None:
        self._engine = engine

    @property
    def engine(self) -> SQLiteEngine:
        return self._engine or get_engine()


class TelemetryRepository(_BaseRepo):

    def upsert_device(
        self,
        device_id: str,
        firmware_version: str,
        board_model: str,
        sensors: List[str],
        wifi_rssi_dbm: Optional[int],
        ip_address: Optional[str],
        status: str = "ONLINE",
    ) -> None:
        now = utc_now_iso()
        with self.engine.transaction() as conn:
            conn.execute(
                """
                INSERT INTO devices
                (device_id, firmware_version, board_model, sensors_json, wifi_rssi_dbm, ip_address, last_seen_at, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(device_id) DO UPDATE SET
                    firmware_version = excluded.firmware_version,
                    board_model = excluded.board_model,
                    sensors_json = excluded.sensors_json,
                    wifi_rssi_dbm = excluded.wifi_rssi_dbm,
                    ip_address = excluded.ip_address,
                    last_seen_at = excluded.last_seen_at,
                    status = excluded.status
                """,
                (
                    device_id,
                    firmware_version,
                    board_model,
                    json.dumps(sensors),
                    wifi_rssi_dbm,
                    ip_address,
                    now,
                    status,
                    now,
                ),
            )

    def get_devices(self) -> List[Dict[str, Any]]:
        now = datetime.now(timezone.utc)
        with self.engine.read_only() as conn:
            rows = conn.execute("SELECT * FROM devices ORDER BY last_seen_at DESC").fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["sensors"] = json.loads(item.pop("sensors_json", "[]"))
                age_sec: Optional[float] = None
                verified_state = "OFFLINE"
                connected = False
                last_seen = item.get("last_seen_at")
                if last_seen:
                    try:
                        dt = datetime.fromisoformat(str(last_seen).replace("Z", "+00:00"))
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        age_sec = round(max(0.0, (now - dt).total_seconds()), 1)
                        if age_sec < 15.0:
                            verified_state = "ONLINE"
                            connected = True
                        elif age_sec <= settings.IOT_STALE_AFTER_SECONDS:
                            verified_state = "RECENT"
                            connected = True
                        elif age_sec <= settings.IOT_OFFLINE_AFTER_SECONDS:
                            verified_state = "STALE"
                        else:
                            verified_state = "OFFLINE"
                    except Exception:
                        verified_state = "OFFLINE"
                item["status"] = verified_state
                item["connection_state"] = verified_state
                item["connected"] = connected
                item["last_seen_age_seconds"] = age_sec
                out.append(item)
            return out

    def insert_telemetry_pair(
        self,
        raw_record: Dict[str, Any],
        processed_record: Dict[str, Any],
    ) -> int:
        """Atomically writes raw ESP32 payload and derived processed observation."""
        with self.engine.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO raw_telemetry (
                    device_id, recorded_at, ingested_at, ambient_temp_c, ambient_humidity_pct,
                    skin_surface_temp_c, mlx_ambient_temp_c, heart_rate_bpm, spo2_pct,
                    ir_raw, red_raw, perfusion_index_pct, finger_detected, wifi_rssi_dbm,
                    sequence_no, is_simulated, source_mode, raw_payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    raw_record["device_id"],
                    raw_record["recorded_at"],
                    raw_record["ingested_at"],
                    raw_record.get("ambient_temp_c"),
                    raw_record.get("ambient_humidity_pct"),
                    raw_record.get("skin_surface_temp_c"),
                    raw_record.get("mlx_ambient_temp_c"),
                    raw_record.get("heart_rate_bpm"),
                    raw_record.get("spo2_pct"),
                    raw_record.get("ir_raw"),
                    raw_record.get("red_raw"),
                    raw_record.get("perfusion_index_pct"),
                    1 if raw_record.get("finger_detected") else 0,
                    raw_record.get("wifi_rssi_dbm"),
                    raw_record.get("sequence_no"),
                    1 if raw_record.get("is_simulated") else 0,
                    raw_record.get("source_mode", "LIVE_DEVICE"),
                    json.dumps(raw_record["raw_payload"]),
                ),
            )
            raw_id = int(cur.lastrowid)

            cur2 = conn.execute(
                """
                INSERT INTO processed_observations (
                    raw_telemetry_id, device_id, observed_at, ambient_temp_c, ambient_humidity_pct,
                    skin_surface_temp_c, heart_rate_bpm, spo2_pct, filtered_hr_bpm,
                    filtered_spo2_pct, filtered_skin_temp_c, signal_quality_score,
                    quality_flags_json, outlier_flags_json, missing_sensors_json,
                    is_simulated, source_mode, observation_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    raw_id,
                    processed_record["device_id"],
                    processed_record["observed_at"],
                    processed_record.get("ambient_temp_c"),
                    processed_record.get("ambient_humidity_pct"),
                    processed_record.get("skin_surface_temp_c"),
                    processed_record.get("heart_rate_bpm"),
                    processed_record.get("spo2_pct"),
                    processed_record.get("filtered_hr_bpm"),
                    processed_record.get("filtered_spo2_pct"),
                    processed_record.get("filtered_skin_temp_c"),
                    processed_record.get("signal_quality_score", 0.0),
                    json.dumps(processed_record.get("quality_flags", [])),
                    json.dumps(processed_record.get("outlier_flags", [])),
                    json.dumps(processed_record.get("missing_sensors", [])),
                    1 if processed_record.get("is_simulated") else 0,
                    processed_record.get("source_mode", "LIVE_DEVICE"),
                    processed_record["observation_summary"],
                ),
            )
            return int(cur2.lastrowid)

    def _hydrate_observation(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["is_simulated"] = bool(d["is_simulated"])
        d["quality_flags"] = json.loads(d.pop("quality_flags_json", "[]"))
        d["outlier_flags"] = json.loads(d.pop("outlier_flags_json", "[]"))
        d["missing_sensors"] = json.loads(d.pop("missing_sensors_json", "[]"))
        return d

    def get_latest_observation(self) -> Optional[Dict[str, Any]]:
        with self.engine.read_only() as conn:
            row = conn.execute(
                "SELECT * FROM processed_observations WHERE is_simulated = 0 ORDER BY observed_at DESC, id DESC LIMIT 1"
            ).fetchone()
            return self._hydrate_observation(row) if row else None

    def get_recent_observations(
        self,
        limit: int = 120,
        since_iso: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        clauses = ["is_simulated = 0"]
        params: List[Any] = []
        if since_iso:
            clauses.append("observed_at >= ?")
            params.append(since_iso)
        where = f"WHERE {' AND '.join(clauses)}"
        sql = f"SELECT * FROM processed_observations {where} ORDER BY observed_at DESC, id DESC LIMIT ?"
        params.append(limit)
        with self.engine.read_only() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._hydrate_observation(r) for r in reversed(rows)]


class AlertRepository(_BaseRepo):

    def get_thresholds(self) -> List[Dict[str, Any]]:
        with self.engine.read_only() as conn:
            rows = conn.execute("SELECT * FROM alert_thresholds ORDER BY metric_key ASC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["enabled"] = bool(d["enabled"])
                out.append(d)
            return out

    def update_threshold(self, metric_key: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        now = utc_now_iso()
        with self.engine.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM alert_thresholds WHERE metric_key = ?", (metric_key,)
            ).fetchone()
            if not existing:
                return None
            conn.execute(
                """
                UPDATE alert_thresholds
                SET low_warning = ?, low_critical = ?, high_warning = ?, high_critical = ?,
                    hysteresis_count = ?, enabled = ?, updated_at = ?
                WHERE metric_key = ?
                """,
                (
                    updates.get("low_warning", existing["low_warning"]),
                    updates.get("low_critical", existing["low_critical"]),
                    updates.get("high_warning", existing["high_warning"]),
                    updates.get("high_critical", existing["high_critical"]),
                    updates.get("hysteresis_count", existing["hysteresis_count"]),
                    1 if updates.get("enabled", bool(existing["enabled"])) else 0,
                    now,
                    metric_key,
                ),
            )
            row = conn.execute(
                "SELECT * FROM alert_thresholds WHERE metric_key = ?", (metric_key,)
            ).fetchone()
            d = dict(row)
            d["enabled"] = bool(d["enabled"])
            return d

    def insert_alert(self, alert: Dict[str, Any]) -> int:
        with self.engine.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts (
                    observation_id, device_id, metric_key, alert_category, severity,
                    title, message, measured_value, threshold_value,
                    consecutive_breaches, is_simulated, acknowledged, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    alert.get("observation_id"),
                    alert["device_id"],
                    alert["metric_key"],
                    alert["alert_category"],
                    alert["severity"],
                    alert["title"],
                    alert["message"],
                    alert.get("measured_value"),
                    alert.get("threshold_value"),
                    alert.get("consecutive_breaches", 1),
                    1 if alert.get("is_simulated") else 0,
                    alert.get("created_at") or utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def list_alerts(self, limit: int = 100, unacknowledged_only: bool = False) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM alerts"
        if unacknowledged_only:
            sql += " WHERE acknowledged = 0"
        sql += " ORDER BY id DESC LIMIT ?"
        with self.engine.read_only() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["is_simulated"] = bool(d["is_simulated"])
                d["acknowledged"] = bool(d["acknowledged"])
                out.append(d)
            return out

    def acknowledge_alert(self, alert_id: int) -> bool:
        with self.engine.transaction() as conn:
            cur = conn.execute(
                "UPDATE alerts SET acknowledged = 1, acknowledged_at = ? WHERE id = ?",
                (utc_now_iso(), alert_id),
            )
            return cur.rowcount > 0


class DocumentRepository(_BaseRepo):

    def get_by_sha256(self, sha256: str) -> Optional[Dict[str, Any]]:
        with self.engine.read_only() as conn:
            row = conn.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
            return dict(row) if row else None

    def upsert_document_and_chunks(
        self, doc: Dict[str, Any], chunks: List[Dict[str, Any]]
    ) -> None:
        with self.engine.transaction() as conn:
            conn.execute("DELETE FROM document_chunks WHERE doc_id = ?", (doc["doc_id"],))
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, title, publisher, specialty, doc_category, version,
                    license, source_url, file_format, sha256, chunk_count, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title = excluded.title,
                    publisher = excluded.publisher,
                    specialty = excluded.specialty,
                    doc_category = excluded.doc_category,
                    version = excluded.version,
                    license = excluded.license,
                    source_url = excluded.source_url,
                    file_format = excluded.file_format,
                    sha256 = excluded.sha256,
                    chunk_count = excluded.chunk_count,
                    ingested_at = excluded.ingested_at
                """,
                (
                    doc["doc_id"],
                    doc["title"],
                    doc["publisher"],
                    doc["specialty"],
                    doc["doc_category"],
                    doc["version"],
                    doc["license"],
                    doc.get("source_url", ""),
                    doc["file_format"],
                    doc["sha256"],
                    len(chunks),
                    doc.get("ingested_at") or utc_now_iso(),
                ),
            )
            conn.executemany(
                """
                INSERT INTO document_chunks (
                    chunk_id, doc_id, seq_index, section_path, page_start,
                    page_end, n_tokens, text, embed_text, faiss_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["chunk_id"],
                        doc["doc_id"],
                        c["seq_index"],
                        c["section_path"],
                        c.get("page_start", 0),
                        c.get("page_end", 0),
                        c.get("n_tokens", 0),
                        c["text"],
                        c["embed_text"],
                        c.get("faiss_id"),
                    )
                    for c in chunks
                ],
            )

    def list_documents(self) -> List[Dict[str, Any]]:
        with self.engine.read_only() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY ingested_at DESC").fetchall()
            return [dict(r) for r in rows]

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.read_only() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            return dict(row) if row else None

    def get_chunks_for_doc(self, doc_id: str) -> List[Dict[str, Any]]:
        with self.engine.read_only() as conn:
            rows = conn.execute(
                "SELECT * FROM document_chunks WHERE doc_id = ? ORDER BY seq_index ASC",
                (doc_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_all_chunks_joined(self) -> List[Dict[str, Any]]:
        with self.engine.read_only() as conn:
            rows = conn.execute(
                """
                SELECT c.*, d.title, d.publisher, d.specialty, d.doc_category, d.version, d.license
                FROM document_chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                ORDER BY c.doc_id ASC, c.seq_index ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def update_faiss_ids(self, mappings: List[tuple[int, str]]) -> None:
        with self.engine.transaction() as conn:
            conn.executemany(
                "UPDATE document_chunks SET faiss_id = ? WHERE chunk_id = ?",
                mappings,
            )

    def delete_document(self, doc_id: str) -> bool:
        with self.engine.transaction() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0


class AuditAndSettingsRepository(_BaseRepo):

    def log_tool_execution(
        self,
        session_id: Optional[str],
        channel: str,
        tool_name: str,
        arguments: Dict[str, Any],
        permission_level: str,
        status: str,
        duration_ms: float,
        result_summary: str,
    ) -> int:
        with self.engine.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO tool_execution_logs (
                    session_id, channel, tool_name, arguments_json, permission_level,
                    status, duration_ms, result_summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    channel,
                    tool_name,
                    json.dumps(arguments),
                    permission_level,
                    status,
                    duration_ms,
                    result_summary[:1000],
                    utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def list_tool_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.engine.read_only() as conn:
            rows = conn.execute(
                "SELECT * FROM tool_execution_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["arguments"] = json.loads(d.pop("arguments_json", "{}"))
                out.append(d)
            return out

    def log_event(
        self,
        event_type: str,
        severity: str,
        component: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> int:
        with self.engine.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO system_events (event_type, severity, component, message, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (event_type, severity, component, message, json.dumps(details or {}), utc_now_iso()),
            )
            return int(cur.lastrowid)

    def list_events(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.engine.read_only() as conn:
            rows = conn.execute(
                "SELECT * FROM system_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["details"] = json.loads(d.pop("details_json", "{}"))
                out.append(d)
            return out

    def get_all_settings(self) -> Dict[str, Any]:
        with self.engine.read_only() as conn:
            rows = conn.execute("SELECT key, value_json FROM app_settings").fetchall()
            return {r["key"]: json.loads(r["value_json"]) for r in rows}

    def set_setting(self, key: str, value: Any) -> None:
        with self.engine.transaction() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), utc_now_iso()),
            )


class ConversationRepository(_BaseRepo):
    """Persists genuine user chat conversations and supports solo and full deletion."""

    def create_session(
        self,
        session_id: Optional[str] = None,
        channel: str = "web_chat",
        title: str = "New Health Conversation",
    ) -> Dict[str, Any]:
        sid = session_id or f"sess-{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.engine.transaction() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO conversations (session_id, channel, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (sid, channel, title[:120], now, now),
            )
            row = conn.execute(
                "SELECT * FROM conversations WHERE session_id = ?", (sid,)
            ).fetchone()
            return dict(row) if row else {"session_id": sid, "channel": channel, "title": title}

    def ensure_session(
        self,
        session_id: str,
        channel: str = "web_chat",
        title: Optional[str] = None,
    ) -> None:
        self.create_session(
            session_id=session_id,
            channel=channel,
            title=title or "New Health Conversation",
        )

    def update_session_title(self, session_id: str, title: str) -> None:
        clean = " ".join(str(title or "").split()).strip()[:80]
        if not clean:
            return
        with self.engine.transaction() as conn:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE session_id = ?",
                (clean, utc_now_iso(), session_id),
            )

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        intent: Optional[str] = None,
        guardrail_status: Optional[str] = None,
        citations: Optional[List[Dict[str, Any]]] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        model_used: Optional[str] = None,
        latency_ms: Optional[float] = None,
        speech_summary: Optional[str] = None,
        speech_summary_status: Optional[str] = None,
        speech_unavailable_reason: Optional[str] = None,
    ) -> int:
        now = utc_now_iso()
        with self.engine.transaction() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO conversations (session_id, channel, title, created_at, updated_at)
                VALUES (?, 'web_chat', 'New Health Conversation', ?, ?)
                """,
                (session_id, now, now),
            )
            cur = conn.execute(
                """
                INSERT INTO messages (
                    session_id, role, content, intent, guardrail_status,
                    citations_json, tool_calls_json, model_used, latency_ms,
                    speech_summary, speech_summary_status, speech_unavailable_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    intent,
                    guardrail_status,
                    json.dumps(citations or []),
                    json.dumps(tool_calls or []),
                    model_used,
                    latency_ms,
                    speech_summary,
                    speech_summary_status,
                    speech_unavailable_reason,
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            return int(cur.lastrowid)

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.engine.read_only() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.*,
                    COUNT(m.id) AS message_count,
                    (
                        SELECT m2.content
                        FROM messages m2
                        WHERE m2.session_id = c.session_id
                        ORDER BY m2.id DESC
                        LIMIT 1
                    ) AS last_message
                FROM conversations c
                LEFT JOIN messages m ON m.session_id = c.session_id
                GROUP BY c.session_id
                ORDER BY c.updated_at DESC, c.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                preview = str(d.pop("last_message", "") or "").strip().replace("\n", " ")
                d["preview"] = preview[:110]
                out.append(d)
            return out

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.read_only() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE session_id = ?", (session_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_session_messages(self, session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        with self.engine.read_only() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY id ASC LIMIT ?",
                (session_id, limit),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["citations"] = json.loads(d.pop("citations_json", "[]"))
                d["tool_calls"] = json.loads(d.pop("tool_calls_json", "[]"))
                out.append(d)
            return out

    def delete_session(self, session_id: str) -> bool:
        with self.engine.transaction() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cur = conn.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
            return cur.rowcount > 0

    def delete_all_sessions(self) -> int:
        with self.engine.transaction() as conn:
            conn.execute("DELETE FROM messages")
            cur = conn.execute("DELETE FROM conversations")
            return int(cur.rowcount)
