"""
Versioned, idempotent SQLite schema migrations.

Maintains `schema_migrations` so upgrades across versions remain deterministic
and backwards-compatible with existing local database files.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from typing import Callable, List, Tuple

from backend.app.db.engine import SQLiteEngine

logger = logging.getLogger("health_monitor.db.migrations")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _migration_001_initial_schema(conn: sqlite3.Connection) -> None:
    """Core single-user health telemetry, alerts, RAG corpus, chat, tools, and config tables."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS devices (
            device_id TEXT PRIMARY KEY,
            firmware_version TEXT NOT NULL,
            board_model TEXT NOT NULL DEFAULT 'ESP32-DevKit',
            sensors_json TEXT NOT NULL DEFAULT '[]',
            wifi_rssi_dbm INTEGER,
            ip_address TEXT,
            last_seen_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'ONLINE',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS raw_telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            device_id TEXT NOT NULL,
            recorded_at TEXT NOT NULL,
            ingested_at TEXT NOT NULL,
            ambient_temp_c REAL,
            ambient_humidity_pct REAL,
            skin_surface_temp_c REAL,
            mlx_ambient_temp_c REAL,
            heart_rate_bpm REAL,
            spo2_pct REAL,
            ir_raw INTEGER,
            red_raw INTEGER,
            perfusion_index_pct REAL,
            finger_detected INTEGER NOT NULL DEFAULT 0,
            wifi_rssi_dbm INTEGER,
            sequence_no INTEGER,
            is_simulated INTEGER NOT NULL DEFAULT 0,
            source_mode TEXT NOT NULL DEFAULT 'LIVE_DEVICE',
            raw_payload_json TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_raw_telemetry_time
            ON raw_telemetry(recorded_at DESC);
        CREATE INDEX IF NOT EXISTS idx_raw_telemetry_sim_time
            ON raw_telemetry(is_simulated, recorded_at DESC);

        CREATE TABLE IF NOT EXISTS processed_observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            raw_telemetry_id INTEGER NOT NULL UNIQUE,
            device_id TEXT NOT NULL,
            observed_at TEXT NOT NULL,
            ambient_temp_c REAL,
            ambient_humidity_pct REAL,
            skin_surface_temp_c REAL,
            heart_rate_bpm REAL,
            spo2_pct REAL,
            filtered_hr_bpm REAL,
            filtered_spo2_pct REAL,
            filtered_skin_temp_c REAL,
            signal_quality_score REAL NOT NULL DEFAULT 0.0,
            quality_flags_json TEXT NOT NULL DEFAULT '[]',
            outlier_flags_json TEXT NOT NULL DEFAULT '[]',
            missing_sensors_json TEXT NOT NULL DEFAULT '[]',
            is_simulated INTEGER NOT NULL DEFAULT 0,
            source_mode TEXT NOT NULL DEFAULT 'LIVE_DEVICE',
            observation_summary TEXT NOT NULL,
            FOREIGN KEY (raw_telemetry_id) REFERENCES raw_telemetry(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_processed_obs_time
            ON processed_observations(observed_at DESC);

        CREATE TABLE IF NOT EXISTS alert_thresholds (
            metric_key TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            unit TEXT NOT NULL,
            low_warning REAL,
            low_critical REAL,
            high_warning REAL,
            high_critical REAL,
            hysteresis_count INTEGER NOT NULL DEFAULT 2,
            enabled INTEGER NOT NULL DEFAULT 1,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            observation_id INTEGER,
            device_id TEXT NOT NULL,
            metric_key TEXT NOT NULL,
            alert_category TEXT NOT NULL,      -- DEVICE_WARNING | CLINICAL_THRESHOLD_NOTICE | URGENT_ESCALATION
            severity TEXT NOT NULL,            -- INFO | WARNING | CRITICAL
            title TEXT NOT NULL,
            message TEXT NOT NULL,
            measured_value REAL,
            threshold_value REAL,
            consecutive_breaches INTEGER NOT NULL DEFAULT 1,
            is_simulated INTEGER NOT NULL DEFAULT 0,
            acknowledged INTEGER NOT NULL DEFAULT 0,
            acknowledged_at TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (observation_id) REFERENCES processed_observations(id) ON DELETE SET NULL
        );

        CREATE INDEX IF NOT EXISTS idx_alerts_created
            ON alerts(created_at DESC);

        CREATE TABLE IF NOT EXISTS documents (
            doc_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            publisher TEXT NOT NULL,
            specialty TEXT NOT NULL,
            doc_category TEXT NOT NULL,        -- clinical_guideline | educational_reference | uploaded_document
            version TEXT NOT NULL,
            license TEXT NOT NULL,
            source_url TEXT,
            file_format TEXT NOT NULL,
            sha256 TEXT NOT NULL UNIQUE,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            ingested_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS document_chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            seq_index INTEGER NOT NULL,
            section_path TEXT NOT NULL,
            page_start INTEGER NOT NULL DEFAULT 0,
            page_end INTEGER NOT NULL DEFAULT 0,
            n_tokens INTEGER NOT NULL DEFAULT 0,
            text TEXT NOT NULL,
            embed_text TEXT NOT NULL,
            faiss_id INTEGER,
            FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_doc
            ON document_chunks(doc_id, seq_index);

        CREATE TABLE IF NOT EXISTS tool_execution_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            channel TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            arguments_json TEXT NOT NULL,
            permission_level TEXT NOT NULL,
            status TEXT NOT NULL,
            duration_ms REAL NOT NULL,
            result_summary TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS system_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            component TEXT NOT NULL,
            message TEXT NOT NULL,
            details_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_system_events_time
            ON system_events(created_at DESC);

        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )


def _migration_002_seed_defaults(conn: sqlite3.Connection) -> None:
    """Seeds evidence-informed alert thresholds and default single-user preferences."""
    now = _utc_now()
    default_thresholds = [
        ("heart_rate_bpm", "Heart Rate", "BPM", 50.0, 40.0, 110.0, 130.0, 2, 1, now),
        ("spo2_pct", "Peripheral Oxygen Saturation (SpO2)", "%", 94.0, 90.0, None, None, 2, 1, now),
        ("skin_surface_temp_c", "Skin Surface IR Temperature (Non-Core)", "°C", 31.0, 29.0, 36.2, 37.5, 3, 1, now),
        ("ambient_temp_c", "Ambient Room Temperature", "°C", 15.0, 10.0, 32.0, 38.0, 3, 1, now),
        ("ambient_humidity_pct", "Ambient Relative Humidity", "%", 25.0, 15.0, 75.0, 85.0, 3, 1, now),
    ]
    conn.executemany(
        """
        INSERT OR IGNORE INTO alert_thresholds
        (metric_key, display_name, unit, low_warning, low_critical, high_warning, high_critical, hysteresis_count, enabled, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        default_thresholds,
    )

    default_settings = [
        ("theme", '"light"', now),
        ("default_tts_voice", '"troy"', now),
        ("preferred_language", '"en"', now),
        ("telemetry_retention_days", "30", now),
    ]
    conn.executemany(
        """
        INSERT OR IGNORE INTO app_settings (key, value_json, updated_at)
        VALUES (?, ?, ?)
        """,
        default_settings,
    )


def _migration_003_add_message_speech_summary(conn: sqlite3.Connection) -> None:
    """Legacy no-op when `messages` table is absent (chat persistence removed)."""
    has_messages = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='messages'"
    ).fetchone()
    if not has_messages:
        return
    cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(messages)").fetchall()}
    if "speech_summary" not in cols:
        conn.execute("ALTER TABLE messages ADD COLUMN speech_summary TEXT")
    if "speech_summary_status" not in cols:
        conn.execute("ALTER TABLE messages ADD COLUMN speech_summary_status TEXT")
    if "speech_unavailable_reason" not in cols:
        conn.execute("ALTER TABLE messages ADD COLUMN speech_unavailable_reason TEXT")


def _migration_004_seed_tts_provider_settings(conn: sqlite3.Connection) -> None:
    """Seeds Fish Audio as default TTS provider and explicit fallback preference."""
    now = _utc_now()
    conn.executemany(
        """
        INSERT OR IGNORE INTO app_settings (key, value_json, updated_at)
        VALUES (?, ?, ?)
        """,
        [
            ("tts_provider", '"fish_audio"', now),
            ("tts_fallback_enabled", "false", now),
        ],
    )


def _migration_005_remove_chat_history_and_mock_data(conn: sqlite3.Connection) -> None:
    """Removes persisted LLM chat history tables, cleans simulated/mock telemetry, and sets Fish Audio default."""
    now = _utc_now()
    conn.executescript(
        """
        DROP TABLE IF EXISTS messages;
        DROP TABLE IF EXISTS conversations;
        DELETE FROM alerts WHERE is_simulated = 1 OR lower(device_id) LIKE '%mock%' OR lower(device_id) LIKE '%sim%';
        DELETE FROM processed_observations WHERE is_simulated = 1 OR lower(device_id) LIKE '%mock%' OR lower(device_id) LIKE '%sim%';
        DELETE FROM raw_telemetry WHERE is_simulated = 1 OR lower(device_id) LIKE '%mock%' OR lower(device_id) LIKE '%sim%';
        DELETE FROM devices WHERE lower(device_id) LIKE '%mock%' OR lower(device_id) LIKE '%sim%';
        DELETE FROM app_settings WHERE key = 'dev_simulation_active';
        """
    )
    conn.executemany(
        """
        INSERT OR REPLACE INTO app_settings (key, value_json, updated_at)
        VALUES (?, ?, ?)
        """,
        [
            ("tts_provider", '"fish_audio"', now),
            ("tts_fallback_enabled", "false", now),
            ("default_tts_voice", '"troy"', now),
            ("theme", '"light"', now),
        ],
    )


def _migration_006_enable_real_chat_history_tables(conn: sqlite3.Connection) -> None:
    """Restores real user chat history persistence tables without seeding demo/mock conversations."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL UNIQUE,
            channel TEXT NOT NULL DEFAULT 'web_chat',
            title TEXT NOT NULL DEFAULT 'New Health Conversation',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            intent TEXT,
            guardrail_status TEXT,
            citations_json TEXT NOT NULL DEFAULT '[]',
            tool_calls_json TEXT NOT NULL DEFAULT '[]',
            model_used TEXT,
            latency_ms REAL,
            speech_summary TEXT,
            speech_summary_status TEXT,
            speech_unavailable_reason TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES conversations(session_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id, id);
        """
    )


def _migration_007_vision_wellness_tables(conn: sqlite3.Connection) -> None:
    """
    Additive isolated schema for the Facial Emotion Recognition & Wellness Vision subsystem.
    Never modifies or touches existing telemetry, alert, document, or chat tables.
    """
    now = _utc_now()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS vision_consent_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            camera_enabled INTEGER NOT NULL DEFAULT 0,
            facial_analysis_consent INTEGER NOT NULL DEFAULT 0,
            temporal_analysis_consent INTEGER NOT NULL DEFAULT 0,
            posture_analysis_consent INTEGER NOT NULL DEFAULT 0,
            drowsiness_alerts_consent INTEGER NOT NULL DEFAULT 0,
            audio_alerts_consent INTEGER NOT NULL DEFAULT 0,
            local_frame_retention_enabled INTEGER NOT NULL DEFAULT 0,
            retention_hours INTEGER NOT NULL DEFAULT 24,
            paused INTEGER NOT NULL DEFAULT 0,
            purpose_disclosed INTEGER NOT NULL DEFAULT 1,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS vision_observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            source_type TEXT NOT NULL,
            camera_device_id TEXT,
            observed_at TEXT NOT NULL,
            face_detected INTEGER NOT NULL DEFAULT 0,
            face_count INTEGER NOT NULL DEFAULT 0,
            quality_score REAL NOT NULL DEFAULT 0.0,
            quality_flags_json TEXT NOT NULL DEFAULT '[]',
            predicted_expression TEXT,
            expression_probs_json TEXT NOT NULL DEFAULT '{}',
            confidence REAL,
            temporal_window_size INTEGER NOT NULL DEFAULT 0,
            temporal_model_used TEXT,
            temporal_expression TEXT,
            temporal_confidence REAL,
            ear_value REAL,
            left_ear REAL,
            right_ear REAL,
            drowsiness_state TEXT NOT NULL DEFAULT 'unavailable',
            drowsiness_duration_s REAL NOT NULL DEFAULT 0.0,
            posture_cue TEXT,
            posture_confidence REAL,
            eye_region_cue TEXT,
            model_versions_json TEXT NOT NULL DEFAULT '{}',
            correlated_hr_bpm REAL,
            correlated_skin_temp_c REAL,
            correlated_ambient_temp_c REAL,
            correlated_ambient_humidity_pct REAL,
            sensor_sync_delta_s REAL,
            processing_provenance TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_vision_obs_time
            ON vision_observations(observed_at DESC);
        CREATE INDEX IF NOT EXISTS idx_vision_obs_expires
            ON vision_observations(expires_at);

        CREATE TABLE IF NOT EXISTS vision_checkins (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            observed_at TEXT NOT NULL,
            self_reported_mood TEXT NOT NULL,
            self_reported_fatigue INTEGER NOT NULL,
            self_reported_stress INTEGER NOT NULL,
            notes TEXT,
            linked_observation_id INTEGER,
            expires_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS vision_recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            workflow_run_id TEXT NOT NULL UNIQUE,
            session_id TEXT NOT NULL,
            observation_id INTEGER,
            aggregated_expression TEXT,
            expression_confidence REAL,
            drowsiness_state TEXT,
            posture_cue TEXT,
            interruption_allowed INTEGER NOT NULL DEFAULT 0,
            interruption_reason TEXT NOT NULL,
            reasoning_summary TEXT NOT NULL,
            recommendations_json TEXT NOT NULL DEFAULT '[]',
            approved_action_type TEXT,
            approved_action_status TEXT NOT NULL DEFAULT 'pending_approval',
            user_feedback TEXT,
            model_used TEXT,
            rag_citations_json TEXT NOT NULL DEFAULT '[]',
            expires_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_vision_rec_created
            ON vision_recommendations(created_at DESC);

        CREATE TABLE IF NOT EXISTS vision_workflow_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            workflow_run_id TEXT NOT NULL,
            node_name TEXT NOT NULL,
            status TEXT NOT NULL,
            details_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_vision_wf_run
            ON vision_workflow_events(workflow_run_id, id);
        """
    )
    conn.execute(
        """
        INSERT OR IGNORE INTO vision_consent_state
        (id, camera_enabled, facial_analysis_consent, temporal_analysis_consent,
         posture_analysis_consent, drowsiness_alerts_consent, audio_alerts_consent,
         local_frame_retention_enabled, retention_hours, paused, purpose_disclosed, updated_at)
        VALUES (1, 0, 0, 0, 0, 0, 0, 0, 24, 0, 1, ?)
        """,
        (now,),
    )


MIGRATIONS: List[Tuple[int, str, Callable[[sqlite3.Connection], None]]] = [
    (1, "initial_schema", _migration_001_initial_schema),
    (2, "seed_default_thresholds_and_settings", _migration_002_seed_defaults),
    (3, "add_message_speech_summary", _migration_003_add_message_speech_summary),
    (4, "seed_tts_provider_settings", _migration_004_seed_tts_provider_settings),
    (5, "remove_chat_history_and_mock_data", _migration_005_remove_chat_history_and_mock_data),
    (6, "enable_real_chat_history_tables", _migration_006_enable_real_chat_history_tables),
    (7, "vision_wellness_tables", _migration_007_vision_wellness_tables),
]


def run_migrations(engine: SQLiteEngine) -> List[int]:
    """Applies all pending SQLite schema migrations atomically and returns applied versions."""
    applied_now: List[int] = []
    with engine.transaction() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL
            );
            """
        )
        rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
        already_applied = {int(r["version"]) for r in rows}

        for version, name, fn in MIGRATIONS:
            if version in already_applied:
                continue
            logger.info("Applying SQLite migration v%d: %s", version, name)
            fn(conn)
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (version, name, _utc_now()),
            )
            applied_now.append(version)

    return applied_now
