"""
Isolated SQLite repository for Health Vision consent, observations, check-ins,
6-agent recommendations, workflow audit events, and 24-hour privacy retention.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from backend.app.db.repositories import _BaseRepo, utc_now_iso
from backend.app.vision.schemas import (
    FER_DISCLAIMER,
    VisionCheckinRecord,
    VisionConsentState,
    VisionConsentUpdate,
    VisionObservationRecord,
    VisionRecommendationRecord,
    VisionWorkflowEventRecord,
    WellnessSuggestionItem,
)


def _expires_iso(hours: int = 24) -> str:
    clamped = max(1, min(24, int(hours or 24)))
    return (datetime.now(timezone.utc) + timedelta(hours=clamped)).isoformat()


class VisionRepository(_BaseRepo):
    """CRUD wrapper exclusively over `vision_*` tables."""

    def purge_expired(self, now_iso: Optional[str] = None) -> Dict[str, int]:
        cutoff = now_iso or utc_now_iso()
        with self.engine.transaction() as conn:
            obs_cur = conn.execute(
                "DELETE FROM vision_observations WHERE expires_at <= ?", (cutoff,)
            )
            chk_cur = conn.execute(
                "DELETE FROM vision_checkins WHERE expires_at <= ?", (cutoff,)
            )
            rec_cur = conn.execute(
                "DELETE FROM vision_recommendations WHERE expires_at <= ?", (cutoff,)
            )
            return {
                "observations_deleted": obs_cur.rowcount,
                "checkins_deleted": chk_cur.rowcount,
                "recommendations_deleted": rec_cur.rowcount,
            }

    def wipe_all_observations(self) -> Dict[str, int]:
        """Immediate user-initiated wipe of all vision observations, check-ins, and recommendations."""
        with self.engine.transaction() as conn:
            obs_cur = conn.execute("DELETE FROM vision_observations")
            chk_cur = conn.execute("DELETE FROM vision_checkins")
            rec_cur = conn.execute("DELETE FROM vision_recommendations")
            evt_cur = conn.execute("DELETE FROM vision_workflow_events")
            return {
                "observations_deleted": obs_cur.rowcount,
                "checkins_deleted": chk_cur.rowcount,
                "recommendations_deleted": rec_cur.rowcount,
                "workflow_events_deleted": evt_cur.rowcount,
            }

    def get_consent(self) -> VisionConsentState:
        with self.engine.read_only() as conn:
            row = conn.execute("SELECT * FROM vision_consent_state WHERE id = 1").fetchone()
            if row is None:
                return VisionConsentState(updated_at=utc_now_iso())
            return VisionConsentState(
                camera_enabled=bool(row["camera_enabled"]),
                facial_analysis_consent=bool(row["facial_analysis_consent"]),
                temporal_analysis_consent=bool(row["temporal_analysis_consent"]),
                posture_analysis_consent=bool(row["posture_analysis_consent"]),
                drowsiness_alerts_consent=bool(row["drowsiness_alerts_consent"]),
                audio_alerts_consent=bool(row["audio_alerts_consent"]),
                local_frame_retention_enabled=bool(row["local_frame_retention_enabled"]),
                retention_hours=int(row["retention_hours"]),
                paused=bool(row["paused"]),
                purpose_disclosed=bool(row["purpose_disclosed"]),
                updated_at=row["updated_at"],
            )

    def update_consent(self, patch: VisionConsentUpdate) -> VisionConsentState:
        current = self.get_consent()
        data = current.model_dump()
        for key, value in patch.model_dump(exclude_none=True).items():
            data[key] = value
        now = utc_now_iso()
        with self.engine.transaction() as conn:
            conn.execute(
                """
                INSERT INTO vision_consent_state
                (id, camera_enabled, facial_analysis_consent, temporal_analysis_consent,
                 posture_analysis_consent, drowsiness_alerts_consent, audio_alerts_consent,
                 local_frame_retention_enabled, retention_hours, paused, purpose_disclosed, updated_at)
                VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(id) DO UPDATE SET
                    camera_enabled = excluded.camera_enabled,
                    facial_analysis_consent = excluded.facial_analysis_consent,
                    temporal_analysis_consent = excluded.temporal_analysis_consent,
                    posture_analysis_consent = excluded.posture_analysis_consent,
                    drowsiness_alerts_consent = excluded.drowsiness_alerts_consent,
                    audio_alerts_consent = excluded.audio_alerts_consent,
                    local_frame_retention_enabled = excluded.local_frame_retention_enabled,
                    retention_hours = excluded.retention_hours,
                    paused = excluded.paused,
                    updated_at = excluded.updated_at
                """,
                (
                    int(bool(data["camera_enabled"])),
                    int(bool(data["facial_analysis_consent"])),
                    int(bool(data["temporal_analysis_consent"])),
                    int(bool(data["posture_analysis_consent"])),
                    int(bool(data["drowsiness_alerts_consent"])),
                    int(bool(data["audio_alerts_consent"])),
                    int(bool(data["local_frame_retention_enabled"])),
                    int(data["retention_hours"]),
                    int(bool(data["paused"])),
                    now,
                ),
            )
        return self.get_consent()

    def _row_to_observation(self, r: Any) -> VisionObservationRecord:
        return VisionObservationRecord(
            id=int(r["id"]),
            session_id=r["session_id"],
            source_type=r["source_type"],
            camera_device_id=r["camera_device_id"],
            observed_at=r["observed_at"],
            face_detected=bool(r["face_detected"]),
            face_count=int(r["face_count"]),
            quality_score=float(r["quality_score"]),
            quality_flags=json.loads(r["quality_flags_json"] or "[]"),
            predicted_expression=r["predicted_expression"],
            expression_probs=json.loads(r["expression_probs_json"] or "{}"),
            confidence=r["confidence"],
            temporal_window_size=int(r["temporal_window_size"]),
            temporal_model_used=r["temporal_model_used"],
            temporal_expression=r["temporal_expression"],
            temporal_confidence=r["temporal_confidence"],
            ear_value=r["ear_value"],
            left_ear=r["left_ear"],
            right_ear=r["right_ear"],
            drowsiness_state=r["drowsiness_state"],
            drowsiness_duration_s=float(r["drowsiness_duration_s"]),
            posture_cue=r["posture_cue"],
            posture_confidence=r["posture_confidence"],
            eye_region_cue=r["eye_region_cue"],
            model_versions=json.loads(r["model_versions_json"] or "{}"),
            correlated_hr_bpm=r["correlated_hr_bpm"],
            correlated_skin_temp_c=r["correlated_skin_temp_c"],
            correlated_ambient_temp_c=r["correlated_ambient_temp_c"],
            correlated_ambient_humidity_pct=r["correlated_ambient_humidity_pct"],
            sensor_sync_delta_s=r["sensor_sync_delta_s"],
            processing_provenance=r["processing_provenance"],
            disclaimer=FER_DISCLAIMER,
            expires_at=r["expires_at"],
        )

    def insert_observation(
        self, obs: VisionObservationRecord, retention_hours: int = 24
    ) -> VisionObservationRecord:
        self.purge_expired()
        now = utc_now_iso()
        exp = obs.expires_at or _expires_iso(retention_hours)
        with self.engine.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO vision_observations (
                    session_id, source_type, camera_device_id, observed_at,
                    face_detected, face_count, quality_score, quality_flags_json,
                    predicted_expression, expression_probs_json, confidence,
                    temporal_window_size, temporal_model_used, temporal_expression,
                    temporal_confidence, ear_value, left_ear, right_ear,
                    drowsiness_state, drowsiness_duration_s, posture_cue, posture_confidence,
                    eye_region_cue, model_versions_json,
                    correlated_hr_bpm, correlated_skin_temp_c,
                    correlated_ambient_temp_c, correlated_ambient_humidity_pct,
                    sensor_sync_delta_s, processing_provenance, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    obs.session_id,
                    obs.source_type,
                    obs.camera_device_id,
                    obs.observed_at or now,
                    int(bool(obs.face_detected)),
                    int(obs.face_count),
                    float(obs.quality_score),
                    json.dumps(obs.quality_flags),
                    obs.predicted_expression,
                    json.dumps(obs.expression_probs),
                    obs.confidence,
                    int(obs.temporal_window_size),
                    obs.temporal_model_used,
                    obs.temporal_expression,
                    obs.temporal_confidence,
                    obs.ear_value,
                    obs.left_ear,
                    obs.right_ear,
                    obs.drowsiness_state,
                    float(obs.drowsiness_duration_s),
                    obs.posture_cue,
                    obs.posture_confidence,
                    obs.eye_region_cue,
                    json.dumps(obs.model_versions),
                    obs.correlated_hr_bpm,
                    obs.correlated_skin_temp_c,
                    obs.correlated_ambient_temp_c,
                    obs.correlated_ambient_humidity_pct,
                    obs.sensor_sync_delta_s,
                    obs.processing_provenance,
                    exp,
                    now,
                ),
            )
            obs_id = int(cur.lastrowid)
        saved = obs.model_copy(update={"id": obs_id, "expires_at": exp})
        return saved

    def list_observations(self, limit: int = 50, session_id: Optional[str] = None) -> List[VisionObservationRecord]:
        now = utc_now_iso()
        with self.engine.read_only() as conn:
            if session_id:
                rows = conn.execute(
                    """
                    SELECT * FROM vision_observations
                    WHERE expires_at > ? AND session_id = ?
                    ORDER BY observed_at DESC, id DESC LIMIT ?
                    """,
                    (now, session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM vision_observations
                    WHERE expires_at > ?
                    ORDER BY observed_at DESC, id DESC LIMIT ?
                    """,
                    (now, limit),
                ).fetchall()
        return [self._row_to_observation(r) for r in rows]

    def get_latest_observation(self, session_id: Optional[str] = None) -> Optional[VisionObservationRecord]:
        items = self.list_observations(limit=1, session_id=session_id)
        return items[0] if items else None

    def insert_checkin(
        self,
        session_id: str,
        self_reported_mood: str,
        self_reported_fatigue: int,
        self_reported_stress: int,
        notes: Optional[str] = None,
        linked_observation_id: Optional[int] = None,
        retention_hours: int = 24,
    ) -> VisionCheckinRecord:
        now = utc_now_iso()
        exp = _expires_iso(retention_hours)
        with self.engine.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO vision_checkins (
                    session_id, observed_at, self_reported_mood,
                    self_reported_fatigue, self_reported_stress, notes,
                    linked_observation_id, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    now,
                    self_reported_mood.strip(),
                    int(self_reported_fatigue),
                    int(self_reported_stress),
                    notes.strip() if notes else None,
                    linked_observation_id,
                    exp,
                ),
            )
            cid = int(cur.lastrowid)
        return VisionCheckinRecord(
            id=cid,
            session_id=session_id,
            observed_at=now,
            self_reported_mood=self_reported_mood.strip(),
            self_reported_fatigue=int(self_reported_fatigue),
            self_reported_stress=int(self_reported_stress),
            notes=notes.strip() if notes else None,
            linked_observation_id=linked_observation_id,
            expires_at=exp,
        )

    def list_checkins(self, limit: int = 20) -> List[VisionCheckinRecord]:
        now = utc_now_iso()
        with self.engine.read_only() as conn:
            rows = conn.execute(
                """
                SELECT * FROM vision_checkins
                WHERE expires_at > ?
                ORDER BY observed_at DESC, id DESC LIMIT ?
                """,
                (now, limit),
            ).fetchall()
        return [
            VisionCheckinRecord(
                id=int(r["id"]),
                session_id=r["session_id"],
                observed_at=r["observed_at"],
                self_reported_mood=r["self_reported_mood"],
                self_reported_fatigue=int(r["self_reported_fatigue"]),
                self_reported_stress=int(r["self_reported_stress"]),
                notes=r["notes"],
                linked_observation_id=r["linked_observation_id"],
                expires_at=r["expires_at"],
            )
            for r in rows
        ]

    def insert_workflow_event(
        self, workflow_run_id: str, node_name: str, status: str, details: Dict[str, Any]
    ) -> VisionWorkflowEventRecord:
        now = utc_now_iso()
        with self.engine.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO vision_workflow_events
                (workflow_run_id, node_name, status, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (workflow_run_id, node_name, status, json.dumps(details), now),
            )
            eid = int(cur.lastrowid)
        return VisionWorkflowEventRecord(
            id=eid,
            workflow_run_id=workflow_run_id,
            node_name=node_name,
            status=status,
            details=details,
            created_at=now,
        )

    def list_workflow_events(self, workflow_run_id: str) -> List[VisionWorkflowEventRecord]:
        with self.engine.read_only() as conn:
            rows = conn.execute(
                """
                SELECT * FROM vision_workflow_events
                WHERE workflow_run_id = ? ORDER BY id ASC
                """,
                (workflow_run_id,),
            ).fetchall()
        return [
            VisionWorkflowEventRecord(
                id=int(r["id"]),
                workflow_run_id=r["workflow_run_id"],
                node_name=r["node_name"],
                status=r["status"],
                details=json.loads(r["details_json"] or "{}"),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def upsert_recommendation(
        self,
        *,
        workflow_run_id: str,
        session_id: str,
        observation_id: Optional[int],
        aggregated_expression: Optional[str],
        expression_confidence: Optional[float],
        drowsiness_state: Optional[str],
        posture_cue: Optional[str],
        interruption_allowed: bool,
        interruption_reason: str,
        reasoning_summary: str,
        recommendations: List[WellnessSuggestionItem],
        approved_action_type: Optional[str],
        approved_action_status: str,
        model_used: Optional[str],
        rag_citations: List[Dict[str, Any]],
        retention_hours: int = 24,
    ) -> VisionRecommendationRecord:
        now = utc_now_iso()
        exp = _expires_iso(retention_hours)
        rec_json = json.dumps([item.model_dump() for item in recommendations])
        cit_json = json.dumps(rag_citations)
        with self.engine.transaction() as conn:
            conn.execute(
                """
                INSERT INTO vision_recommendations (
                    workflow_run_id, session_id, observation_id,
                    aggregated_expression, expression_confidence, drowsiness_state,
                    posture_cue, interruption_allowed, interruption_reason,
                    reasoning_summary, recommendations_json,
                    approved_action_type, approved_action_status, user_feedback,
                    model_used, rag_citations_json, expires_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
                ON CONFLICT(workflow_run_id) DO UPDATE SET
                    interruption_allowed = excluded.interruption_allowed,
                    interruption_reason = excluded.interruption_reason,
                    reasoning_summary = excluded.reasoning_summary,
                    recommendations_json = excluded.recommendations_json,
                    approved_action_type = excluded.approved_action_type,
                    approved_action_status = excluded.approved_action_status,
                    model_used = excluded.model_used,
                    rag_citations_json = excluded.rag_citations_json,
                    updated_at = excluded.updated_at
                """,
                (
                    workflow_run_id,
                    session_id,
                    observation_id,
                    aggregated_expression,
                    expression_confidence,
                    drowsiness_state,
                    posture_cue,
                    int(bool(interruption_allowed)),
                    interruption_reason,
                    reasoning_summary,
                    rec_json,
                    approved_action_type,
                    approved_action_status,
                    model_used,
                    cit_json,
                    exp,
                    now,
                    now,
                ),
            )
        rec = self.get_recommendation(workflow_run_id)
        assert rec is not None
        return rec

    def _row_to_recommendation(
        self, r: Any, events: Optional[List[VisionWorkflowEventRecord]] = None
    ) -> VisionRecommendationRecord:
        raw_recs = json.loads(r["recommendations_json"] or "[]")
        items = [WellnessSuggestionItem(**item) for item in raw_recs]
        return VisionRecommendationRecord(
            id=int(r["id"]),
            workflow_run_id=r["workflow_run_id"],
            session_id=r["session_id"],
            observation_id=r["observation_id"],
            aggregated_expression=r["aggregated_expression"],
            expression_confidence=r["expression_confidence"],
            drowsiness_state=r["drowsiness_state"],
            posture_cue=r["posture_cue"],
            interruption_allowed=bool(r["interruption_allowed"]),
            interruption_reason=r["interruption_reason"],
            reasoning_summary=r["reasoning_summary"],
            recommendations=items,
            approved_action_type=r["approved_action_type"],
            approved_action_status=r["approved_action_status"],
            user_feedback=r["user_feedback"],
            model_used=r["model_used"],
            rag_citations=json.loads(r["rag_citations_json"] or "[]"),
            expires_at=r["expires_at"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            events=events or [],
        )

    def get_recommendation(self, workflow_run_id: str) -> Optional[VisionRecommendationRecord]:
        with self.engine.read_only() as conn:
            row = conn.execute(
                "SELECT * FROM vision_recommendations WHERE workflow_run_id = ?",
                (workflow_run_id,),
            ).fetchone()
        if row is None:
            return None
        events = self.list_workflow_events(workflow_run_id)
        return self._row_to_recommendation(row, events=events)

    def list_recommendations(self, limit: int = 15) -> List[VisionRecommendationRecord]:
        now = utc_now_iso()
        with self.engine.read_only() as conn:
            rows = conn.execute(
                """
                SELECT * FROM vision_recommendations
                WHERE expires_at > ?
                ORDER BY created_at DESC, id DESC LIMIT ?
                """,
                (now, limit),
            ).fetchall()
        out: List[VisionRecommendationRecord] = []
        for r in rows:
            events = self.list_workflow_events(r["workflow_run_id"])
            out.append(self._row_to_recommendation(r, events=events))
        return out

    def update_recommendation_action(
        self, workflow_run_id: str, action_type: str, status: str
    ) -> Optional[VisionRecommendationRecord]:
        now = utc_now_iso()
        with self.engine.transaction() as conn:
            conn.execute(
                """
                UPDATE vision_recommendations
                SET approved_action_type = ?, approved_action_status = ?, updated_at = ?
                WHERE workflow_run_id = ?
                """,
                (action_type, status, now, workflow_run_id),
            )
        return self.get_recommendation(workflow_run_id)

    def update_recommendation_feedback(
        self, workflow_run_id: str, feedback: str
    ) -> Optional[VisionRecommendationRecord]:
        now = utc_now_iso()
        with self.engine.transaction() as conn:
            conn.execute(
                """
                UPDATE vision_recommendations
                SET user_feedback = ?, updated_at = ?
                WHERE workflow_run_id = ?
                """,
                (feedback, now, workflow_run_id),
            )
        return self.get_recommendation(workflow_run_id)


vision_repository = VisionRepository()
