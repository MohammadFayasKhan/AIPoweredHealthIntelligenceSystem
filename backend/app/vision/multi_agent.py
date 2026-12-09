"""
6-Agent Multi-Agent Wellness Monitoring Workflow (LangGraph + Deterministic StateGraph).

Implements the IEEE paper's 6 controlled agents:
1. EmotionAveragingAgent: aggregates valid FER + EAR + posture + check-in observations.
2. InterruptionCheckAgent: verifies explicit consent, pause state, and user-busy gate.
3. RecommendationGenerationAgent: generates personalized wellness suggestions via
   existing `groq_llm_service` + optional Hybrid RAG guidelines (safe fallback when offline).
4. TaskExecutionAgent: stages and executes ONLY bounded user-approved wellness actions.
5. AppMonitorAgent: tracks active wellness activity completion and status.
6. ExitActionAgent: cleans up transient session state, runs 24h retention purge, logs exit.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, TypedDict
from zoneinfo import ZoneInfo

from backend.app.config import settings
from backend.app.rag.retriever import hybrid_retriever
from backend.app.services.groq_llm import groq_llm_service
from backend.app.vision.repository import vision_repository
from backend.app.vision.schemas import (
    APPROVED_ACTION_TYPES,
    VisionRecommendationRecord,
    WellnessSuggestionItem,
)

try:
    from langgraph.graph import END, StateGraph  # type: ignore

    HAS_LANGGRAPH = True
except Exception:  # pragma: no cover - optional dependency
    HAS_LANGGRAPH = False
    StateGraph = None  # type: ignore
    END = "__end__"


class WellnessWorkflowState(TypedDict, total=False):
    workflow_run_id: str
    session_id: str
    user_busy: bool
    include_rag_context: bool
    preferred_action_type: Optional[str]
    observation_id: Optional[int]
    sample_count: int
    aggregated_expression: Optional[str]
    expression_confidence: Optional[float]
    drowsiness_state: Optional[str]
    posture_cue: Optional[str]
    sensor_context: Dict[str, Any]
    latest_checkin: Optional[Dict[str, Any]]
    interruption_allowed: bool
    interruption_reason: str
    recommendations: List[Dict[str, Any]]
    reasoning_summary: str
    model_used: Optional[str]
    rag_citations: List[Dict[str, Any]]
    approved_action_type: Optional[str]
    approved_action_status: str
    monitor_status: str


def _log_node(run_id: str, node: str, status: str, details: Dict[str, Any]) -> None:
    vision_repository.insert_workflow_event(
        workflow_run_id=run_id, node_name=node, status=status, details=details
    )


def emotion_averaging_agent(state: WellnessWorkflowState) -> WellnessWorkflowState:
    run_id = state["workflow_run_id"]
    session_id = state["session_id"]
    obs_list = vision_repository.list_observations(limit=8, session_id=session_id)
    if not obs_list:
        obs_list = vision_repository.list_observations(limit=8)

    valid_obs = [o for o in obs_list if o.face_detected and o.quality_score >= 0.2]
    latest = obs_list[0] if obs_list else None
    checkins = vision_repository.list_checkins(limit=1)
    latest_chk = checkins[0].model_dump() if checkins else None

    agg_expr: Optional[str] = None
    agg_conf: Optional[float] = None
    if valid_obs:
        prob_sums: Dict[str, float] = {}
        expr_votes: Dict[str, int] = {}
        for o in valid_obs:
            chosen = o.temporal_expression or o.predicted_expression
            if chosen:
                expr_votes[chosen] = expr_votes.get(chosen, 0) + 1
            for k, v in (o.expression_probs or {}).items():
                prob_sums[k] = prob_sums.get(k, 0.0) + float(v)
        if prob_sums:
            avg_probs = {k: v / len(valid_obs) for k, v in prob_sums.items()}
            agg_expr, agg_conf = max(avg_probs.items(), key=lambda kv: kv[1])
            agg_conf = round(float(agg_conf), 4)
        elif expr_votes:
            agg_expr = max(expr_votes.items(), key=lambda kv: kv[1])[0]
            confs = [o.temporal_confidence or o.confidence or 0.0 for o in valid_obs if (o.temporal_expression or o.predicted_expression) == agg_expr]
            agg_conf = round(sum(confs) / max(1, len(confs)), 4) if confs else None

    drowsy = latest.drowsiness_state if latest else "unavailable"
    posture = latest.posture_cue if latest else None
    sensor_ctx = {
        "hr_bpm": latest.correlated_hr_bpm if latest else None,
        "skin_temp_c": latest.correlated_skin_temp_c if latest else None,
        "ambient_temp_c": latest.correlated_ambient_temp_c if latest else None,
        "ambient_humidity_pct": latest.correlated_ambient_humidity_pct if latest else None,
        "sync_delta_s": latest.sensor_sync_delta_s if latest else None,
    }

    _log_node(
        run_id,
        "EmotionAveragingAgent",
        "completed",
        {
            "samples_evaluated": len(obs_list),
            "valid_face_samples": len(valid_obs),
            "aggregated_expression": agg_expr,
            "expression_confidence": agg_conf,
            "drowsiness_state": drowsy,
            "has_checkin": latest_chk is not None,
        },
    )
    return {
        **state,
        "observation_id": latest.id if latest else None,
        "sample_count": len(valid_obs),
        "aggregated_expression": agg_expr,
        "expression_confidence": agg_conf,
        "drowsiness_state": drowsy,
        "posture_cue": posture,
        "sensor_context": sensor_ctx,
        "latest_checkin": latest_chk,
    }


def interruption_check_agent(state: WellnessWorkflowState) -> WellnessWorkflowState:
    run_id = state["workflow_run_id"]
    consent = vision_repository.get_consent()
    drowsy = state.get("drowsiness_state") or "unavailable"
    agg_expr = state.get("aggregated_expression")
    latest_chk = state.get("latest_checkin")

    allowed = True
    reason = "User consented and interruption timing is appropriate."

    if consent.paused:
        allowed = False
        reason = "Vision monitoring is currently paused by the user."
    elif settings.VISION_DEFAULT_CONSENT_REQUIRED and not (
        consent.camera_enabled and consent.facial_analysis_consent
    ):
        allowed = False
        reason = "Explicit camera and facial analysis consent has not been enabled."
    elif state.get("user_busy"):
        # Only urgent sustained drowsiness (if user explicitly consented) overrides focus protection
        if drowsy == "sustained_drowsiness" and consent.drowsiness_alerts_consent:
            allowed = True
            reason = "Sustained eye closure exceeded threshold with drowsiness alert consent."
        else:
            allowed = False
            reason = "Suppressed interruption because user indicated active focus / busy mode."
    elif not agg_expr and drowsy not in ("early_drowsiness", "sustained_drowsiness") and not latest_chk:
        allowed = False
        reason = "Insufficient consented expression, drowsiness, or check-in cues to trigger a prompt."

    _log_node(
        run_id,
        "InterruptionCheckAgent",
        "allowed" if allowed else "blocked",
        {"interruption_allowed": allowed, "reason": reason},
    )
    return {**state, "interruption_allowed": allowed, "interruption_reason": reason}


def _extract_json_object(raw: str) -> Optional[Dict[str, Any]]:
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _run_coro_sync(coro: Any) -> Any:
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    try:
        asyncio.get_running_loop()
        in_loop = True
    except RuntimeError:
        in_loop = False

    if not in_loop:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro)).result(timeout=20.0)


def _curated_fallback_suggestions(
    agg_expr: Optional[str],
    drowsy: str,
    posture: Optional[str],
    latest_chk: Optional[Dict[str, Any]],
    recent_titles: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    suggestions: List[WellnessSuggestionItem] = []

    if drowsy in ("early_drowsiness", "sustained_drowsiness"):
        suggestions.append(
            WellnessSuggestionItem(
                action_type="eye_rest_20_20_20",
                title="20-20-20 Visual Rest Break",
                description=(
                    "Give your eyes a brief rest - look 20 feet away for 20 seconds and blink slowly."
                ),
                duration_minutes=3,
                evidence_basis="Sustained low EAR eye-closure cue (non-diagnostic alert).",
            )
        )

    if agg_expr in ("stress", "angry", "fear", "sad") or (
        latest_chk and int(latest_chk.get("self_reported_stress", 1)) >= 4
    ):
        suggestions.append(
            WellnessSuggestionItem(
                action_type="breathing_exercise",
                title="Guided 3-Minute Box Breathing",
                description=(
                    "Take a few unhurried breaths to settle desk tension and steady your rhythm."
                ),
                duration_minutes=3,
                evidence_basis="Self-reported tension or estimated visible facial cue.",
            )
        )

    if posture in ("slouched_posture", "hand_near_face") or len(suggestions) < 2:
        suggestions.append(
            WellnessSuggestionItem(
                action_type="stretch_guide",
                title="2-Minute Neck & Shoulder Release",
                description="Roll your shoulders back gently, unclench your jaw, and reset screen posture.",
                duration_minutes=2,
                evidence_basis=f"Supportive posture mobility reset ({posture or 'ergonomic check'}).",
            )
        )

    suggestions.append(
        WellnessSuggestionItem(
            action_type="break_reminder",
            title="Scheduled Micro-Break & Hydration Check",
            description="Stand up for 2 minutes, stretch lightly, and sip water before continuing.",
            duration_minutes=2,
            evidence_basis="General workplace ergonomic wellness pacing.",
        )
    )
    suggestions.append(
        WellnessSuggestionItem(
            action_type="relaxation_timer",
            title="5-Minute Quiet Recovery Timer",
            description="Step away from the screen for a calm five-minute mental reset.",
            duration_minutes=5,
            evidence_basis="Supportive recovery interval.",
        )
    )

    recent_set = set(recent_titles or [])
    fresh = [s for s in suggestions if s.title not in recent_set]
    stale = [s for s in suggestions if s.title in recent_set]
    ordered = fresh + stale
    return [s.model_dump() for s in ordered[:3]]


def recommendation_generation_agent(state: WellnessWorkflowState) -> WellnessWorkflowState:
    run_id = state["workflow_run_id"]
    if not state.get("interruption_allowed"):
        _log_node(
            run_id,
            "RecommendationGenerationAgent",
            "skipped",
            {"reason": state.get("interruption_reason")},
        )
        return {
            **state,
            "recommendations": [],
            "reasoning_summary": state.get("interruption_reason", "Suggestion suppressed by gate."),
            "model_used": "gate_suppressed",
            "rag_citations": [],
        }

    agg_expr = state.get("aggregated_expression")
    drowsy = state.get("drowsiness_state") or "unavailable"
    posture = state.get("posture_cue")
    latest_chk = state.get("latest_checkin")
    rag_citations: List[Dict[str, Any]] = []

    if state.get("include_rag_context", True):
        q_parts = [p for p in [agg_expr, drowsy if "drowsiness" in drowsy else "", "workplace fatigue break recovery breathing ergonomics"] if p]
        hits = hybrid_retriever.retrieve(" ".join(q_parts), top_k=2)
        for h in hits:
            rag_citations.append(
                {
                    "title": h.get("doc_title") or h.get("title") or "Guideline",
                    "section": h.get("section_path") or "",
                    "score": h.get("rerank_score") or h.get("score"),
                }
            )

    recent_recs = vision_repository.list_recommendations(limit=6)
    recent_titles = [
        r.recommendations[0].title
        for r in recent_recs
        if r.session_id == state["session_id"] and r.recommendations
    ]
    fallback = _curated_fallback_suggestions(
        agg_expr, drowsy, posture, latest_chk, recent_titles=recent_titles
    )
    reasoning = (
        f"Aggregated expression cue: {agg_expr or 'unavailable'}; "
        f"eye state: {drowsy}; self-report check-in: "
        f"{latest_chk.get('self_reported_mood') if latest_chk else 'none'}. "
        "Suggestions are strictly supportive non-diagnostic prompts."
    )
    model_used = "deterministic_wellness_catalog"

    tz_name = str(state.get("client_timezone") or "").strip()
    local_part_of_day: Optional[str] = None
    local_time_label: Optional[str] = None
    if tz_name:
        try:
            now_local = datetime.now(ZoneInfo(tz_name))
            h_loc = now_local.hour
            local_part_of_day = (
                "morning"
                if 5 <= h_loc < 12
                else "afternoon"
                if 12 <= h_loc < 17
                else "evening"
                if 17 <= h_loc < 21
                else "late evening / night"
            )
            local_time_label = now_local.strftime("%I:%M %p").lstrip("0")
        except Exception:
            pass

    if groq_llm_service.is_configured:
        try:
            prompt_ctx = {
                "time_of_day": local_part_of_day,
                "user_local_time": local_time_label,
                "estimated_expression": agg_expr,
                "expression_confidence": state.get("expression_confidence"),
                "drowsiness_state": drowsy,
                "posture_cue": posture,
                "recent_checkin": latest_chk,
                "timestamp_aligned_vitals": state.get("sensor_context"),
                "recently_suggested_titles_to_avoid_repeating": recent_titles,
                "rag_guidelines": rag_citations,
                "allowed_action_types": list(APPROVED_ACTION_TYPES),
            }
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are Onee, a warm workplace wellness companion. Return ONLY valid JSON with keys "
                        "'reasoning_summary' (a friendly, natural 1-sentence check-in tailored to current cues and time_of_day if present - "
                        "do NOT quote numeric clock timestamps like 4:57 PM or invent a time of day if time_of_day is null, "
                        "and never repeat recently_suggested_titles_to_avoid_repeating) and "
                        "'suggestions' (list of 2 varied items with action_type from allowed_action_types, title, "
                        "concise conversational description, duration_minutes, evidence_basis). "
                        "Never claim to diagnose depression, stress, or medical conditions."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt_ctx)},
            ]
            llm_res = _run_coro_sync(
                groq_llm_service.chat_completion(messages=messages, temperature=0.65, prefer_fast=True)
            )
            parsed = _extract_json_object((llm_res or {}).get("content") or "")
            if parsed:
                parsed_items = [
                    WellnessSuggestionItem(**item).model_dump()
                    for item in parsed.get("suggestions", [])
                    if isinstance(item, dict) and item.get("action_type") in APPROVED_ACTION_TYPES
                ]
                if parsed_items:
                    fallback = parsed_items[:3]
                    reasoning = str(parsed.get("reasoning_summary") or reasoning)[:500]
                    model_used = str((llm_res or {}).get("model") or "groq_llm")
        except Exception:
            pass

    _log_node(
        run_id,
        "RecommendationGenerationAgent",
        "completed",
        {"count": len(fallback), "model_used": model_used},
    )
    return {
        **state,
        "recommendations": fallback,
        "reasoning_summary": reasoning,
        "model_used": model_used,
        "rag_citations": rag_citations,
    }


def task_execution_agent(state: WellnessWorkflowState) -> WellnessWorkflowState:
    run_id = state["workflow_run_id"]
    recs = state.get("recommendations") or []
    if not recs:
        _log_node(run_id, "TaskExecutionAgent", "no_action_needed", {})
        return {**state, "approved_action_type": None, "approved_action_status": "suppressed"}

    preferred = state.get("preferred_action_type")
    if preferred in APPROVED_ACTION_TYPES:
        action = preferred
    else:
        action = recs[0]["action_type"]

    # Always require explicit user approval before running any wellness task
    _log_node(
        run_id,
        "TaskExecutionAgent",
        "pending_user_approval",
        {"staged_action_type": action},
    )
    return {
        **state,
        "approved_action_type": action,
        "approved_action_status": "pending_approval",
    }


def app_monitor_agent(state: WellnessWorkflowState) -> WellnessWorkflowState:
    run_id = state["workflow_run_id"]
    status = "awaiting_user_confirmation" if state.get("recommendations") else "idle"
    _log_node(run_id, "AppMonitorAgent", status, {"action_status": state.get("approved_action_status")})
    return {**state, "monitor_status": status}


def exit_action_agent(state: WellnessWorkflowState) -> WellnessWorkflowState:
    run_id = state["workflow_run_id"]
    purge_stats = vision_repository.purge_expired()
    _log_node(
        run_id,
        "ExitActionAgent",
        "completed",
        {"retention_purge": purge_stats, "langgraph_backend": HAS_LANGGRAPH},
    )
    return state


def _run_graph(initial_state: WellnessWorkflowState) -> WellnessWorkflowState:
    if HAS_LANGGRAPH and StateGraph is not None:
        graph = StateGraph(WellnessWorkflowState)
        graph.add_node("EmotionAveragingAgent", emotion_averaging_agent)
        graph.add_node("InterruptionCheckAgent", interruption_check_agent)
        graph.add_node("RecommendationGenerationAgent", recommendation_generation_agent)
        graph.add_node("TaskExecutionAgent", task_execution_agent)
        graph.add_node("AppMonitorAgent", app_monitor_agent)
        graph.add_node("ExitActionAgent", exit_action_agent)

        graph.set_entry_point("EmotionAveragingAgent")
        graph.add_edge("EmotionAveragingAgent", "InterruptionCheckAgent")
        graph.add_edge("InterruptionCheckAgent", "RecommendationGenerationAgent")
        graph.add_edge("RecommendationGenerationAgent", "TaskExecutionAgent")
        graph.add_edge("TaskExecutionAgent", "AppMonitorAgent")
        graph.add_edge("AppMonitorAgent", "ExitActionAgent")
        graph.add_edge("ExitActionAgent", END)
        compiled = graph.compile()
        return compiled.invoke(initial_state)

    # Identical deterministic state-machine pipeline when optional `langgraph` is absent
    s = emotion_averaging_agent(initial_state)
    s = interruption_check_agent(s)
    s = recommendation_generation_agent(s)
    s = task_execution_agent(s)
    s = app_monitor_agent(s)
    s = exit_action_agent(s)
    return s


class WellnessMultiAgentService:
    """Facade executing and persisting 6-agent wellness recommendation runs."""

    def run_workflow(
        self,
        *,
        session_id: str = "default-vision-session",
        user_busy: bool = False,
        include_rag_context: bool = True,
        preferred_action_type: Optional[str] = None,
    ) -> VisionRecommendationRecord:
        run_id = f"wf-{uuid.uuid4().hex[:10]}"
        consent = vision_repository.get_consent()
        final_state = _run_graph(
            {
                "workflow_run_id": run_id,
                "session_id": session_id,
                "user_busy": user_busy,
                "include_rag_context": include_rag_context,
                "preferred_action_type": preferred_action_type,
                "client_timezone": self._client_timezone,
            }
        )
        items = [WellnessSuggestionItem(**r) for r in final_state.get("recommendations", [])]
        return vision_repository.upsert_recommendation(
            workflow_run_id=run_id,
            session_id=session_id,
            observation_id=final_state.get("observation_id"),
            aggregated_expression=final_state.get("aggregated_expression"),
            expression_confidence=final_state.get("expression_confidence"),
            drowsiness_state=final_state.get("drowsiness_state"),
            posture_cue=final_state.get("posture_cue"),
            interruption_allowed=bool(final_state.get("interruption_allowed", False)),
            interruption_reason=str(final_state.get("interruption_reason", "")),
            reasoning_summary=str(final_state.get("reasoning_summary", "")),
            recommendations=items,
            approved_action_type=final_state.get("approved_action_type"),
            approved_action_status=str(final_state.get("approved_action_status", "pending_approval")),
            model_used=final_state.get("model_used"),
            rag_citations=final_state.get("rag_citations", []),
            retention_hours=consent.retention_hours,
        )

    def handle_user_action(
        self, workflow_run_id: str, action_type: str, approved: bool
    ) -> Optional[VisionRecommendationRecord]:
        if action_type not in APPROVED_ACTION_TYPES:
            return None
        new_status = "active_approved" if approved else "rejected_by_user"
        _log_node(
            workflow_run_id,
            "TaskExecutionAgent",
            new_status,
            {"action_type": action_type, "approved": approved},
        )
        if approved:
            _log_node(
                workflow_run_id,
                "AppMonitorAgent",
                "monitoring_active_task",
                {"action_type": action_type},
            )
        else:
            _log_node(
                workflow_run_id,
                "ExitActionAgent",
                "closed_without_execution",
                {"action_type": action_type},
            )
        return vision_repository.update_recommendation_action(
            workflow_run_id=workflow_run_id, action_type=action_type, status=new_status
        )

    def complete_active_action(
        self, workflow_run_id: str, action_type: str
    ) -> Optional[VisionRecommendationRecord]:
        _log_node(
            workflow_run_id,
            "AppMonitorAgent",
            "task_completed",
            {"action_type": action_type},
        )
        _log_node(
            workflow_run_id,
            "ExitActionAgent",
            "session_wrapped_up",
            {"action_type": action_type},
        )
        return vision_repository.update_recommendation_action(
            workflow_run_id=workflow_run_id, action_type=action_type, status="completed"
        )

    # --- Event-Driven Automatic 6-Agent Orchestration ---
    _auto_lock = threading.Lock()
    _auto_enabled: bool = True
    _user_busy: bool = False
    _client_timezone: Optional[str] = None
    _min_window_obs: int = 3
    _cooldown_seconds: float = 45.0
    _last_run_monotonic: float = 0.0
    _last_obs_id_evaluated: Optional[int] = None
    _last_run_id: Optional[str] = None
    _state_label: str = "waiting_for_observations"
    _state_detail: str = "Waiting for consented face observations."
    _running: bool = False

    def reset_auto_state(self) -> None:
        with self._auto_lock:
            self._last_run_monotonic = 0.0
            self._last_obs_id_evaluated = None
            self._last_run_id = None
            self._state_label = "waiting_for_observations"
            self._state_detail = "Session reset. Waiting for consented observations."
            self._running = False

    def update_preferences(
        self,
        *,
        auto_enabled: Optional[bool] = None,
        user_busy: Optional[bool] = None,
        cooldown_seconds: Optional[float] = None,
        client_timezone: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._auto_lock:
            if auto_enabled is not None:
                self._auto_enabled = bool(auto_enabled)
            if user_busy is not None:
                self._user_busy = bool(user_busy)
            if cooldown_seconds is not None:
                self._cooldown_seconds = max(10.0, min(600.0, float(cooldown_seconds)))
            if client_timezone is not None and client_timezone.strip():
                self._client_timezone = client_timezone.strip()[:64]
        return self.get_orchestration_status()

    def get_orchestration_status(self, session_id: str = "default-vision-session") -> Dict[str, Any]:
        consent = vision_repository.get_consent()
        obs_list = vision_repository.list_observations(limit=8, session_id=session_id)
        valid_count = sum(1 for o in obs_list if o.face_detected and o.quality_score >= 0.2)
        with self._auto_lock:
            elapsed = time.monotonic() - self._last_run_monotonic if self._last_run_monotonic > 0 else None
            cooldown_rem = (
                max(0.0, round(self._cooldown_seconds - elapsed, 1))
                if elapsed is not None and elapsed < self._cooldown_seconds
                else 0.0
            )
            return {
                "auto_enabled": self._auto_enabled,
                "user_busy": self._user_busy,
                "consent_ready": bool(consent.camera_enabled and consent.facial_analysis_consent and not consent.paused),
                "state": self._state_label,
                "detail": self._state_detail,
                "running": self._running,
                "valid_observations_in_window": valid_count,
                "required_observations": self._min_window_obs,
                "cooldown_seconds": self._cooldown_seconds,
                "cooldown_remaining_s": cooldown_rem,
                "last_workflow_run_id": self._last_run_id,
            }

    def maybe_auto_trigger(
        self, session_id: str, latest_obs_id: Optional[int]
    ) -> Optional[VisionRecommendationRecord]:
        consent = vision_repository.get_consent()
        if not (consent.camera_enabled and consent.facial_analysis_consent) or consent.paused:
            with self._auto_lock:
                self._state_label = "skipped_consent_or_paused"
                self._state_detail = "Automatic orchestration paused until consent is active."
            return None

        with self._auto_lock:
            if not self._auto_enabled:
                self._state_label = "auto_disabled"
                self._state_detail = "Automatic orchestration disabled by user."
                return None
            if self._running:
                return None
            if latest_obs_id is not None and latest_obs_id == self._last_obs_id_evaluated:
                return None
            now_m = time.monotonic()
            if self._last_run_monotonic > 0 and (now_m - self._last_run_monotonic) < self._cooldown_seconds:
                rem = int(self._cooldown_seconds - (now_m - self._last_run_monotonic))
                self._state_label = "cooldown_active"
                self._state_detail = f"Next automatic wellness check eligible in ~{rem}s."
                return None

        obs_list = vision_repository.list_observations(limit=8, session_id=session_id)
        valid_obs = [o for o in obs_list if o.face_detected and o.quality_score >= 0.2]
        if len(valid_obs) < self._min_window_obs:
            with self._auto_lock:
                self._state_label = "collecting_evidence"
                self._state_detail = f"Collecting evidence ({len(valid_obs)}/{self._min_window_obs} valid observations)."
            return None

        with self._auto_lock:
            if self._running:
                return None
            self._running = True
            self._state_label = "evaluating"
            self._state_detail = "Running 6-agent wellness orchestration automatically..."
            busy_flag = self._user_busy

        try:
            rec = self.run_workflow(
                session_id=session_id,
                user_busy=busy_flag,
                include_rag_context=True,
            )
            with self._auto_lock:
                self._last_run_monotonic = time.monotonic()
                self._last_obs_id_evaluated = latest_obs_id
                self._last_run_id = rec.workflow_run_id
                if not rec.interruption_allowed and busy_flag:
                    self._state_label = "deferred_focus_mode"
                    self._state_detail = "Evaluated silently; interruption deferred due to Focus / Busy Mode."
                elif rec.recommendations:
                    self._state_label = "awaiting_user_approval"
                    self._state_detail = f"Auto-cycle completed with {len(rec.recommendations)} contextual suggestion(s)."
                else:
                    self._state_label = "completed"
                    self._state_detail = rec.interruption_reason or "Auto-cycle completed; no interruption needed."
            return rec
        except Exception as exc:
            with self._auto_lock:
                self._state_label = "failed"
                self._state_detail = f"Auto-orchestration error: {exc}"
            return None
        finally:
            with self._auto_lock:
                self._running = False


wellness_multi_agent_service = WellnessMultiAgentService()
