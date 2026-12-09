"""
Controlled Agentic Tool Registry with strict Pydantic parameter validation,
explicit permission levels, bounded execution, and SQLite audit logging.

Exposes both MCP JSON-RPC 2.0 schemas and OpenAI/Groq function-calling schemas.
Only registered read-only diagnostic, telemetry, and RAG retrieval tools are permitted.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError

from backend.app.config import settings
from backend.app.db.repositories import (
    AlertRepository,
    AuditAndSettingsRepository,
    DocumentRepository,
    TelemetryRepository,
)
from backend.app.nlp.summarization import extractive_attention_summarize
from backend.app.rag.retriever import hybrid_retriever
from backend.app.services.analytics_service import WINDOW_DELTAS, analytics_service
from backend.app.services.iot_ingestion import compute_freshness


class LatestVitalsArgs(BaseModel):
    pass


class VitalTrendsArgs(BaseModel):
    window: str = Field(default="1h", pattern="^(5m|1h|6h|24h|7d)$")


class RecentObservationsArgs(BaseModel):
    window: str = Field(default="1h", pattern="^(5m|1h|6h|24h|7d)$")
    limit: int = Field(default=10, ge=1, le=50)


class AlertsCheckArgs(BaseModel):
    unacknowledged_only: bool = True
    limit: int = Field(default=10, ge=1, le=50)


class ThresholdsListArgs(BaseModel):
    pass


class GuidelineSearchArgs(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=4, ge=1, le=8)
    specialty: Optional[str] = None


class ListDocsArgs(BaseModel):
    pass


class SummarizeDocArgs(BaseModel):
    doc_id: str = Field(..., min_length=2, max_length=120)


class DiagnosticsArgs(BaseModel):
    pass


class VisionReadArgs(BaseModel):
    limit: int = Field(default=5, ge=1, le=20)


class VisionAnalysisLookupArgs(BaseModel):
    analysis_id: Optional[str] = Field(default=None, max_length=64)
    session_id: Optional[str] = Field(default=None, max_length=80)


class VisionWellnessRagArgs(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=4, ge=1, le=8)
    session_id: Optional[str] = Field(default=None, max_length=80)


class RegisteredTool:
    def __init__(
        self,
        name: str,
        description: str,
        permission_level: str,
        args_model: type[BaseModel],
        handler: Callable[[BaseModel], Dict[str, Any]],
    ) -> None:
        self.name = name
        self.description = description
        self.permission_level = permission_level
        self.args_model = args_model
        self.handler = handler

    def to_mcp_schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "permission_level": self.permission_level,
            "parameters": self.args_model.model_json_schema(),
        }

    def to_openai_tool(self) -> Dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class AgentToolRegistry:
    """Explicitly registered, permission-checked tools for Chatbot & XiaoZhi MCP."""

    def __init__(self) -> None:
        self.telemetry_repo = TelemetryRepository()
        self.alert_repo = AlertRepository()
        self.doc_repo = DocumentRepository()
        self.audit_repo = AuditAndSettingsRepository()
        self._tools: Dict[str, RegisteredTool] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(
            RegisteredTool(
                name="get_latest_vitals",
                description=(
                    "Retrieve the latest persisted ESP32 vital signs (heart rate, SpO2, "
                    "non-contact IR skin surface temp, DHT11 ambient temp/humidity) with signal quality and freshness."
                ),
                permission_level="READ_ONLY_TELEMETRY",
                args_model=LatestVitalsArgs,
                handler=self._tool_latest_vitals,
            )
        )
        self.register(
            RegisteredTool(
                name="query_vital_trends",
                description="Compute derived trend statistics (min, max, mean, stdev, slope) over a time window (5m, 1h, 6h, 24h, 7d).",
                permission_level="READ_ONLY_ANALYTICS",
                args_model=VitalTrendsArgs,
                handler=self._tool_vital_trends,
            )
        )
        self.register(
            RegisteredTool(
                name="get_recent_observations",
                description="Retrieve individual recent sensor readings with timestamps and quality scores over a time window (5m, 1h, 6h, 24h, 7d).",
                permission_level="READ_ONLY_TELEMETRY",
                args_model=RecentObservationsArgs,
                handler=self._tool_recent_observations,
            )
        )
        self.register(
            RegisteredTool(
                name="check_active_alerts",
                description="Check active or historical alerts, hysteresis counts, and device warnings.",
                permission_level="READ_ONLY_ALERTS",
                args_model=AlertsCheckArgs,
                handler=self._tool_check_alerts,
            )
        )
        self.register(
            RegisteredTool(
                name="list_alert_thresholds",
                description="Inspect current configured warning/critical alert thresholds and hysteresis settings for all monitored metrics.",
                permission_level="READ_ONLY_ALERTS",
                args_model=ThresholdsListArgs,
                handler=self._tool_list_thresholds,
            )
        )
        self.register(
            RegisteredTool(
                name="search_medical_guidelines",
                description="Search indexed WHO/MoHFW clinical guidelines and educational monitoring references via hybrid BM25+FAISS.",
                permission_level="READ_ONLY_KNOWLEDGE",
                args_model=GuidelineSearchArgs,
                handler=self._tool_search_guidelines,
            )
        )
        self.register(
            RegisteredTool(
                name="list_knowledge_documents",
                description="List all locally indexed clinical guideline documents, publishers, specialties, and chunk counts.",
                permission_level="READ_ONLY_KNOWLEDGE",
                args_model=ListDocsArgs,
                handler=self._tool_list_docs,
            )
        )
        self.register(
            RegisteredTool(
                name="summarize_guideline_document",
                description="Generate an extractive summary of a stored clinical guideline document by doc_id.",
                permission_level="READ_ONLY_KNOWLEDGE",
                args_model=SummarizeDocArgs,
                handler=self._tool_summarize_doc,
            )
        )
        self.register(
            RegisteredTool(
                name="get_device_diagnostics",
                description="Inspect connected ESP32 hardware status, XiaoZhi voice assistant status, sensor availability, and knowledge base statistics.",
                permission_level="READ_ONLY_DIAGNOSTICS",
                args_model=DiagnosticsArgs,
                handler=self._tool_device_diagnostics,
            )
        )
        self.register(
            RegisteredTool(
                name="get_latest_vision_wellness",
                description="Read-only lookup of the latest consented facial expression, EAR drowsiness, and posture wellness observation (non-diagnostic; only active when VISION_ENABLED=true).",
                permission_level="READ_ONLY_VISION",
                args_model=VisionReadArgs,
                handler=self._tool_latest_vision_wellness,
            )
        )
        self.register(
            RegisteredTool(
                name="get_vision_recommendations",
                description="Read-only lookup of recent multi-agent wellness recommendations and user check-in context (only active when VISION_ENABLED=true).",
                permission_level="READ_ONLY_VISION",
                args_model=VisionReadArgs,
                handler=self._tool_vision_recommendations,
            )
        )
        self.register(
            RegisteredTool(
                name="get_latest_vision_observation",
                description="Read-only lookup of the latest consented computer-vision observation (expression cue, calibrated confidence, EAR drowsiness, temporal sequence, posture cue, quality flags, and synced IoT vitals; zero raw image bytes).",
                permission_level="READ_ONLY_VISION",
                args_model=VisionAnalysisLookupArgs,
                handler=self._tool_latest_vision_observation,
            )
        )
        self.register(
            RegisteredTool(
                name="get_vision_analysis_details",
                description="Inspect structured metadata for a specific or latest active-session CV analysis including detector, track ID, calibration, EAR formula details, temporal status, and Grad-CAM target layer summary (never returns raw pixels).",
                permission_level="READ_ONLY_VISION",
                args_model=VisionAnalysisLookupArgs,
                handler=self._tool_vision_analysis_details,
            )
        )
        self.register(
            RegisteredTool(
                name="get_vision_processing_breakdown",
                description="Retrieve the exact multi-stage computer-vision pipeline breakdown (completed, skipped, unavailable, rejected stages, per-stage latency in ms, and skip/abstention reasons).",
                permission_level="READ_ONLY_VISION",
                args_model=VisionAnalysisLookupArgs,
                handler=self._tool_vision_processing_breakdown,
            )
        )
        self.register(
            RegisteredTool(
                name="get_vision_model_status",
                description="Inspect all Health Vision checkpoints, architectures, verified held-out metrics, SHA-256 digests, class ontologies, temperatures, and abstention thresholds.",
                permission_level="READ_ONLY_VISION",
                args_model=DiagnosticsArgs,
                handler=self._tool_vision_model_status,
            )
        )
        self.register(
            RegisteredTool(
                name="get_latest_drowsiness_observation",
                description="Retrieve the latest Eye Aspect Ratio (EAR) drowsiness observation including left/right/combined EAR, threshold, consecutive low frames, landmark method, and duration.",
                permission_level="READ_ONLY_VISION",
                args_model=VisionAnalysisLookupArgs,
                handler=self._tool_latest_drowsiness_observation,
            )
        )
        self.register(
            RegisteredTool(
                name="get_vision_confidence_details",
                description="Retrieve calibrated class probability distribution, temperature scaling T, abstention threshold, uncertainty reasons, and model ontology boundaries for the latest CV analysis.",
                permission_level="READ_ONLY_VISION",
                args_model=VisionAnalysisLookupArgs,
                handler=self._tool_vision_confidence_details,
            )
        )
        self.register(
            RegisteredTool(
                name="retrieve_vision_wellness_guidance",
                description="Query the hybrid BM25+FAISS knowledge base using the user's question and latest structured CV observation cues (no raw images) to return cited wellness and clinical guidance.",
                permission_level="READ_ONLY_VISION",
                args_model=VisionWellnessRagArgs,
                handler=self._tool_retrieve_vision_wellness_guidance,
            )
        )
        self.register(
            RegisteredTool(
                name="get_vision_alerts",
                description="Retrieve active Health Vision cautions (drowsiness, low-confidence abstention, stale sensor sync) together with active unacknowledged hardware health alerts and plain-English explanations.",
                permission_level="READ_ONLY_VISION",
                args_model=VisionAnalysisLookupArgs,
                handler=self._tool_get_vision_alerts,
            )
        )
        self.register(
            RegisteredTool(
                name="get_wellness_workflow_status",
                description="Inspect the live automatic 6-agent wellness orchestration state, observation window count, Focus/Busy mode setting, and cooldown status.",
                permission_level="READ_ONLY_VISION",
                args_model=VisionAnalysisLookupArgs,
                handler=self._tool_get_wellness_workflow_status,
            )
        )

    def register(self, tool: RegisteredTool) -> None:
        self._tools[tool.name] = tool

    def _active_tools(self) -> List[RegisteredTool]:
        if settings.VISION_ENABLED:
            return list(self._tools.values())
        return [t for t in self._tools.values() if t.permission_level != "READ_ONLY_VISION"]

    def list_tools(self) -> List[Dict[str, Any]]:
        return [t.to_mcp_schema() for t in self._active_tools()]

    def list_openai_tools(self) -> List[Dict[str, Any]]:
        return [t.to_openai_tool() for t in self._active_tools()]

    def execute(
        self,
        tool_name: str,
        arguments: Dict[str, Any] | None = None,
        session_id: Optional[str] = None,
        channel: str = "agent",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        raw_args = arguments or {}
        tool = self._tools.get(tool_name)
        if not tool or (tool.permission_level == "READ_ONLY_VISION" and not settings.VISION_ENABLED):
            dur = round((time.perf_counter() - t0) * 1000, 2)
            self.audit_repo.log_tool_execution(
                session_id, channel, tool_name, raw_args, "DENIED", "UNKNOWN_TOOL", dur, "Unknown tool rejected"
            )
            return {
                "tool_name": tool_name,
                "permission_level": "DENIED",
                "status": "UNKNOWN_TOOL",
                "duration_ms": dur,
                "summary": f"Tool '{tool_name}' is not in the permitted registry.",
                "data": {},
            }

        try:
            validated = tool.args_model(**raw_args)
        except ValidationError as exc:
            dur = round((time.perf_counter() - t0) * 1000, 2)
            self.audit_repo.log_tool_execution(
                session_id, channel, tool_name, raw_args, tool.permission_level, "INVALID_ARGS", dur, str(exc)
            )
            return {
                "tool_name": tool_name,
                "permission_level": tool.permission_level,
                "status": "INVALID_ARGS",
                "duration_ms": dur,
                "summary": "Tool arguments failed schema validation.",
                "data": {"error": str(exc)},
            }

        try:
            res = tool.handler(validated)
            dur = round((time.perf_counter() - t0) * 1000, 2)
            summary = res.get("summary", "Executed successfully.")
            self.audit_repo.log_tool_execution(
                session_id,
                channel,
                tool_name,
                validated.model_dump(),
                tool.permission_level,
                "OK",
                dur,
                summary,
            )
            return {
                "tool_name": tool_name,
                "arguments": validated.model_dump(),
                "permission_level": tool.permission_level,
                "status": "OK",
                "duration_ms": dur,
                "summary": summary,
                "data": res,
            }
        except Exception as exc:
            dur = round((time.perf_counter() - t0) * 1000, 2)
            self.audit_repo.log_tool_execution(
                session_id, channel, tool_name, validated.model_dump(), tool.permission_level, "ERROR", dur, str(exc)
            )
            return {
                "tool_name": tool_name,
                "arguments": validated.model_dump(),
                "permission_level": tool.permission_level,
                "status": "ERROR",
                "duration_ms": dur,
                "summary": f"Tool execution error: {exc}",
                "data": {},
            }

    # --- Tool Handlers ---
    def _tool_latest_vitals(self, args: LatestVitalsArgs) -> Dict[str, Any]:
        obs = self.telemetry_repo.get_latest_observation()
        if not obs:
            mode_note = "No hardware ESP32 telemetry or user-entered readings recorded yet."
            return {
                "available": False,
                "freshness": "NO_DATA",
                "summary": mode_note,
                "spoken_summary": mode_note,
            }
        freshness, age = compute_freshness(
            obs["observed_at"], source_mode=obs.get("source_mode", "LIVE_DEVICE")
        )
        obs["freshness"] = freshness
        obs["age_seconds"] = age
        spoken = f"Latest reading ({freshness}, {age}s ago): {obs['observation_summary']}."
        return {
            "available": True,
            "freshness": freshness,
            "age_seconds": age,
            "observation": obs,
            "summary": obs["observation_summary"],
            "spoken_summary": spoken,
        }

    def _tool_vital_trends(self, args: VitalTrendsArgs) -> Dict[str, Any]:
        stats = analytics_service.compute_window_analytics(window=args.window)
        hr = stats["metrics"].get("filtered_hr_bpm", {})
        spo2 = stats["metrics"].get("filtered_spo2_pct", {})
        spoken = (
            f"Over the last {args.window} ({stats['sample_count']} samples), "
            f"mean heart rate is {hr.get('mean') or 'unavailable'} BPM and mean SpO2 is "
            f"{spo2.get('mean') or 'unavailable'} percent."
        )
        return {
            "analytics": stats,
            "summary": f"{stats['sample_count']} samples in {args.window} window ({stats['completeness_pct']}% completeness)",
            "spoken_summary": spoken,
        }

    def _tool_recent_observations(self, args: RecentObservationsArgs) -> Dict[str, Any]:
        delta = WINDOW_DELTAS.get(args.window, WINDOW_DELTAS["1h"])
        since_iso = (datetime.now(timezone.utc) - delta).isoformat()
        rows = self.telemetry_repo.get_recent_observations(limit=args.limit, since_iso=since_iso)
        compact = [
            {
                "id": r["id"],
                "observed_at": r["observed_at"],
                "source_mode": r.get("source_mode", "LIVE_DEVICE"),
                "hr_bpm": r.get("filtered_hr_bpm"),
                "spo2_pct": r.get("filtered_spo2_pct"),
                "skin_temp_c": r.get("filtered_skin_temp_c"),
                "ambient_temp_c": r.get("ambient_temp_c"),
                "ambient_humidity_pct": r.get("ambient_humidity_pct"),
                "quality": r.get("signal_quality_score"),
                "is_simulated": r.get("is_simulated"),
            }
            for r in rows
        ]
        return {
            "window": args.window,
            "count": len(compact),
            "observations": compact,
            "summary": f"Retrieved {len(compact)} historical reading(s) in last {args.window}.",
            "spoken_summary": f"Retrieved {len(compact)} readings from the last {args.window}.",
        }

    def _tool_check_alerts(self, args: AlertsCheckArgs) -> Dict[str, Any]:
        alerts = self.alert_repo.list_alerts(
            limit=args.limit, unacknowledged_only=args.unacknowledged_only
        )
        spoken = (
            f"There are {len(alerts)} active alert(s)."
            if alerts
            else "There are no unacknowledged alerts."
        )
        if alerts:
            spoken += f" Latest: {alerts[0]['title']}."
        return {
            "count": len(alerts),
            "alerts": alerts,
            "summary": f"Found {len(alerts)} alert(s).",
            "spoken_summary": spoken,
        }

    def _tool_list_thresholds(self, args: ThresholdsListArgs) -> Dict[str, Any]:
        thresholds = self.alert_repo.get_thresholds()
        return {
            "count": len(thresholds),
            "thresholds": thresholds,
            "summary": f"Loaded {len(thresholds)} alert threshold configuration(s).",
            "spoken_summary": f"There are {len(thresholds)} configured alert thresholds.",
        }

    def _tool_search_guidelines(self, args: GuidelineSearchArgs) -> Dict[str, Any]:
        passages = hybrid_retriever.retrieve(
            query=args.query, top_k=args.top_k, specialty=args.specialty
        )
        spoken = (
            f"Found {len(passages)} clinical guideline passage(s). Top match: {passages[0]['title']}."
            if passages
            else "No matching clinical guideline passages were found."
        )
        return {
            "passages": passages,
            "count": len(passages),
            "summary": f"Retrieved {len(passages)} passage(s).",
            "spoken_summary": spoken,
        }

    def _tool_list_docs(self, args: ListDocsArgs) -> Dict[str, Any]:
        docs = self.doc_repo.list_documents()
        compact = [
            {
                "doc_id": d["doc_id"],
                "title": d["title"],
                "publisher": d["publisher"],
                "specialty": d["specialty"],
                "doc_category": d["doc_category"],
                "chunk_count": d["chunk_count"],
            }
            for d in docs
        ]
        return {
            "count": len(compact),
            "documents": compact,
            "summary": f"{len(compact)} indexed document(s) in local knowledge base.",
            "spoken_summary": f"There are {len(compact)} medical reference documents indexed locally.",
        }

    def _tool_summarize_doc(self, args: SummarizeDocArgs) -> Dict[str, Any]:
        doc = self.doc_repo.get_document(args.doc_id)
        if not doc:
            return {
                "found": False,
                "summary": f"Document '{args.doc_id}' not found.",
                "spoken_summary": "Document not found.",
            }
        chunks = self.doc_repo.get_chunks_for_doc(args.doc_id)
        combined = " ".join(c["text"] for c in chunks[:8])
        ext = extractive_attention_summarize(combined, num_sentences=3)
        return {
            "found": True,
            "doc_id": args.doc_id,
            "title": doc["title"],
            "publisher": doc["publisher"],
            "summary": ext["summary"],
            "spoken_summary": f"Summary of {doc['title']}: {ext['summary']}",
        }

    def _tool_device_diagnostics(self, args: DiagnosticsArgs) -> Dict[str, Any]:
        from backend.app.services.xiaozhi_mcp_service import xiaozhi_cloud_bridge, xiaozhi_device_manager

        devices = self.telemetry_repo.get_devices()
        connected_count = sum(1 for d in devices if d.get("connected"))
        docs = self.doc_repo.list_documents()
        xz_sessions = xiaozhi_device_manager.active_count
        xz_cloud = xiaozhi_cloud_bridge.is_connected
        return {
            "devices": devices,
            "connected_devices": connected_count,
            "document_count": len(docs),
            "xiaozhi": {
                "enabled": settings.XIAOZHI_ENABLED,
                "device_ws_enabled": settings.XIAOZHI_DEVICE_WS_ENABLED,
                "active_device_sessions": xz_sessions,
                "cloud_mcp_connected": xz_cloud,
            },
            "summary": (
                f"{connected_count} connected of {len(devices)} registered ESP32 device(s), "
                f"XiaoZhi WS sessions={xz_sessions}, Cloud MCP connected={xz_cloud}, {len(docs)} reference doc(s)."
            ),
            "spoken_summary": (
                f"{connected_count} ESP32 sensor device currently connected, {xz_sessions} XiaoZhi voice terminal connected, "
                f"and {len(docs)} reference documents indexed."
            ),
        }

    def _tool_latest_vision_wellness(self, args: VisionReadArgs) -> Dict[str, Any]:
        if not settings.VISION_ENABLED:
            return {
                "enabled": False,
                "available": False,
                "summary": "Health Vision subsystem is disabled.",
                "spoken_summary": "Health Vision monitoring is currently disabled.",
            }
        from backend.app.vision.repository import vision_repository

        consent = vision_repository.get_consent()
        latest = vision_repository.get_latest_observation()
        if not consent.facial_analysis_consent or consent.paused:
            return {
                "enabled": True,
                "available": False,
                "consent_active": False,
                "paused": consent.paused,
                "summary": "Facial wellness monitoring is paused or consent has not been enabled.",
                "spoken_summary": "Health Vision monitoring requires active consent and cannot read cues while paused.",
            }
        if latest is None:
            return {
                "enabled": True,
                "available": False,
                "consent_active": True,
                "summary": "No recent consented vision observation available within the 24-hour retention window.",
                "spoken_summary": "No recent vision observation has been recorded in the last 24 hours.",
            }
        data = latest.model_dump()
        return {
            "enabled": True,
            "available": True,
            "consent_active": True,
            "observation": data,
            "summary": (
                f"Latest vision cue ({latest.observed_at}): expression={latest.predicted_expression or 'unavailable'}, "
                f"drowsiness={latest.drowsiness_state}, posture={latest.posture_cue or 'unavailable'}. "
                f"{latest.disclaimer}"
            ),
            "spoken_summary": (
                f"Latest vision check shows drowsiness state {latest.drowsiness_state} and estimated expression "
                f"{latest.predicted_expression or 'unavailable'}. These are visual cues only, not a diagnosis."
            ),
        }

    def _tool_vision_recommendations(self, args: VisionReadArgs) -> Dict[str, Any]:
        if not settings.VISION_ENABLED:
            return {
                "enabled": False,
                "count": 0,
                "recommendations": [],
                "summary": "Health Vision subsystem is disabled.",
                "spoken_summary": "Health Vision wellness recommendations are disabled.",
            }
        from backend.app.vision.repository import vision_repository

        recs = [r.model_dump(exclude={"events"}) for r in vision_repository.list_recommendations(limit=args.limit)]
        checkins = [c.model_dump() for c in vision_repository.list_checkins(limit=3)]
        return {
            "enabled": True,
            "count": len(recs),
            "recommendations": recs,
            "recent_checkins": checkins,
            "summary": f"{len(recs)} multi-agent wellness recommendation run(s) and {len(checkins)} check-in(s) retrieved.",
            "spoken_summary": f"There are {len(recs)} recent wellness suggestion runs recorded.",
        }

    def _tool_latest_vision_observation(self, args: VisionAnalysisLookupArgs) -> Dict[str, Any]:
        if not settings.VISION_ENABLED:
            return {"enabled": False, "available": False, "summary": "Health Vision subsystem is disabled."}
        from backend.app.vision.explainability import vision_analysis_cache
        from backend.app.vision.repository import vision_repository

        consent = vision_repository.get_consent()
        if not consent.facial_analysis_consent or consent.paused:
            return {
                "enabled": True,
                "available": False,
                "consent_active": False,
                "paused": consent.paused,
                "summary": "Facial analysis is paused or consent has not been enabled.",
            }

        entry = (
            vision_analysis_cache.get(args.analysis_id)
            if args.analysis_id
            else vision_analysis_cache.get_latest(session_id=args.session_id)
        )
        latest = vision_repository.get_latest_observation()
        if entry is None and latest is None:
            return {
                "enabled": True,
                "available": False,
                "consent_active": True,
                "summary": "No consented vision observation has been recorded yet.",
            }
        obs_dict = entry.observation_summary if entry is not None else latest.model_dump()
        obs_dict = {k: v for k, v in obs_dict.items() if k != "gradcam"}
        return {
            "enabled": True,
            "available": True,
            "consent_active": True,
            "analysis_id": entry.analysis_id if entry is not None else None,
            "observation": obs_dict,
            "summary": (
                f"Latest CV observation ({obs_dict.get('observed_at')}, source={obs_dict.get('source_type')}): "
                f"expression={obs_dict.get('predicted_expression') or 'unavailable'} "
                f"(conf={obs_dict.get('confidence')}), drowsiness={obs_dict.get('drowsiness_state')}, "
                f"EAR={obs_dict.get('ear_value')}, temporal={obs_dict.get('temporal_expression') or 'collecting'}, "
                f"track={obs_dict.get('track_id') or 'none'}."
            ),
        }

    def _tool_vision_analysis_details(self, args: VisionAnalysisLookupArgs) -> Dict[str, Any]:
        if not settings.VISION_ENABLED:
            return {"enabled": False, "available": False, "summary": "Health Vision subsystem is disabled."}
        from backend.app.vision.explainability import vision_analysis_cache

        entry = (
            vision_analysis_cache.get(args.analysis_id)
            if args.analysis_id
            else vision_analysis_cache.get_latest(session_id=args.session_id)
        )
        if entry is None:
            return {
                "enabled": True,
                "available": False,
                "summary": "No active-session ephemeral CV analysis found in memory. Analyze a frame first.",
            }
        breakdown = entry.to_breakdown_dict(include_images=False)
        # Strip any base64 image fields from cached Grad-CAM before sending to LLM
        gc = breakdown.get("latest_gradcam")
        if isinstance(gc, dict):
            breakdown["latest_gradcam"] = {
                k: v for k, v in gc.items() if not str(k).endswith("_data_uri")
            }
        breakdown.pop("artifacts", None)
        return {
            "enabled": True,
            "available": True,
            "analysis": breakdown,
            "summary": (
                f"Analysis {entry.analysis_id} ({entry.source_type}, track={entry.track_id}): "
                f"model={entry.fer_model_label}, T={entry.fer_temperature}, "
                f"total_ms={entry.stage_timings_ms.get('total_ms')}, "
                f"gradcam_classes={list(entry.gradcam_by_class.keys())}."
            ),
        }

    def _tool_vision_processing_breakdown(self, args: VisionAnalysisLookupArgs) -> Dict[str, Any]:
        if not settings.VISION_ENABLED:
            return {"enabled": False, "available": False, "summary": "Health Vision subsystem is disabled."}
        from backend.app.vision.explainability import vision_analysis_cache

        entry = (
            vision_analysis_cache.get(args.analysis_id)
            if args.analysis_id
            else vision_analysis_cache.get_latest(session_id=args.session_id)
        )
        if entry is None:
            return {
                "enabled": True,
                "available": False,
                "stages": [],
                "timings_ms": {},
                "summary": "No active-session CV stage breakdown is in memory yet.",
            }
        skipped = [s["stage"] for s in entry.processing_stages if s.get("status") in ("skipped", "unavailable", "rejected")]
        return {
            "enabled": True,
            "available": True,
            "analysis_id": entry.analysis_id,
            "stages": entry.processing_stages,
            "timings_ms": entry.stage_timings_ms,
            "skipped_or_unavailable_stages": skipped,
            "summary": (
                f"Pipeline ran {len(entry.processing_stages)} stage(s) in {entry.stage_timings_ms.get('total_ms', 0)} ms. "
                f"Skipped/unavailable/rejected: {', '.join(skipped) if skipped else 'none'}."
            ),
        }

    def _tool_vision_model_status(self, args: DiagnosticsArgs) -> Dict[str, Any]:
        if not settings.VISION_ENABLED:
            return {"enabled": False, "models": [], "summary": "Health Vision subsystem is disabled."}
        from backend.app.vision.registry import vision_model_registry

        items = [m.model_dump() for m in vision_model_registry.inspect_all()]
        ready_count = sum(1 for m in items if m.get("status") == "ready")
        return {
            "enabled": True,
            "ready_count": ready_count,
            "total_models": len(items),
            "models": items,
            "summary": (
                f"{ready_count}/{len(items)} Health Vision checkpoints are ready and SHA-256 verified. "
                "Ontologies are kept strictly separate: 7-class FER-2013, 6-class CREMA-D temporal, "
                "10-class LeapGestRecog hand gesture, and 6-class DIU experimental eye CNN."
            ),
        }

    def _tool_latest_drowsiness_observation(self, args: VisionAnalysisLookupArgs) -> Dict[str, Any]:
        if not settings.VISION_ENABLED:
            return {"enabled": False, "available": False, "summary": "Health Vision subsystem is disabled."}
        from backend.app.vision.explainability import vision_analysis_cache
        from backend.app.vision.repository import vision_repository

        consent = vision_repository.get_consent()
        entry = (
            vision_analysis_cache.get(args.analysis_id)
            if args.analysis_id
            else vision_analysis_cache.get_latest(session_id=args.session_id)
        )
        latest = vision_repository.get_latest_observation()
        if not consent.drowsiness_alerts_consent:
            return {
                "enabled": True,
                "available": False,
                "consent_active": False,
                "summary": "EAR drowsiness monitoring consent is currently disabled.",
            }
        if entry is not None and entry.ear_details:
            ed = entry.ear_details
            return {
                "enabled": True,
                "available": True,
                "analysis_id": entry.analysis_id,
                "ear_details": ed,
                "summary": (
                    f"EAR drowsiness ({ed.get('drowsiness_state')}): combined EAR={ed.get('combined_ear')}, "
                    f"left={ed.get('left_ear')}, right={ed.get('right_ear')}, threshold={ed.get('threshold')}, "
                    f"consecutive_low={ed.get('consecutive_low_frames')}, method={ed.get('landmarks_method')}."
                ),
            }
        if latest is None:
            return {"enabled": True, "available": False, "summary": "No drowsiness observation recorded yet."}
        return {
            "enabled": True,
            "available": True,
            "ear_details": {
                "combined_ear": latest.ear_value,
                "left_ear": latest.left_ear,
                "right_ear": latest.right_ear,
                "drowsiness_state": latest.drowsiness_state,
                "drowsiness_duration_s": latest.drowsiness_duration_s,
            },
            "summary": f"Latest persisted EAR={latest.ear_value}, state={latest.drowsiness_state}, duration={latest.drowsiness_duration_s}s.",
        }

    def _tool_vision_confidence_details(self, args: VisionAnalysisLookupArgs) -> Dict[str, Any]:
        if not settings.VISION_ENABLED:
            return {"enabled": False, "available": False, "summary": "Health Vision subsystem is disabled."}
        from backend.app.vision.explainability import vision_analysis_cache
        from backend.app.vision.repository import vision_repository

        entry = (
            vision_analysis_cache.get(args.analysis_id)
            if args.analysis_id
            else vision_analysis_cache.get_latest(session_id=args.session_id)
        )
        latest = vision_repository.get_latest_observation()
        if entry is not None:
            obs = entry.observation_summary
            return {
                "enabled": True,
                "available": True,
                "analysis_id": entry.analysis_id,
                "predicted_expression": obs.get("predicted_expression"),
                "calibrated_confidence": obs.get("confidence"),
                "expression_probs": obs.get("expression_probs", {}),
                "temperature": entry.fer_temperature,
                "abstention_threshold": entry.fer_abstention_threshold,
                "abstained": obs.get("predicted_expression") == "uncertain",
                "inference_status": obs.get("inference_status"),
                "model_label": entry.fer_model_label,
                "model_sha256": entry.fer_sha256,
                "ontology": "7-class FER-2013 (separate from 6-class CREMA-D temporal)",
                "summary": (
                    f"Model {entry.fer_model_label} predicted '{obs.get('predicted_expression')}' "
                    f"with calibrated confidence {obs.get('confidence')} (T={entry.fer_temperature}, "
                    f"abstention threshold={entry.fer_abstention_threshold})."
                ),
            }
        if latest is None:
            return {"enabled": True, "available": False, "summary": "No CV confidence record available yet."}
        return {
            "enabled": True,
            "available": True,
            "predicted_expression": latest.predicted_expression,
            "calibrated_confidence": latest.confidence,
            "expression_probs": latest.expression_probs,
            "summary": f"Persisted prediction '{latest.predicted_expression}' with confidence {latest.confidence}.",
        }

    def _tool_retrieve_vision_wellness_guidance(self, args: VisionWellnessRagArgs) -> Dict[str, Any]:
        if not settings.VISION_ENABLED:
            return {"enabled": False, "passages": [], "summary": "Health Vision subsystem is disabled."}
        from backend.app.vision.explainability import vision_analysis_cache
        from backend.app.vision.repository import vision_repository

        entry = vision_analysis_cache.get_latest(session_id=args.session_id)
        latest = vision_repository.get_latest_observation()
        cue_bits: List[str] = []
        if entry is not None:
            obs = entry.observation_summary
            if obs.get("predicted_expression"):
                cue_bits.append(f"expression cue {obs['predicted_expression']}")
            if obs.get("drowsiness_state") and obs.get("drowsiness_state") != "unavailable":
                cue_bits.append(f"drowsiness {obs['drowsiness_state']}")
        elif latest is not None:
            if latest.predicted_expression:
                cue_bits.append(f"expression cue {latest.predicted_expression}")
            if latest.drowsiness_state and latest.drowsiness_state != "unavailable":
                cue_bits.append(f"drowsiness {latest.drowsiness_state}")

        enriched_query = args.question
        if cue_bits:
            enriched_query = f"{args.question} ({', '.join(cue_bits)} wellness eye strain break guidance)"
        res = hybrid_retriever.retrieve(enriched_query, top_k=args.top_k)
        passages = res.get("passages", []) if isinstance(res, dict) else list(res or [])
        conf = float(res.get("confidence", 0.0)) if isinstance(res, dict) else (
            float(passages[0].get("rerank_score") or passages[0].get("rrf_score") or 0.0) if passages else 0.0
        )
        for p in passages:
            pub = str(p.get("publisher") or "").lower()
            p["evidence_category"] = (
                "clinical_guideline"
                if any(k in pub for k in ("who", "mohfw", "aha", "cdc", "nih", "nice"))
                else "educational_or_research_reference"
            )
        return {
            "enabled": True,
            "query_used": enriched_query,
            "confidence": round(conf, 4),
            "passages": passages,
            "summary": (
                f"Retrieved {len(passages)} hybrid RAG passage(s) for vision wellness guidance "
                f"(top_score={conf:.2f}); clinical guidelines and educational references are distinguished."
            ),
        }

    def _tool_get_vision_alerts(self, args: VisionAnalysisLookupArgs) -> Dict[str, Any]:
        if not settings.VISION_ENABLED:
            return {"enabled": False, "health_alerts": [], "vision_cautions": [], "summary": "Health Vision subsystem is disabled."}
        from backend.app.vision.sensor_fusion import build_multimodal_summary

        mm = build_multimodal_summary(session_id=args.session_id or "default-vision-session", top_k=2)
        return {
            "enabled": True,
            "health_alerts": mm["health_alerts"],
            "vision_cautions": mm["vision_cautions"],
            "suggestions": mm["suggestions"],
            "summary": (
                f"{len(mm['health_alerts'])} active health alert(s) and {len(mm['vision_cautions'])} CV caution(s). "
                f"{mm['plain_briefing']}"
            ),
        }

    def _tool_get_wellness_workflow_status(self, args: VisionAnalysisLookupArgs) -> Dict[str, Any]:
        if not settings.VISION_ENABLED:
            return {"enabled": False, "status": {}, "summary": "Health Vision subsystem is disabled."}
        from backend.app.vision.multi_agent import wellness_multi_agent_service

        st = wellness_multi_agent_service.get_orchestration_status(
            session_id=args.session_id or "default-vision-session"
        )
        return {
            "enabled": True,
            "workflow_status": st,
            "summary": (
                f"6-Agent Auto-Orchestration state={st['state']} (auto={st['auto_enabled']}, "
                f"busy={st['user_busy']}, window={st['valid_observations_in_window']}/{st['required_observations']}, "
                f"cooldown_rem={st['cooldown_remaining_s']}s): {st['detail']}"
            ),
        }


agent_tool_registry = AgentToolRegistry()
