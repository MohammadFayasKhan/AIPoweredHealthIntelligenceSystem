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

    def register(self, tool: RegisteredTool) -> None:
        self._tools[tool.name] = tool

    def list_tools(self) -> List[Dict[str, Any]]:
        return [t.to_mcp_schema() for t in self._tools.values()]

    def list_openai_tools(self) -> List[Dict[str, Any]]:
        return [t.to_openai_tool() for t in self._tools.values()]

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
        if not tool:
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


agent_tool_registry = AgentToolRegistry()
