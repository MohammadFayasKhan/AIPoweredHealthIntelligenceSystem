"""
Liveness, readiness, model-availability, and system diagnostics endpoints.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from fastapi import APIRouter, Response

from backend.app.config import mask_secret, settings
from backend.app.db.engine import get_engine
from backend.app.db.repositories import AuditAndSettingsRepository, DocumentRepository, TelemetryRepository
from backend.app.nlp.embeddings import embedding_service
from backend.app.nlp.generation_lab import generation_lab_service
from backend.app.nlp.sequence_models import intent_classifier_service
from backend.app.nlp.summarization import summarization_service
from backend.app.rag.vector_store import faiss_store
from backend.app.services.fish_speech import fish_speech_service
from backend.app.services.groq_llm import groq_llm_service
from backend.app.services.groq_speech import groq_speech_service
from backend.app.services.xiaozhi_mcp_service import xiaozhi_cloud_bridge, xiaozhi_device_manager

router = APIRouter()
_START_TIME = time.monotonic()


def get_uptime_seconds() -> float:
    return round(time.monotonic() - _START_TIME, 2)


@router.get("/health")
async def health_summary() -> Dict[str, Any]:
    return {
        "status": "ok",
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
        "uptime_seconds": get_uptime_seconds(),
        "faiss_vectors": faiss_store.total_vectors,
    }


@router.get("/health/live")
async def health_live() -> Dict[str, Any]:
    return {"status": "alive", "uptime_seconds": get_uptime_seconds()}


@router.get("/health/ready")
async def health_ready(response: Response) -> Dict[str, Any]:
    sqlite_ok = False
    try:
        with get_engine().read_only() as conn:
            conn.execute("SELECT 1").fetchone()
            sqlite_ok = True
    except Exception:
        sqlite_ok = False

    faiss_ok = faiss_store.is_loaded
    status = "ready" if (sqlite_ok and faiss_ok) else ("degraded" if sqlite_ok else "unready")
    if not sqlite_ok:
        response.status_code = 503

    return {
        "status": status,
        "sqlite": "ok" if sqlite_ok else "error",
        "faiss_loaded": faiss_ok,
        "faiss_vectors": faiss_store.total_vectors,
        "intent_models": intent_classifier_service.status,
    }


@router.get("/models/status")
async def models_status() -> Dict[str, Any]:
    manifest_path = settings.models_dir / "RELEASE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    return {
        "local_nlp_models": {
            "embedding_model": settings.EMBEDDING_MODEL_NAME,
            "embedding_loaded": embedding_service.is_loaded,
            "bilstm_attention_loaded": intent_classifier_service.status["bilstm_loaded"],
            "distilbert_intent_loaded": intent_classifier_service.status["distilbert_loaded"],
            "summarizer_model": settings.SUMMARIZATION_MODEL_NAME,
            "summarizer_loaded": summarization_service.is_loaded,
            "causal_lm_model": settings.CAUSAL_LM_MODEL_NAME,
            "causal_lm_loaded": generation_lab_service.is_loaded,
        },
        "groq_models": {
            "llm_model": settings.GROQ_LLM_MODEL,
            "llm_key_status": mask_secret(settings.GROQ_LLM_API_KEY),
            "llm_configured": groq_llm_service.is_configured,
            "stt_model": settings.GROQ_STT_MODEL,
            "stt_key_status": mask_secret(settings.GROQ_STT_API_KEY),
            "stt_configured": groq_speech_service.stt_configured,
            "tts_model": settings.GROQ_TTS_MODEL,
            "tts_key_status": mask_secret(settings.GROQ_TTS_API_KEY),
            "tts_configured": groq_speech_service.tts_configured,
        },
        "fish_audio_tts": {
            "model": settings.FISH_TTS_MODEL,
            "reference_id": settings.FISH_TTS_REFERENCE_ID,
            "format": settings.FISH_TTS_FORMAT,
            "key_status": mask_secret(settings.FISH_API_KEY),
            "configured": fish_speech_service.is_configured,
        },
        "release_manifest": manifest,
    }


@router.get("/diagnostics")
async def system_diagnostics() -> Dict[str, Any]:
    doc_repo = DocumentRepository()
    tel_repo = TelemetryRepository()
    audit_repo = AuditAndSettingsRepository()

    devices = tel_repo.get_devices()
    docs = doc_repo.list_documents()
    events = audit_repo.list_events(limit=25)

    components: List[Dict[str, Any]] = [
        {
            "name": "SQLite Persistence",
            "status": "ready",
            "detail": f"{len(docs)} documents, {len(devices)} registered ESP32 device(s)",
        },
        {
            "name": "FAISS Vector Store",
            "status": "ready" if faiss_store.total_vectors > 0 else "degraded",
            "detail": f"{faiss_store.total_vectors} indexed embeddings ({settings.EMBEDDING_MODEL_NAME})",
        },
        {
            "name": "Groq LLM Inference",
            "status": "ready" if groq_llm_service.is_configured else "unavailable",
            "detail": f"{settings.GROQ_LLM_MODEL} ({mask_secret(settings.GROQ_LLM_API_KEY)})",
        },
        {
            "name": "Groq Speech (STT & TTS)",
            "status": "ready" if (groq_speech_service.stt_configured and groq_speech_service.tts_configured) else "degraded",
            "detail": f"STT: {settings.GROQ_STT_MODEL} | TTS: {settings.GROQ_TTS_MODEL}",
        },
        {
            "name": "Fish Audio TTS",
            "status": "ready" if fish_speech_service.is_configured else "unconfigured",
            "detail": (
                f"{settings.FISH_TTS_MODEL} ({settings.FISH_TTS_FORMAT}, ref={settings.FISH_TTS_REFERENCE_ID[:8]}...)"
                if fish_speech_service.is_configured
                else "Missing FISH_API_KEY on backend"
            ),
        },
        {
            "name": "XiaoZhi Embedded Voice",
            "status": "ready" if settings.XIAOZHI_DEVICE_WS_ENABLED else "disabled",
            "detail": f"{xiaozhi_device_manager.active_count} active device WS | Cloud MCP connected={xiaozhi_cloud_bridge.is_connected}",
        },
        {
            "name": "Local Intent Classifiers",
            "status": "ready" if intent_classifier_service.status["distilbert_loaded"] else "degraded",
            "detail": f"BiLSTM={intent_classifier_service.status['bilstm_loaded']}, DistilBERT={intent_classifier_service.status['distilbert_loaded']}",
        },
    ]

    return {
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
        "uptime_seconds": get_uptime_seconds(),
        "components": components,
        "devices": devices,
        "recent_events": events,
    }
