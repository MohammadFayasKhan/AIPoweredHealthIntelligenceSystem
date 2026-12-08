"""
Browser voice interaction endpoints powered by independent Groq STT and Groq TTS credentials.
"""

from __future__ import annotations

import base64
import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field

from backend.app.schemas.voice import TTSRequest
from backend.app.services.chatbot_orchestrator import chatbot_orchestrator
from backend.app.services.groq_speech import GroqSpeechError, groq_speech_service
from backend.app.services.tts_router import (
    TTSRoutingError,
    get_all_tts_providers_status,
    synthesize_with_provider,
)

router = APIRouter()


class TranscribeJsonRequest(BaseModel):
    audio_base64: str = Field(..., min_length=16)
    filename: str = Field(default="recording.webm")
    content_type: str = Field(default="audio/webm")
    language: Optional[str] = None


@router.get("/providers/status")
async def tts_providers_status(refresh: bool = False) -> Dict[str, Any]:
    return await get_all_tts_providers_status(force_refresh=refresh)


@router.get("/capabilities")
async def voice_capabilities() -> Dict[str, Any]:
    caps = groq_speech_service.get_capabilities()
    caps["tts_providers"] = await get_all_tts_providers_status(force_refresh=False)
    return caps


@router.post("/transcribe")
@router.post("/stt", include_in_schema=False)
async def transcribe_audio(
    file: UploadFile = File(...),
    language: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    audio_bytes = await file.read()
    try:
        return await groq_speech_service.transcribe(
            audio_bytes=audio_bytes,
            filename=file.filename or "audio.webm",
            content_type=file.content_type or "audio/webm",
            language=language,
        )
    except GroqSpeechError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/transcribe-json")
async def transcribe_audio_json(req: TranscribeJsonRequest) -> Dict[str, Any]:
    raw_b64 = req.audio_base64
    if "," in raw_b64 and raw_b64.startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        audio_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 audio payload.") from exc

    try:
        return await groq_speech_service.transcribe(
            audio_bytes=audio_bytes,
            filename=req.filename,
            content_type=req.content_type,
            language=req.language,
        )
    except GroqSpeechError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/synthesize")
@router.post("/tts", include_in_schema=False)
async def synthesize_speech(req: TTSRequest) -> Response:
    try:
        res = await synthesize_with_provider(
            text=req.text,
            provider=req.provider,
            voice=req.voice,
            reference_id=req.reference_id,
            language=req.language,
            exact_text=req.exact_text,
            fallback_enabled=req.fallback_enabled,
        )
    except TTSRoutingError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    headers = {
        "X-TTS-Provider-Requested": res["requested_provider"],
        "X-TTS-Provider-Used": res["provider_used"],
        "X-TTS-Fallback-Used": str(res["fallback_used"]).lower(),
        "X-TTS-Model": res["model_used"],
    }
    if res.get("fallback_reason"):
        headers["X-TTS-Fallback-Reason"] = str(res["fallback_reason"])
    return Response(content=res["audio_bytes"], media_type=res["media_type"], headers=headers)


@router.post("/converse")
async def voice_converse(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
    language: str = Form(default="en"),
    voice: str = Form(default="troy"),
    tts_provider: Optional[str] = Form(default=None),
    tts_fallback_enabled: Optional[bool] = Form(default=None),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    audio_bytes = await file.read()
    try:
        stt = await groq_speech_service.transcribe(
            audio_bytes=audio_bytes,
            filename=file.filename or "voice.webm",
            content_type=file.content_type or "audio/webm",
            language=None if language == "auto" else language,
        )
    except GroqSpeechError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    transcript = stt["text"]
    if not transcript:
        raise HTTPException(status_code=422, detail="No speech detected in audio recording.")

    rag_resp = await chatbot_orchestrator.handle_turn(
        query=transcript,
        session_id=session_id,
        channel="browser_voice",
    )

    tts_lang = stt.get("language", language) if language == "auto" else language
    speech_summary = rag_resp.get("speech_summary")
    speech_status = rag_resp.get("speech_summary_status", "unavailable")
    speech_reason = rag_resp.get("speech_unavailable_reason")

    audio_bytes_out: Optional[bytes] = None
    media_type: Optional[str] = None
    chosen_voice: Optional[str] = None
    provider_used: Optional[str] = None
    model_used: Optional[str] = None
    fallback_used = False
    fallback: Optional[str] = None

    if speech_summary and speech_status == "ready":
        try:
            tts_res = await synthesize_with_provider(
                text=speech_summary,
                provider=tts_provider,
                voice=voice,
                language=tts_lang,
                exact_text=True,
                fallback_enabled=tts_fallback_enabled,
            )
            audio_bytes_out = tts_res["audio_bytes"]
            media_type = tts_res["media_type"]
            chosen_voice = tts_res["voice_used"]
            provider_used = tts_res["provider_used"]
            model_used = tts_res["model_used"]
            fallback_used = bool(tts_res["fallback_used"])
            fallback = tts_res.get("fallback_reason")
        except TTSRoutingError as exc:
            fallback = str(exc)
    else:
        fallback = speech_reason or "Spoken summary unavailable; written response preserved."

    audio_b64 = base64.b64encode(audio_bytes_out).decode("ascii") if audio_bytes_out else None

    return {
        "session_id": rag_resp["session_id"],
        "transcript": transcript,
        "stt_language": stt.get("language", language),
        "stt_model": stt["model"],
        "answer": rag_resp["answer"],
        "intent": rag_resp["intent"],
        "guardrail_status": rag_resp["guardrail_status"],
        "speech_summary": speech_summary,
        "speech_summary_status": speech_status,
        "speech_unavailable_reason": speech_reason,
        "tts_generated": audio_bytes_out is not None,
        "tts_provider_used": provider_used,
        "tts_model_used": model_used,
        "tts_fallback_used": fallback_used,
        "tts_voice": chosen_voice,
        "tts_fallback_reason": fallback,
        "audio_mime_type": media_type,
        "audio_base64": audio_b64,
        "audio_base64_wav": audio_b64 if media_type == "audio/wav" else None,
        "citations": rag_resp["citations"],
        "tool_calls": rag_resp["tool_calls"],
        "suggestions": rag_resp.get("suggestions", []),
        "disclaimer": rag_resp["disclaimer"],
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
