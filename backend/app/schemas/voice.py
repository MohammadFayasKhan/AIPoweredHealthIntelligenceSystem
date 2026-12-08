"""
Data contracts for Groq Speech-to-Text (STT) and Text-to-Speech (TTS).
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500)
    provider: Optional[str] = Field(default=None)
    voice: str = Field(default="troy")
    reference_id: Optional[str] = Field(default=None)
    language: str = Field(default="en")
    exact_text: bool = Field(default=True)
    fallback_enabled: Optional[bool] = Field(default=None)


class VoiceCapabilitiesResponse(BaseModel):
    stt_model: str
    stt_configured: bool
    stt_supported_languages: List[str]
    tts_model: str
    tts_configured: bool
    tts_supported_languages: List[str]
    tts_voices: List[str]
    tts_format: str
    multilingual_note: str


class STTResponse(BaseModel):
    text: str
    language: str
    model: str
    duration_ms: float


class VoiceConverseResponse(BaseModel):
    session_id: str
    transcript: str
    stt_language: str
    stt_model: str
    answer: str
    intent: str
    guardrail_status: str
    speech_summary: Optional[str] = None
    speech_summary_status: str = "ready"
    speech_unavailable_reason: Optional[str] = None
    tts_generated: bool
    tts_provider_used: Optional[str] = None
    tts_model_used: Optional[str] = None
    tts_fallback_used: bool = False
    tts_voice: Optional[str] = None
    tts_fallback_reason: Optional[str] = None
    audio_mime_type: Optional[str] = None
    audio_base64: Optional[str] = None
    audio_base64_wav: Optional[str] = None
    citations: list = Field(default_factory=list)
    tool_calls: list = Field(default_factory=list)
    disclaimer: str
    latency_ms: float
