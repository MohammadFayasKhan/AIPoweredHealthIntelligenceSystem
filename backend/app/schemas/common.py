"""
Shared API error, freshness, and service status schemas.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class FreshnessEnum(str, Enum):
    LIVE = "LIVE"
    RECENT = "RECENT"
    STALE = "STALE"
    OFFLINE = "OFFLINE"
    NO_DATA = "NO_DATA"
    USER_ENTERED = "USER_ENTERED"


class ErrorResponse(BaseModel):
    status: str = "error"
    error_code: str
    message: str
    recovery_hint: Optional[str] = None
    request_id: Optional[str] = None


class ComponentStatus(BaseModel):
    name: str
    status: str  # ready | degraded | unavailable | disabled
    detail: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SystemDiagnosticsResponse(BaseModel):
    app_name: str
    version: str
    environment: str
    uptime_seconds: float
    sqlite_status: str
    faiss_chunks_indexed: int
    groq_llm_configured: str
    groq_stt_configured: str
    groq_tts_configured: str
    components: list[ComponentStatus]
