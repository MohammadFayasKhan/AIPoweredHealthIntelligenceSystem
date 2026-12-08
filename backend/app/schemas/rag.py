"""
Data contracts for medical document ingestion, hybrid retrieval, citations, and RAG chat.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DocumentSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    specialty: Optional[str] = None
    doc_category: Optional[str] = None
    doc_id: Optional[str] = None


class RetrievedPassage(BaseModel):
    marker: str
    chunk_id: str
    doc_id: str
    title: str
    publisher: str
    specialty: str
    doc_category: str
    version: str
    license: str
    section_path: str
    page_start: int
    page_end: int
    dense_score: float
    bm25_score: float
    rrf_score: float
    rerank_score: float
    text: str


class ChatHistoryMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=12000)
    intent: Optional[str] = None


class ChatAskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = None
    history: List[ChatHistoryMessage] = Field(default_factory=list, max_length=20)
    max_tool_calls: int = Field(default=4, ge=0, le=6)


class ChatSuggestionsRequest(BaseModel):
    last_user_query: Optional[str] = None
    last_assistant_response: Optional[str] = None


class ToolCallTrace(BaseModel):
    tool_name: str
    arguments: Dict[str, Any]
    permission_level: str
    status: str
    duration_ms: float
    summary: str
    data: Dict[str, Any] = Field(default_factory=dict)


class CitationReference(BaseModel):
    marker: str
    chunk_id: str
    doc_id: str
    title: str
    publisher: str
    doc_category: str
    section_path: str
    page_start: int
    page_end: int
    excerpt: str
    score: float


class ChatAskResponse(BaseModel):
    session_id: str
    answer: str
    intent: str
    intent_confidence: float
    entities: List[Dict[str, Any]]
    guardrail_status: str
    evidence_confidence: float
    citations: List[CitationReference]
    tool_calls: List[ToolCallTrace]
    raw_sensor_snapshot: Optional[Dict[str, Any]] = None
    derived_analytics_snapshot: Optional[Dict[str, Any]] = None
    suggestions: List[str] = Field(default_factory=list)
    speech_summary: Optional[str] = None
    speech_summary_status: str = "ready"
    speech_unavailable_reason: Optional[str] = None
    disclaimer: str
    model_used: str
    latency_ms: float
    refused: bool = False
