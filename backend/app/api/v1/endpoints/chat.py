"""
Grounded medical-information RAG chatbot, session history, & tool-audit endpoints.
Supports synchronous (`POST /ask`), Server-Sent Events streaming (`POST /stream`),
and persistent real user conversation history (solo delete & clear-all).
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.app.db.repositories import (
    AuditAndSettingsRepository,
    ConversationRepository,
    TelemetryRepository,
)
from backend.app.schemas.rag import ChatAskRequest, ChatSuggestionsRequest
from backend.app.services.chatbot_orchestrator import (
    _build_contextual_suggestions,
    chatbot_orchestrator,
)

router = APIRouter()


class CreateSessionRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=120)
    channel: str = Field(default="web_chat", max_length=40)


@router.get("/sessions")
async def list_chat_sessions(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
    sessions = ConversationRepository().list_sessions(limit=limit)
    return {"count": len(sessions), "sessions": sessions}


@router.post("/sessions")
async def create_chat_session(req: Optional[CreateSessionRequest] = None) -> Dict[str, Any]:
    body = req or CreateSessionRequest()
    sess = ConversationRepository().create_session(
        channel=body.channel,
        title=body.title or "New Health Conversation",
    )
    return {"status": "created", "session": sess}


@router.get("/sessions/{session_id}")
async def get_chat_session(session_id: str) -> Dict[str, Any]:
    repo = ConversationRepository()
    sess = repo.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    msgs = repo.get_session_messages(session_id, limit=200)
    return {"session": sess, "messages": msgs}


@router.delete("/sessions/{session_id}")
async def delete_chat_session(session_id: str) -> Dict[str, Any]:
    deleted = ConversationRepository().delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return {"status": "deleted", "session_id": session_id}


@router.delete("/sessions")
async def delete_all_chat_sessions() -> Dict[str, Any]:
    deleted_count = ConversationRepository().delete_all_sessions()
    return {"status": "cleared", "deleted_count": deleted_count}


@router.post("/ask")
async def chat_ask(req: ChatAskRequest) -> Dict[str, Any]:
    history = [h.model_dump() for h in req.history]
    return await chatbot_orchestrator.handle_turn(
        query=req.query,
        session_id=req.session_id,
        channel="web_chat",
        history=history,
        max_tool_calls=req.max_tool_calls,
    )


@router.post("/stream")
async def chat_stream(req: ChatAskRequest) -> StreamingResponse:
    history = [h.model_dump() for h in req.history]

    async def event_generator():
        try:
            async for event in chatbot_orchestrator.stream_turn(
                query=req.query,
                session_id=req.session_id,
                channel="web_chat",
                history=history,
                max_tool_calls=req.max_tool_calls,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            err_evt = {"type": "error", "data": {"message": str(exc)}}
            yield f"data: {json.dumps(err_evt)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/suggestions")
async def chat_suggestions(req: ChatSuggestionsRequest) -> Dict[str, Any]:
    obs = TelemetryRepository().get_latest_observation()
    suggs = _build_contextual_suggestions(
        intent="general",
        raw_snapshot=obs,
        has_alerts=False,
        has_citations=bool(req.last_assistant_response),
    )
    return {"suggestions": suggs}


@router.get("/tools/logs")
async def list_tool_execution_logs(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
    logs = AuditAndSettingsRepository().list_tool_logs(limit=limit)
    return {"count": len(logs), "logs": logs}
