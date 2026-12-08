"""
XiaoZhi AI embedded voice assistant WebSocket endpoint (`WS /api/v1/xiaozhi/ws`),
MCP tool discovery/execution endpoints, and device status reporting.
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, WebSocket

from backend.app.config import settings
from backend.app.schemas.xiaozhi import MCPExecuteRequest, XiaoZhiChatRequest
from backend.app.services.agent_tools import agent_tool_registry
from backend.app.services.chatbot_orchestrator import chatbot_orchestrator
from backend.app.services.xiaozhi_mcp_service import (
    mask_mcp_token,
    xiaozhi_cloud_bridge,
    xiaozhi_device_manager,
)

router = APIRouter()


@router.get("/status")
async def xiaozhi_status() -> Dict[str, Any]:
    ep = xiaozhi_cloud_bridge.get_endpoint()
    return {
        "enabled": settings.XIAOZHI_ENABLED,
        "device_ws_enabled": settings.XIAOZHI_DEVICE_WS_ENABLED,
        "active_device_sessions": xiaozhi_device_manager.active_count,
        "connected_devices": xiaozhi_device_manager.list_sessions(),
        "cloud_mcp_enabled": settings.XIAOZHI_CLOUD_MCP_ENABLED,
        "cloud_mcp_connected": xiaozhi_cloud_bridge.is_connected,
        "cloud_mcp_endpoint_masked": mask_mcp_token(ep),
        "registered_mcp_tools": len(agent_tool_registry.list_tools()),
        "protocol_notes": (
            "Supports self-hosted 78/xiaozhi-esp32 WebSocket protocol on /api/v1/xiaozhi/ws "
            "(hello, listen, binary audio -> Groq Whisper STT -> RAG/Agent -> Groq Orpheus TTS, mcp JSON-RPC 2.0) "
            "plus optional outbound Cloud MCP bridge."
        ),
    }


@router.get("/mcp/tools")
async def list_mcp_tools() -> Dict[str, Any]:
    tools = agent_tool_registry.list_tools()
    return {"protocol": "mcp-jsonrpc-2.0", "count": len(tools), "tools": tools}


@router.post("/mcp/execute")
async def execute_mcp_tool(req: MCPExecuteRequest) -> Dict[str, Any]:
    if not settings.XIAOZHI_ENABLED:
        raise HTTPException(status_code=503, detail="XiaoZhi integration is disabled.")
    res = agent_tool_registry.execute(req.tool_name, req.arguments, channel="xiaozhi_http")
    return {"tool": req.tool_name, "result": res}


@router.post("/chat")
async def xiaozhi_text_chat(req: XiaoZhiChatRequest) -> Dict[str, Any]:
    return await chatbot_orchestrator.handle_turn(
        query=req.query,
        session_id=req.session_id,
        channel="xiaozhi",
    )


@router.websocket("/ws")
async def xiaozhi_device_websocket(websocket: WebSocket) -> None:
    if not settings.XIAOZHI_ENABLED or not settings.XIAOZHI_DEVICE_WS_ENABLED:
        await websocket.close(code=1008)
        return
    await xiaozhi_device_manager.handle_device_websocket(websocket)
