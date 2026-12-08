"""
Data contracts for XiaoZhi AI embedded voice assistant protocol & MCP integration.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class MCPExecuteRequest(BaseModel):
    tool_name: str = Field(..., min_length=1, max_length=100)
    arguments: Dict[str, Any] = Field(default_factory=dict)


class XiaoZhiChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = None
    language: str = Field(default="en")


class XiaoZhiStatusResponse(BaseModel):
    enabled: bool
    device_ws_enabled: bool
    active_device_sessions: int
    connected_devices: List[Dict[str, Any]]
    cloud_mcp_enabled: bool
    cloud_mcp_connected: bool
    cloud_mcp_endpoint_masked: str
    registered_mcp_tools: int
    protocol_notes: str
