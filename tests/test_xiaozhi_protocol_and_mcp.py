"""Tests for XiaoZhi ESP32 WebSocket protocol handshake, MCP JSON-RPC 2.0 tools, and token masking."""

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.xiaozhi_mcp_service import mask_mcp_token, pcm16_to_wav_bytes


def test_mask_mcp_token_never_leaks_secret():
    masked = mask_mcp_token("wss://api.xiaozhi.me/mcp/?token=super_secret_12345")
    assert "super_secret_12345" not in masked
    assert "***MASKED***" in masked


def test_pcm16_to_wav_wrapper():
    wav = pcm16_to_wav_bytes(b"\x00\x00" * 160, sample_rate=16000)
    assert wav[:4] == b"RIFF"
    assert b"WAVE" in wav[:16]


def test_xiaozhi_websocket_hello_and_mcp_tools(temp_engine):
    with TestClient(app) as client:
        with client.websocket_connect("/api/v1/xiaozhi/ws") as ws:
            ws.send_json(
                {
                    "type": "hello",
                    "version": 1,
                    "features": {"mcp": True},
                    "audio_params": {"format": "pcm", "sample_rate": 16000, "channels": 1},
                }
            )
            hello_ack = ws.receive_json()
            assert hello_ack["type"] == "hello"
            assert "session_id" in hello_ack

            ws.send_json(
                {
                    "type": "mcp",
                    "payload": {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                }
            )
            mcp_resp = ws.receive_json()
            assert mcp_resp["type"] == "mcp"
            tools = mcp_resp["payload"]["result"]["tools"]
            tool_names = {t["name"] for t in tools}
            assert "get_latest_vitals" in tool_names
            assert "search_medical_guidelines" in tool_names

            ws.send_json(
                {
                    "type": "mcp",
                    "payload": {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": "get_device_diagnostics", "arguments": {}},
                    },
                }
            )
            call_resp = ws.receive_json()
            assert call_resp["payload"]["result"]["isError"] is False
