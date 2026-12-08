"""
XiaoZhi AI Embedded Voice Assistant Integration:
  1. Self-Hosted XiaoZhi ESP32 WebSocket Protocol Handler (`WS /api/v1/xiaozhi/ws`)
     supporting `hello`, `listen` (`start`/`stop`/`detect`), binary audio -> Groq STT ->
     ChatbotOrchestrator (RAG + Agent Tools) -> Groq TTS -> `tts` (`start`/`sentence_start`/`stop`),
     and bidirectional `mcp` JSON-RPC 2.0 (`tools/list`, `tools/call`).
  2. Outbound Cloud MCP Bridge (`wss://api.xiaozhi.me/mcp/?token=...`) with exponential
     backoff and strict secret masking in logs.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import threading
import uuid
import wave
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import WebSocket, WebSocketDisconnect

from backend.app.config import settings
from backend.app.services.agent_tools import agent_tool_registry
from backend.app.services.chatbot_orchestrator import chatbot_orchestrator
from backend.app.services.groq_speech import GroqSpeechError, groq_speech_service

logger = logging.getLogger("health_monitor.services.xiaozhi")


def mask_mcp_token(url_or_token: Optional[str]) -> str:
    if not url_or_token:
        return "<not_configured>"
    masked = re.sub(r"([?&]token=)([^&]+)", r"\1***MASKED***", url_or_token)
    if masked != url_or_token:
        return masked
    return "***MASKED***"


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wraps raw 16-bit signed PCM audio into a standard RIFF WAV container for Groq Whisper STT."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class XiaoZhiDeviceManager:
    """Tracks connected self-hosted XiaoZhi ESP32-S3 voice devices and handles their protocol sessions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._sessions.values()]

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    async def handle_json_rpc_mcp(self, payload: Dict[str, Any], session_id: str) -> Optional[Dict[str, Any]]:
        method = payload.get("method")
        req_id = payload.get("id")
        params = payload.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "HealthMonitor-XiaoZhi-MCP", "version": "1.0.0"},
                },
            }
        if method == "notifications/initialized":
            return None
        if method == "tools/list":
            tools = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "inputSchema": t["parameters"],
                }
                for t in agent_tool_registry.list_tools()
            ]
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}
        if method == "tools/call":
            tool_name = params.get("name", "")
            arguments = params.get("arguments") or {}
            res = agent_tool_registry.execute(
                tool_name, arguments, session_id=session_id, channel="xiaozhi_mcp"
            )
            is_error = res.get("status") != "OK"
            spoken = res.get("data", {}).get("spoken_summary") or res.get("summary", "")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": spoken}],
                    "structuredData": res,
                    "isError": is_error,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if req_id is not None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method '{method}' not found"},
            }
        return None

    async def handle_device_websocket(self, websocket: WebSocket) -> None:
        await websocket.accept()
        session_id = f"xz-{uuid.uuid4().hex[:10]}"
        audio_buffer = bytearray()
        audio_format = "pcm"
        sample_rate = 16000
        listening = False

        with self._lock:
            self._sessions[session_id] = {
                "session_id": session_id,
                "connected_at": datetime.now(timezone.utc).isoformat(),
                "state": "connected",
                "audio_format": audio_format,
                "last_activity_at": datetime.now(timezone.utc).isoformat(),
            }

        try:
            while True:
                message = await websocket.receive()
                if "bytes" in message and message["bytes"] is not None:
                    if listening:
                        audio_buffer.extend(message["bytes"])
                    continue

                raw_text = message.get("text")
                if raw_text is None:
                    break

                try:
                    frame = json.loads(raw_text)
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "message": "Invalid JSON frame"})
                    continue

                msg_type = frame.get("type")
                with self._lock:
                    if session_id in self._sessions:
                        self._sessions[session_id]["last_activity_at"] = datetime.now(timezone.utc).isoformat()

                if msg_type == "hello":
                    ap = frame.get("audio_params") or {}
                    audio_format = str(ap.get("format", "pcm")).lower()
                    sample_rate = int(ap.get("sample_rate", 16000))
                    with self._lock:
                        self._sessions[session_id]["audio_format"] = audio_format
                        self._sessions[session_id]["state"] = "ready"
                    await websocket.send_json(
                        {
                            "type": "hello",
                            "transport": "websocket",
                            "session_id": session_id,
                            "audio_params": {
                                "format": "wav",
                                "sample_rate": 24000,
                                "channels": 1,
                            },
                        }
                    )

                elif msg_type == "listen":
                    state = frame.get("state")
                    if state == "start":
                        audio_buffer.clear()
                        listening = True
                        with self._lock:
                            self._sessions[session_id]["state"] = "listening"
                    elif state == "detect":
                        # Wake-word or direct text utterance from device
                        wake_text = (frame.get("text") or "").strip()
                        if wake_text and wake_text.lower() not in ("hi xiaozhi", "hey xiaozhi"):
                            await self._process_text_turn(websocket, session_id, wake_text)
                    elif state == "stop":
                        listening = False
                        with self._lock:
                            self._sessions[session_id]["state"] = "processing"
                        if audio_buffer:
                            await self._process_audio_turn(
                                websocket, session_id, bytes(audio_buffer), audio_format, sample_rate
                            )
                            audio_buffer.clear()
                        with self._lock:
                            self._sessions[session_id]["state"] = "ready"

                elif msg_type == "mcp":
                    payload = frame.get("payload") or {}
                    rpc_resp = await self.handle_json_rpc_mcp(payload, session_id=session_id)
                    if rpc_resp is not None:
                        await websocket.send_json(
                            {"type": "mcp", "session_id": session_id, "payload": rpc_resp}
                        )

                elif msg_type == "ping":
                    await websocket.send_json({"type": "pong", "session_id": session_id})

        except WebSocketDisconnect:
            logger.info("XiaoZhi device session %s disconnected.", session_id)
        finally:
            with self._lock:
                self._sessions.pop(session_id, None)

    async def _process_audio_turn(
        self,
        websocket: WebSocket,
        session_id: str,
        raw_audio: bytes,
        audio_format: str,
        sample_rate: int,
    ) -> None:
        wav_bytes = (
            raw_audio
            if raw_audio[:4] == b"RIFF" or audio_format == "wav"
            else pcm16_to_wav_bytes(raw_audio, sample_rate=sample_rate)
        )
        try:
            stt = await groq_speech_service.transcribe(
                wav_bytes, filename="xiaozhi_turn.wav", content_type="audio/wav"
            )
            transcript = stt["text"]
        except GroqSpeechError as exc:
            await websocket.send_json({"type": "error", "session_id": session_id, "message": str(exc)})
            return

        if not transcript:
            await websocket.send_json(
                {"type": "tts", "state": "stop", "session_id": session_id, "note": "empty_transcript"}
            )
            return

        await websocket.send_json({"type": "stt", "session_id": session_id, "text": transcript})
        await self._process_text_turn(websocket, session_id, transcript)

    async def _process_text_turn(
        self, websocket: WebSocket, session_id: str, user_text: str
    ) -> None:
        rag_resp = await chatbot_orchestrator.handle_turn(
            query=user_text,
            session_id=session_id,
            channel="xiaozhi",
        )
        answer = rag_resp["answer"]
        speech_summary = rag_resp.get("speech_summary")
        speech_status = rag_resp.get("speech_summary_status", "unavailable")
        speech_reason = rag_resp.get("speech_unavailable_reason")

        await websocket.send_json({"type": "tts", "state": "start", "session_id": session_id})
        await websocket.send_json(
            {
                "type": "tts",
                "state": "sentence_start",
                "session_id": session_id,
                "text": answer,
                "speech_summary": speech_summary,
                "speech_summary_status": speech_status,
                "intent": rag_resp["intent"],
                "guardrail_status": rag_resp["guardrail_status"],
            }
        )
        if speech_summary and speech_status == "ready":
            wav_bytes, fallback, _ = await groq_speech_service.synthesize(
                speech_summary, language="en", exact_text=True
            )
            if wav_bytes:
                # Stream audio in 16 KB chunks to prevent WebSocket frame congestion on ESP32
                for i in range(0, len(wav_bytes), 16384):
                    await websocket.send_bytes(wav_bytes[i : i + 16384])
            elif fallback:
                await websocket.send_json(
                    {"type": "tts", "state": "audio_unavailable", "session_id": session_id, "reason": fallback}
                )
        else:
            await websocket.send_json(
                {
                    "type": "tts",
                    "state": "audio_unavailable",
                    "session_id": session_id,
                    "reason": speech_reason or "Spoken summary unavailable; text answer preserved.",
                }
            )
        await websocket.send_json({"type": "tts", "state": "stop", "session_id": session_id})


class XiaoZhiCloudMCPBridge:
    """Optional outbound JSON-RPC 2.0 WebSocket client to a XiaoZhi Cloud MCP server."""

    def __init__(self, device_mgr: XiaoZhiDeviceManager) -> None:
        self.device_mgr = device_mgr
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def get_endpoint(self) -> Optional[str]:
        if not settings.XIAOZHI_CLOUD_MCP_ENABLED:
            return None
        token = settings.XIAOZHI_MCP_TOKEN.strip()
        endpoint = settings.XIAOZHI_MCP_ENDPOINT.strip()
        if not token or token.startswith("replace_"):
            return None
        if "token=" in endpoint:
            return endpoint
        sep = "&" if "?" in endpoint else ""
        return f"{endpoint}{sep}?token={token}" if not endpoint.endswith("?") else f"{endpoint}token={token}"

    def start(self) -> None:
        ep = self.get_endpoint()
        if not settings.XIAOZHI_ENABLED or not ep:
            logger.info("[XIAOZHI] Cloud MCP outbound bridge inactive (self-hosted WS server active).")
            return
        if self._task and not self._task.done():
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(ep))
        logger.info("[XIAOZHI] Started outbound Cloud MCP bridge -> %s", mask_mcp_token(ep))

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self._connected = False

    async def _loop(self, endpoint: str) -> None:
        import websockets

        delay = float(settings.XIAOZHI_RECONNECT_SECONDS)
        while self._running:
            try:
                async with websockets.connect(endpoint, ping_interval=30, ping_timeout=10) as ws:
                    self._connected = True
                    delay = float(settings.XIAOZHI_RECONNECT_SECONDS)
                    async for raw in ws:
                        if not self._running:
                            break
                        data = json.loads(raw)
                        resp = await self.device_mgr.handle_json_rpc_mcp(data, session_id="xiaozhi-cloud-mcp")
                        if resp is not None:
                            await ws.send(json.dumps(resp))
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("[XIAOZHI] Cloud MCP bridge error (%s); retrying in %.1fs", type(exc).__name__, delay)
            finally:
                self._connected = False
            if self._running:
                await asyncio.sleep(delay)
                delay = min(60.0, delay * 1.5)


xiaozhi_device_manager = XiaoZhiDeviceManager()
xiaozhi_cloud_bridge = XiaoZhiCloudMCPBridge(xiaozhi_device_manager)
