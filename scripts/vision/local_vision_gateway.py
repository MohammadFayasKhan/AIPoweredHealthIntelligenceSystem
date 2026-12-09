#!/usr/bin/env python3
"""
Privacy-First Local Edge Vision Gateway.

Architecture (aligned with the IEEE paper + ESP32-CAM isolation design):
  ESP32-CAM (or local webcam) -> Local Vision Gateway (LAN / workstation)
     -> local face detection + quality gate + FER/EAR/temporal inference
     -> sends ONLY non-identifiable aggregated JSON wellness observations
        over HTTPS to FastAPI backend (`/api/v1/vision/observations/ingest`).

No raw facial frames ever leave the local gateway.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.vision.inference import vision_inference_service  # noqa: E402
from backend.app.vision.esp32_cam_gateway import esp32_cam_gateway  # noqa: E402


def build_gateway_app(backend_url: str, session_id: str, forward_interval_s: float = 2.0) -> FastAPI:
    app = FastAPI(title="Local Health Vision Edge Gateway", version="1.0.0")
    last_sent_ts = {"val": 0.0}

    @app.get("/health")
    def gateway_health():
        return {"ok": True, "backend_url": backend_url, "esp32_cam": esp32_cam_gateway.get_status()}

    @app.websocket("/api/v1/vision/esp32-cam/device-ws")
    async def local_esp32_ws(websocket: WebSocket):
        await websocket.accept()
        device_id = "esp32-cam-local-01"
        registered = False
        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("text") is not None:
                    data = json.loads(msg["text"])
                    mtype = str(data.get("type", "")).lower()
                    if mtype in ("device_hello", "hello", "register"):
                        device_id = str(data.get("device_id") or device_id)
                        await esp32_cam_gateway.register_device(device_id, websocket, data)
                        registered = True
                        await websocket.send_text(json.dumps({"type": "hello_ack", "ok": True}))
                    elif mtype == "heartbeat":
                        esp32_cam_gateway.handle_heartbeat(device_id, data)
                elif msg.get("bytes") is not None:
                    raw = msg["bytes"]
                    if not registered:
                        await esp32_cam_gateway.register_device(device_id, websocket, {})
                        registered = True
                    kind = esp32_cam_gateway.handle_binary_frame(device_id, raw)
                    if kind == "preview" and len(raw) > 4:
                        now = asyncio.get_running_loop().time()
                        if now - last_sent_ts["val"] >= forward_interval_s:
                            last_sent_ts["val"] = now
                            jpeg_bytes = raw[4:]
                            # Run inference completely locally in-memory without persisting locally
                            obs, err = vision_inference_service.analyze_frame_bytes(
                                jpeg_bytes,
                                session_id=session_id,
                                source_type="esp32_cam_local_gateway",
                                camera_device_id=device_id,
                                persist_observation=False,
                            )
                            if obs is not None and not err:
                                payload = {
                                    "session_id": obs.session_id,
                                    "source_type": "esp32_cam_local_gateway",
                                    "camera_device_id": obs.camera_device_id,
                                    "observed_at": obs.observed_at,
                                    "face_detected": obs.face_detected,
                                    "face_count": obs.face_count,
                                    "quality_score": obs.quality_score,
                                    "quality_flags": obs.quality_flags,
                                    "predicted_expression": obs.predicted_expression,
                                    "expression_probs": obs.expression_probs,
                                    "confidence": obs.confidence,
                                    "temporal_window_size": obs.temporal_window_size,
                                    "temporal_model_used": obs.temporal_model_used,
                                    "temporal_expression": obs.temporal_expression,
                                    "temporal_confidence": obs.temporal_confidence,
                                    "ear_value": obs.ear_value,
                                    "left_ear": obs.left_ear,
                                    "right_ear": obs.right_ear,
                                    "drowsiness_state": obs.drowsiness_state,
                                    "drowsiness_duration_s": obs.drowsiness_duration_s,
                                    "posture_cue": obs.posture_cue,
                                    "posture_confidence": obs.posture_confidence,
                                    "eye_region_cue": obs.eye_region_cue,
                                    "model_versions": obs.model_versions,
                                    "processing_provenance": "local_vision_gateway_aggregated",
                                }
                                try:
                                    async with httpx.AsyncClient(timeout=8.0) as client:
                                        await client.post(
                                            f"{backend_url.rstrip('/')}/api/v1/vision/observations/ingest",
                                            json=payload,
                                        )
                                except Exception:
                                    pass
        except WebSocketDisconnect:
            pass
        finally:
            if registered:
                await esp32_cam_gateway.unregister_device(device_id, websocket)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Privacy-First ESP32-CAM Vision Gateway")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--backend-url",
        default="https://aipoweredhealthintelligencesystem-fmedfcdwajdnfmac.centralindia-01.azurewebsites.net",
    )
    parser.add_argument("--session-id", default="default-vision-session")
    parser.add_argument("--interval-s", type=float, default=2.0)
    args = parser.parse_args()

    app = build_gateway_app(args.backend_url, args.session_id, args.interval_s)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
