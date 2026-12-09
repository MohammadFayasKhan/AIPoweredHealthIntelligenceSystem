"""
Isolated FastAPI router for the Health Vision, ESP32-CAM & Wellness Multi-Agent subsystem.
Mounted under `/api/v1/vision`. Returns HTTP 503 cleanly whenever `settings.VISION_ENABLED` is False.
"""

from __future__ import annotations

import hmac
import json
import time
from typing import Any, Dict, List, Optional, Tuple

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.app.config import settings
from backend.app.vision.drowsiness import drowsiness_tracker
from backend.app.vision.esp32_cam_gateway import esp32_cam_gateway
from backend.app.vision.explainability import vision_analysis_cache
from backend.app.vision.inference import session_face_tracker, vision_inference_service
from backend.app.vision.multi_agent import wellness_multi_agent_service
from backend.app.vision.registry import vision_model_registry
from backend.app.vision.repository import vision_repository
from backend.app.vision.rppg_experimental import estimate_experimental_rppg
from backend.app.vision.sensor_fusion import build_multimodal_summary
from backend.app.vision.schemas import (
    FER_DISCLAIMER,
    ExperimentalRPPGResult,
    VisionAggregatedIngestRequest,
    VisionCheckinRecord,
    VisionCheckinRequest,
    VisionConsentState,
    VisionConsentUpdate,
    VisionModelReadinessItem,
    VisionObservationRecord,
    VisionRecommendationRecord,
    VisionSubsystemStatus,
    VisionWorkflowActionRequest,
    VisionWorkflowFeedbackRequest,
    VisionWorkflowRunRequest,
)
from backend.app.vision.temporal import temporal_analyzer

router = APIRouter()


def _require_vision_enabled() -> None:
    if not settings.VISION_ENABLED:
        raise HTTPException(status_code=503, detail="Health Vision subsystem is disabled.")


class ESP32ControlRequest(BaseModel):
    device_id: Optional[str] = None
    stream_enabled: Optional[bool] = None
    framesize: Optional[str] = None


class RPPGSampleRequest(BaseModel):
    green_means: List[Tuple[float, float]] = Field(default_factory=list)


class GradCAMRequest(BaseModel):
    target_class: Optional[str] = None
    alpha: float = Field(default=0.45, ge=0.1, le=0.9)


class WorkflowPreferencesRequest(BaseModel):
    auto_enabled: Optional[bool] = None
    user_busy: Optional[bool] = None
    cooldown_seconds: Optional[float] = Field(default=None, ge=10.0, le=600.0)
    client_timezone: Optional[str] = Field(default=None, max_length=64)


@router.get("/status", response_model=VisionSubsystemStatus, dependencies=[Depends(_require_vision_enabled)])
def get_vision_status() -> VisionSubsystemStatus:
    vision_repository.purge_expired()
    consent = vision_repository.get_consent()
    return VisionSubsystemStatus(
        vision_enabled=settings.VISION_ENABLED,
        camera_enabled=settings.VISION_CAMERA_ENABLED and consent.camera_enabled,
        retention_hours=consent.retention_hours,
        experimental_rppg_enabled=settings.VISION_ALLOW_REMOTE_RPPG_EXPERIMENTAL,
        disclaimer=FER_DISCLAIMER,
        consent=consent,
        esp32_cam=esp32_cam_gateway.get_status(),
        models=vision_model_registry.inspect_all(),
        latest_observation=vision_repository.get_latest_observation(),
    )


@router.get("/models", response_model=List[VisionModelReadinessItem], dependencies=[Depends(_require_vision_enabled)])
def get_vision_models() -> List[VisionModelReadinessItem]:
    return vision_model_registry.inspect_all()


@router.get("/multimodal-summary", dependencies=[Depends(_require_vision_enabled)])
def get_multimodal_summary(
    session_id: str = Query(default="default-vision-session"),
    top_k: int = Query(default=3, ge=1, le=6),
) -> Dict[str, Any]:
    return build_multimodal_summary(session_id=session_id, top_k=top_k)


@router.get("/consent", response_model=VisionConsentState, dependencies=[Depends(_require_vision_enabled)])
def get_consent() -> VisionConsentState:
    return vision_repository.get_consent()


@router.put("/consent", response_model=VisionConsentState, dependencies=[Depends(_require_vision_enabled)])
def update_consent(payload: VisionConsentUpdate) -> VisionConsentState:
    updated = vision_repository.update_consent(payload)
    if not updated.camera_enabled or not updated.temporal_analysis_consent:
        temporal_analyzer.reset_session("default-vision-session")
    if not updated.camera_enabled or not updated.drowsiness_alerts_consent:
        drowsiness_tracker.reset("default-vision-session")
    return updated


@router.post("/pause", response_model=VisionConsentState, dependencies=[Depends(_require_vision_enabled)])
def pause_vision() -> VisionConsentState:
    temporal_analyzer.reset_session("default-vision-session")
    drowsiness_tracker.reset("default-vision-session")
    session_face_tracker.reset("default-vision-session")
    return vision_repository.update_consent(VisionConsentUpdate(paused=True))


@router.post("/resume", response_model=VisionConsentState, dependencies=[Depends(_require_vision_enabled)])
def resume_vision() -> VisionConsentState:
    return vision_repository.update_consent(VisionConsentUpdate(paused=False))


@router.post("/session/reset", dependencies=[Depends(_require_vision_enabled)])
def reset_vision_session(session_id: str = Query("default-vision-session")) -> Dict[str, Any]:
    temporal_analyzer.reset_session(session_id)
    drowsiness_tracker.reset(session_id)
    session_face_tracker.reset(session_id)
    cleared = vision_analysis_cache.clear_session(session_id)
    return {"ok": True, "session_id": session_id, "cleared_ephemeral_analyses": cleared}


@router.post("/analyze-frame", response_model=VisionObservationRecord, dependencies=[Depends(_require_vision_enabled)])
async def analyze_uploaded_frame(
    file: UploadFile = File(...),
    session_id: str = Form("default-vision-session"),
    source_type: str = Form("image_upload"),
    frame_seq_id: Optional[int] = Form(default=None),
    include_gradcam: bool = Form(default=False),
) -> VisionObservationRecord:
    raw = await file.read()
    obs, err = vision_inference_service.analyze_frame_bytes(
        raw,
        session_id=session_id,
        source_type=source_type,
        persist_observation=True,
        frame_seq_id=frame_seq_id,
        include_gradcam=include_gradcam,
    )
    if err == "explicit_consent_required":
        raise HTTPException(
            status_code=403,
            detail="Explicit camera and facial analysis consent must be enabled first.",
        )
    if err == "vision_monitoring_paused":
        raise HTTPException(status_code=409, detail="Health Vision monitoring is currently paused.")
    if err or obs is None:
        raise HTTPException(status_code=400, detail=err or "Unable to analyze uploaded frame.")
    return obs


@router.get("/analyses/recent", dependencies=[Depends(_require_vision_enabled)])
def list_recent_ephemeral_analyses(
    session_id: Optional[str] = Query(default=None),
    limit: int = Query(default=8, ge=1, le=16),
) -> List[Dict[str, Any]]:
    return vision_analysis_cache.list_recent(session_id=session_id, limit=limit)


@router.get("/analyses/{analysis_id}", dependencies=[Depends(_require_vision_enabled)])
def get_ephemeral_analysis_breakdown(
    analysis_id: str,
    include_images: bool = Query(default=True),
) -> Dict[str, Any]:
    entry = vision_analysis_cache.get(analysis_id)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail="Ephemeral analysis breakdown not found in active session memory.",
        )
    return entry.to_breakdown_dict(include_images=include_images)


@router.post("/analyses/{analysis_id}/gradcam", dependencies=[Depends(_require_vision_enabled)])
def compute_analysis_gradcam(
    analysis_id: str,
    payload: GradCAMRequest = GradCAMRequest(),
) -> Dict[str, Any]:
    res = vision_inference_service.compute_gradcam_by_id(
        analysis_id,
        target_class=payload.target_class,
        alpha=payload.alpha,
    )
    if res is None:
        raise HTTPException(
            status_code=404,
            detail="Ephemeral analysis not found in active session memory (analyze a frame first).",
        )
    return res


@router.post("/observations/ingest", response_model=VisionObservationRecord, dependencies=[Depends(_require_vision_enabled)])
def ingest_aggregated_observation(payload: VisionAggregatedIngestRequest) -> VisionObservationRecord:
    obs, err = vision_inference_service.ingest_aggregated_observation(payload)
    if err == "explicit_consent_required":
        raise HTTPException(
            status_code=403,
            detail="Explicit camera and facial analysis consent must be enabled first.",
        )
    if err == "vision_monitoring_paused":
        raise HTTPException(status_code=409, detail="Health Vision monitoring is currently paused.")
    if err or obs is None:
        raise HTTPException(status_code=400, detail=err or "Invalid observation payload.")
    return obs


@router.get("/observations", response_model=List[VisionObservationRecord], dependencies=[Depends(_require_vision_enabled)])
def list_observations(
    limit: int = Query(default=40, ge=1, le=200),
    session_id: Optional[str] = Query(default=None),
) -> List[VisionObservationRecord]:
    vision_repository.purge_expired()
    return vision_repository.list_observations(limit=limit, session_id=session_id)


@router.post("/checkins", response_model=VisionCheckinRecord, dependencies=[Depends(_require_vision_enabled)])
def create_checkin(payload: VisionCheckinRequest) -> VisionCheckinRecord:
    consent = vision_repository.get_consent()
    return vision_repository.insert_checkin(
        session_id=payload.session_id,
        self_reported_mood=payload.self_reported_mood,
        self_reported_fatigue=payload.self_reported_fatigue,
        self_reported_stress=payload.self_reported_stress,
        notes=payload.notes,
        linked_observation_id=payload.linked_observation_id,
        retention_hours=consent.retention_hours,
    )


@router.get("/checkins", response_model=List[VisionCheckinRecord], dependencies=[Depends(_require_vision_enabled)])
def list_checkins(limit: int = Query(default=20, ge=1, le=100)) -> List[VisionCheckinRecord]:
    return vision_repository.list_checkins(limit=limit)


@router.get("/workflow/status", dependencies=[Depends(_require_vision_enabled)])
def get_workflow_status(session_id: str = Query(default="default-vision-session")) -> Dict[str, Any]:
    return wellness_multi_agent_service.get_orchestration_status(session_id=session_id)


@router.post("/workflow/preferences", dependencies=[Depends(_require_vision_enabled)])
def update_workflow_preferences(payload: WorkflowPreferencesRequest) -> Dict[str, Any]:
    return wellness_multi_agent_service.update_preferences(
        auto_enabled=payload.auto_enabled,
        user_busy=payload.user_busy,
        cooldown_seconds=payload.cooldown_seconds,
        client_timezone=payload.client_timezone,
    )


@router.post("/workflow/run", response_model=VisionRecommendationRecord, dependencies=[Depends(_require_vision_enabled)])
def run_wellness_workflow(payload: VisionWorkflowRunRequest) -> VisionRecommendationRecord:
    return wellness_multi_agent_service.run_workflow(
        session_id=payload.session_id,
        user_busy=payload.user_busy,
        include_rag_context=payload.include_rag_context,
        preferred_action_type=payload.preferred_action_type,
    )


@router.get("/workflow/recommendations", response_model=List[VisionRecommendationRecord], dependencies=[Depends(_require_vision_enabled)])
def list_recommendations(limit: int = Query(default=15, ge=1, le=50)) -> List[VisionRecommendationRecord]:
    return vision_repository.list_recommendations(limit=limit)


@router.post("/workflow/recommendations/{workflow_run_id}/action", response_model=VisionRecommendationRecord, dependencies=[Depends(_require_vision_enabled)])
def act_on_recommendation(
    workflow_run_id: str, payload: VisionWorkflowActionRequest
) -> VisionRecommendationRecord:
    rec = wellness_multi_agent_service.handle_user_action(
        workflow_run_id=workflow_run_id,
        action_type=payload.action_type,
        approved=payload.approved,
    )
    if rec is None:
        raise HTTPException(status_code=404, detail="Recommendation workflow run not found.")
    return rec


@router.post("/workflow/recommendations/{workflow_run_id}/complete", response_model=VisionRecommendationRecord, dependencies=[Depends(_require_vision_enabled)])
def complete_recommendation_action(
    workflow_run_id: str, action_type: str = Query(...)
) -> VisionRecommendationRecord:
    rec = wellness_multi_agent_service.complete_active_action(
        workflow_run_id=workflow_run_id, action_type=action_type
    )
    if rec is None:
        raise HTTPException(status_code=404, detail="Recommendation workflow run not found.")
    return rec


@router.post("/workflow/recommendations/{workflow_run_id}/feedback", response_model=VisionRecommendationRecord, dependencies=[Depends(_require_vision_enabled)])
def submit_recommendation_feedback(
    workflow_run_id: str, payload: VisionWorkflowFeedbackRequest
) -> VisionRecommendationRecord:
    rec = vision_repository.update_recommendation_feedback(
        workflow_run_id=workflow_run_id, feedback=payload.feedback
    )
    if rec is None:
        raise HTTPException(status_code=404, detail="Recommendation workflow run not found.")
    return rec


@router.post("/privacy/purge-expired", dependencies=[Depends(_require_vision_enabled)])
def purge_expired_records() -> Dict[str, int]:
    return vision_repository.purge_expired()


@router.delete("/privacy/wipe", dependencies=[Depends(_require_vision_enabled)])
def wipe_all_vision_records(session_id: str = Query("default-vision-session")) -> Dict[str, int]:
    temporal_analyzer.reset_session(session_id)
    drowsiness_tracker.reset(session_id)
    session_face_tracker.reset()
    vision_analysis_cache.clear_all()
    wellness_multi_agent_service.reset_auto_state()
    return vision_repository.wipe_all_observations()


@router.post("/experimental/rppg", response_model=ExperimentalRPPGResult, dependencies=[Depends(_require_vision_enabled)])
def run_experimental_rppg(payload: RPPGSampleRequest) -> ExperimentalRPPGResult:
    return estimate_experimental_rppg(payload.green_means)


# ---------------------------------------------------------------------------
# ESP32-CAM Gateway Endpoints (Isolated from ESP8266 Telemetry Endpoints)
# ---------------------------------------------------------------------------


@router.get("/esp32-cam/status", dependencies=[Depends(_require_vision_enabled)])
def esp32_cam_status() -> Dict[str, Any]:
    return esp32_cam_gateway.get_status()


@router.get("/esp32-cam/preview.jpg", dependencies=[Depends(_require_vision_enabled)])
def esp32_cam_preview_jpg(device_id: Optional[str] = Query(default=None)) -> Response:
    s = esp32_cam_gateway.get_active_device(device_id)
    if not s or not s.latest_preview_jpeg:
        raise HTTPException(status_code=404, detail="No live ESP32-CAM preview frame available.")
    return Response(content=s.latest_preview_jpeg, media_type="image/jpeg")


@router.get("/esp32-cam/preview.mjpg", dependencies=[Depends(_require_vision_enabled)])
async def esp32_cam_preview_mjpg(device_id: Optional[str] = Query(default=None)) -> StreamingResponse:
    return StreamingResponse(
        esp32_cam_gateway.mjpeg_generator(device_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.post("/esp32-cam/capture", response_model=VisionObservationRecord, dependencies=[Depends(_require_vision_enabled)])
async def capture_and_analyze_esp32(
    device_id: Optional[str] = Query(default=None),
    session_id: str = Query(default="default-vision-session"),
    enhance: bool = Query(default=False),
) -> VisionObservationRecord:
    consent = vision_repository.get_consent()
    if consent.paused:
        raise HTTPException(status_code=409, detail="Health Vision monitoring is currently paused.")
    if settings.VISION_DEFAULT_CONSENT_REQUIRED and not (
        consent.camera_enabled and consent.facial_analysis_consent
    ):
        raise HTTPException(
            status_code=403,
            detail="Explicit camera and facial analysis consent must be enabled first.",
        )

    jpeg_bytes, prov_token, err = await esp32_cam_gateway.request_highres_capture(
        device_id=device_id, enhance=enhance
    )
    if err or jpeg_bytes is None:
        raise HTTPException(status_code=503, detail=err or "ESP32-CAM capture failed.")

    obs, inf_err = vision_inference_service.analyze_frame_bytes(
        jpeg_bytes,
        session_id=session_id,
        source_type="esp32_cam",
        camera_device_id=device_id or (prov_token.split("_")[1] if prov_token else "esp32-cam"),
        persist_observation=True,
        include_gradcam=True,
    )
    if inf_err or obs is None:
        raise HTTPException(status_code=400, detail=inf_err or "ESP32-CAM frame analysis failed.")
    return obs


@router.post("/esp32-cam/analyze-preview", response_model=VisionObservationRecord, dependencies=[Depends(_require_vision_enabled)])
def analyze_esp32_preview_frame(
    device_id: Optional[str] = Query(default=None),
    session_id: str = Query(default="default-vision-session"),
    frame_seq_id: Optional[int] = Query(default=None),
    include_gradcam: bool = Query(default=False),
) -> VisionObservationRecord:
    consent = vision_repository.get_consent()
    if consent.paused:
        raise HTTPException(status_code=409, detail="Health Vision monitoring is currently paused.")
    if settings.VISION_DEFAULT_CONSENT_REQUIRED and not (
        consent.camera_enabled and consent.facial_analysis_consent
    ):
        raise HTTPException(
            status_code=403,
            detail="Explicit camera and facial analysis consent must be enabled first.",
        )

    s = esp32_cam_gateway.get_active_device(device_id)
    if s is None:
        raise HTTPException(status_code=503, detail="no_esp32_cam_online")
    if not s.latest_preview_jpeg or (time.time() - s.latest_preview_ts) > 5.0:
        raise HTTPException(status_code=503, detail="esp32_preview_unavailable")

    obs, inf_err = vision_inference_service.analyze_frame_bytes(
        s.latest_preview_jpeg,
        session_id=session_id,
        source_type="esp32_cam",
        camera_device_id=s.device_id,
        persist_observation=True,
        frame_seq_id=frame_seq_id,
        include_gradcam=include_gradcam,
    )
    if inf_err or obs is None:
        raise HTTPException(status_code=400, detail=inf_err or "ESP32-CAM preview analysis failed.")
    return obs


@router.post("/esp32-cam/control", dependencies=[Depends(_require_vision_enabled)])
async def control_esp32_cam(payload: ESP32ControlRequest) -> Dict[str, Any]:
    ok = await esp32_cam_gateway.send_stream_control(
        stream_enabled=payload.stream_enabled,
        framesize=payload.framesize,
        device_id=payload.device_id,
    )
    if not ok:
        raise HTTPException(status_code=404, detail="No online ESP32-CAM device found.")
    return {"ok": True, "status": esp32_cam_gateway.get_status()}


@router.websocket("/esp32-cam/device-ws")
async def esp32_cam_device_websocket(websocket: WebSocket) -> None:
    if not settings.VISION_ENABLED:
        await websocket.close(code=1013)
        return
    expected_secret = str(settings.VISION_ESP32_CAM_SECRET_KEY or "").strip()
    qs_token = str(websocket.query_params.get("token") or "").strip()
    if expected_secret and qs_token and not hmac.compare_digest(qs_token, expected_secret):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    device_id = str(websocket.query_params.get("device_id") or "esp32-cam-01").strip() or "esp32-cam-01"
    registered = False
    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                if expected_secret and not registered and not qs_token:
                    await websocket.close(code=1008)
                    break
                if not registered:
                    await esp32_cam_gateway.register_device(device_id, websocket, {})
                    registered = True
                esp32_cam_gateway.handle_binary_frame(device_id, msg["bytes"])
            elif msg.get("text") is not None:
                try:
                    data = json.loads(msg["text"])
                except Exception:
                    continue
                mtype = str(data.get("type", "")).lower()
                if mtype in ("device_hello", "hello", "register"):
                    body_token = str(data.get("token") or qs_token).strip()
                    if expected_secret and not hmac.compare_digest(body_token, expected_secret):
                        await websocket.close(code=1008)
                        break
                    device_id = str(data.get("device_id") or device_id)
                    await esp32_cam_gateway.register_device(device_id, websocket, data)
                    registered = True
                    await websocket.send_text(
                        json.dumps({"type": "hello_ack", "device_id": device_id, "ok": True})
                    )
                elif mtype == "heartbeat":
                    if not registered:
                        device_id = str(data.get("device_id") or device_id)
                        await esp32_cam_gateway.register_device(device_id, websocket, data)
                        registered = True
                    esp32_cam_gateway.handle_heartbeat(device_id, data)
    except WebSocketDisconnect:
        pass
    finally:
        if registered:
            await esp32_cam_gateway.unregister_device(device_id, websocket)
