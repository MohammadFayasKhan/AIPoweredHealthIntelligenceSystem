"""
Pydantic schemas and research taxonomy constants for the Health Vision subsystem.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

EXPRESSION_CLASSES = (
    "angry",
    "boring",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "stress",
    "surprise",
)

CORE_FER_7_CLASSES = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)

POSTURE_CLASSES = (
    "hand_near_face",
    "visible_hand_movement",
    "neutral_posture",
    "slouched_posture",
)

APPROVED_ACTION_TYPES = (
    "break_reminder",
    "relaxation_timer",
    "breathing_exercise",
    "stretch_guide",
    "eye_rest_20_20_20",
)

FER_DISCLAIMER = (
    "Estimated visible facial expression cues only; cannot establish psychological, "
    "emotional, or medical state. Physiological vitals are kept strictly separate."
)


class VisionConsentState(BaseModel):
    camera_enabled: bool = False
    facial_analysis_consent: bool = False
    temporal_analysis_consent: bool = False
    posture_analysis_consent: bool = False
    drowsiness_alerts_consent: bool = False
    audio_alerts_consent: bool = False
    local_frame_retention_enabled: bool = False
    retention_hours: int = Field(default=24, ge=1, le=24)
    paused: bool = False
    purpose_disclosed: bool = True
    updated_at: Optional[str] = None


class VisionConsentUpdate(BaseModel):
    camera_enabled: Optional[bool] = None
    facial_analysis_consent: Optional[bool] = None
    temporal_analysis_consent: Optional[bool] = None
    posture_analysis_consent: Optional[bool] = None
    drowsiness_alerts_consent: Optional[bool] = None
    audio_alerts_consent: Optional[bool] = None
    local_frame_retention_enabled: Optional[bool] = None
    retention_hours: Optional[int] = Field(default=None, ge=1, le=24)
    paused: Optional[bool] = None


class QualityAssessment(BaseModel):
    valid: bool
    width: int = 0
    height: int = 0
    blur_score: float = 0.0
    brightness_mean: float = 0.0
    quality_score: float = 0.0
    flags: List[str] = Field(default_factory=list)
    rejection_reason: Optional[str] = None


class EARMetrics(BaseModel):
    ear_value: Optional[float] = None
    left_ear: Optional[float] = None
    right_ear: Optional[float] = None
    drowsiness_state: Literal[
        "alert",
        "blink",
        "early_drowsiness",
        "sustained_drowsiness",
        "occluded_or_missing",
        "unavailable",
    ] = "unavailable"
    drowsiness_duration_s: float = 0.0
    consecutive_low_frames: int = 0
    threshold_used: float = 0.21
    landmarks_method: str = "unavailable"


class PostureCueResult(BaseModel):
    cue: Optional[str] = None
    confidence: Optional[float] = None
    status: str = "unavailable"
    model_used: Optional[str] = None


class SensorCorrelationSnapshot(BaseModel):
    correlated_hr_bpm: Optional[float] = None
    correlated_skin_temp_c: Optional[float] = None
    correlated_ambient_temp_c: Optional[float] = None
    correlated_ambient_humidity_pct: Optional[float] = None
    sensor_sync_delta_s: Optional[float] = None
    sensor_observed_at: Optional[str] = None
    sync_status: str = "unavailable"
    provenance_note: str = (
        "Physiological vitals (HW-227/GY-906/DHT11) are timestamp-aligned only "
        "and never merged into facial expression labels."
    )


class ProcessingStageRecord(BaseModel):
    stage: str
    label: str
    status: Literal["completed", "skipped", "unavailable", "rejected", "failed"]
    duration_ms: float = 0.0
    summary: str
    details: Dict[str, Any] = Field(default_factory=dict)


class VisionObservationRecord(BaseModel):
    id: Optional[int] = None
    analysis_id: Optional[str] = None
    frame_seq_id: Optional[int] = None
    track_id: Optional[str] = None
    session_id: str
    source_type: str
    camera_device_id: Optional[str] = None
    observed_at: str
    face_detected: bool = False
    face_count: int = 0
    quality_score: float = 0.0
    quality_flags: List[str] = Field(default_factory=list)
    predicted_expression: Optional[str] = None
    expression_probs: Dict[str, float] = Field(default_factory=dict)
    confidence: Optional[float] = None
    calibration_temperature: Optional[float] = None
    abstention_threshold: Optional[float] = None
    temporal_window_size: int = 0
    temporal_model_used: Optional[str] = None
    temporal_expression: Optional[str] = None
    temporal_confidence: Optional[float] = None
    ear_value: Optional[float] = None
    left_ear: Optional[float] = None
    right_ear: Optional[float] = None
    drowsiness_state: str = "unavailable"
    drowsiness_duration_s: float = 0.0
    posture_cue: Optional[str] = None
    posture_confidence: Optional[float] = None
    eye_region_cue: Optional[str] = None
    model_versions: Dict[str, str] = Field(default_factory=dict)
    correlated_hr_bpm: Optional[float] = None
    correlated_skin_temp_c: Optional[float] = None
    correlated_ambient_temp_c: Optional[float] = None
    correlated_ambient_humidity_pct: Optional[float] = None
    sensor_sync_delta_s: Optional[float] = None
    sensor_sync_status: str = "unavailable"
    sensor_observed_at: Optional[str] = None
    overlay: Optional[Dict[str, Any]] = None
    processing_stages: List[ProcessingStageRecord] = Field(default_factory=list)
    stage_timings_ms: Dict[str, float] = Field(default_factory=dict)
    ear_details: Optional[Dict[str, Any]] = None
    gradcam: Optional[Dict[str, Any]] = None
    processing_provenance: str = "in_memory_ephemeral"
    disclaimer: str = FER_DISCLAIMER
    inference_status: str = "ok"
    message: Optional[str] = None
    expires_at: Optional[str] = None


class VisionAggregatedIngestRequest(BaseModel):
    """
    Privacy-preserving aggregated observation sent from the Local Vision Gateway.
    Contains zero raw facial image bytes or biometric embeddings.
    """

    session_id: str = "default-vision-session"
    source_type: Literal["esp32_cam_local_gateway", "browser_webcam_summary", "esp32_cam"] = (
        "esp32_cam_local_gateway"
    )
    camera_device_id: Optional[str] = None
    observed_at: Optional[str] = None
    face_detected: bool = False
    face_count: int = Field(default=0, ge=0, le=20)
    quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    quality_flags: List[str] = Field(default_factory=list)
    predicted_expression: Optional[str] = None
    expression_probs: Dict[str, float] = Field(default_factory=dict)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    temporal_window_size: int = Field(default=0, ge=0, le=240)
    temporal_model_used: Optional[str] = None
    temporal_expression: Optional[str] = None
    temporal_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    ear_value: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    left_ear: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    right_ear: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    drowsiness_state: str = "unavailable"
    drowsiness_duration_s: float = Field(default=0.0, ge=0.0)
    posture_cue: Optional[str] = None
    posture_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    eye_region_cue: Optional[str] = None
    model_versions: Dict[str, str] = Field(default_factory=dict)
    processing_provenance: str = "local_vision_gateway_aggregated"


class VisionCheckinRequest(BaseModel):
    session_id: str = "default-vision-session"
    self_reported_mood: str = Field(..., min_length=1, max_length=64)
    self_reported_fatigue: int = Field(..., ge=1, le=5)
    self_reported_stress: int = Field(..., ge=1, le=5)
    notes: Optional[str] = Field(default=None, max_length=400)
    linked_observation_id: Optional[int] = None


class VisionCheckinRecord(VisionCheckinRequest):
    id: int
    observed_at: str
    expires_at: str


class WellnessSuggestionItem(BaseModel):
    action_type: Literal[
        "break_reminder",
        "relaxation_timer",
        "breathing_exercise",
        "stretch_guide",
        "eye_rest_20_20_20",
    ]
    title: str
    description: str
    duration_minutes: int = Field(default=3, ge=1, le=30)
    evidence_basis: str


class VisionWorkflowRunRequest(BaseModel):
    session_id: str = "default-vision-session"
    user_busy: bool = False
    include_rag_context: bool = True
    preferred_action_type: Optional[str] = None


class VisionWorkflowActionRequest(BaseModel):
    approved: bool
    action_type: Literal[
        "break_reminder",
        "relaxation_timer",
        "breathing_exercise",
        "stretch_guide",
        "eye_rest_20_20_20",
    ]


class VisionWorkflowFeedbackRequest(BaseModel):
    feedback: Literal["accurate", "helpful", "not_helpful", "inaccurate_expression"]
    comment: Optional[str] = Field(default=None, max_length=300)


class VisionWorkflowEventRecord(BaseModel):
    id: int
    workflow_run_id: str
    node_name: str
    status: str
    details: Dict[str, Any] = Field(default_factory=dict)
    created_at: str


class VisionRecommendationRecord(BaseModel):
    id: int
    workflow_run_id: str
    session_id: str
    observation_id: Optional[int] = None
    aggregated_expression: Optional[str] = None
    expression_confidence: Optional[float] = None
    drowsiness_state: Optional[str] = None
    posture_cue: Optional[str] = None
    interruption_allowed: bool = False
    interruption_reason: str
    reasoning_summary: str
    recommendations: List[WellnessSuggestionItem] = Field(default_factory=list)
    approved_action_type: Optional[str] = None
    approved_action_status: str = "pending_approval"
    user_feedback: Optional[str] = None
    model_used: Optional[str] = None
    rag_citations: List[Dict[str, Any]] = Field(default_factory=list)
    expires_at: str
    created_at: str
    updated_at: str
    events: List[VisionWorkflowEventRecord] = Field(default_factory=list)


class VisionModelReadinessItem(BaseModel):
    name: str
    architecture: str
    role: str
    weight_file: str
    weights_present: bool
    dependencies_ready: bool
    trained_verified: bool = False
    smoke_tested: bool = False
    status: Literal[
        "ready",
        "weights_missing",
        "dependency_missing",
        "pretrained_only",
        "invalid_checkpoint",
    ]
    sha256: Optional[str] = None
    size_bytes: Optional[int] = None
    input_size: str
    classes: List[str] = Field(default_factory=list)
    temperature: float = 1.0
    abstention_threshold: float = 0.40
    verified_metrics: Dict[str, Any] = Field(default_factory=dict)
    note: str


class VisionSubsystemStatus(BaseModel):
    vision_enabled: bool
    camera_enabled: bool
    retention_hours: int
    experimental_rppg_enabled: bool
    disclaimer: str = FER_DISCLAIMER
    consent: VisionConsentState
    esp32_cam: Dict[str, Any] = Field(default_factory=dict)
    models: List[VisionModelReadinessItem] = Field(default_factory=list)
    latest_observation: Optional[VisionObservationRecord] = None


class ExperimentalRPPGResult(BaseModel):
    enabled: bool = False
    status: str = "disabled_by_default"
    estimated_bpm: Optional[float] = None
    snr_db: Optional[float] = None
    window_frames: int = 0
    limitations: str = (
        "Experimental optical green-channel rPPG only. Sensitive to ambient flicker, "
        "motion, skin tone, and low FPS. Never derives SpO2, blood pressure, or temperature."
    )
