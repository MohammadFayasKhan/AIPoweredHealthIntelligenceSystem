"""
Consent-enforced, in-memory Health Vision inference pipeline.

Executes quality gating, face localization, temporary non-biometric IoU session
tracking, IEEE-paper FER model cascade (YOLOv8n-cls -> YOLO11n-cls ->
PaperGrayscaleCNN), mathematical EAR drowsiness, optional posture/eye-region
models, temporal sequence smoothing, genuine on-demand Grad-CAM explainability,
per-stage latency telemetry, and read-only vital-sign correlation. Never saves
raw frames and never fabricates expression predictions when trained weights are
absent.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from backend.app.config import settings
from backend.app.db.repositories import utc_now_iso
from backend.app.vision.drowsiness import drowsiness_tracker
from backend.app.vision.explainability import (
    EphemeralAnalysisEntry,
    compute_grayscale_cnn_gradcam,
    compute_yolo_gradcam,
    vision_analysis_cache,
)
from backend.app.vision.models import (
    EyeEmotionCNN,
    HandPostureClassifier,
    YOLOClassifierWrapper,
    predict_grayscale_cnn,
)
from backend.app.vision.preprocessing import FaceBox, preprocess_frame_bytes
from backend.app.vision.registry import vision_model_registry
from backend.app.vision.repository import vision_repository
from backend.app.vision.schemas import (
    FER_DISCLAIMER,
    POSTURE_CLASSES,
    ProcessingStageRecord,
    VisionAggregatedIngestRequest,
    VisionObservationRecord,
)
from backend.app.vision.sensor_fusion import correlate_with_latest_vitals
from backend.app.vision.temporal import temporal_analyzer

_yolo11_wrapper: Optional[YOLOClassifierWrapper] = None
_yolov8_wrapper: Optional[YOLOClassifierWrapper] = None
_posture_cache: Optional[Tuple[Any, Any, Tuple[str, ...], float]] = None
_eye_cnn_cache: Optional[Tuple[Any, Any, Tuple[str, ...], float]] = None


@dataclass
class _TrackState:
    track_id: str
    box: Tuple[int, int, int, int]
    last_seen_s: float


class _SessionFaceTracker:
    """
    Lightweight IoU-based temporary session tracker.
    Assigns ephemeral `face_t1`, `face_t2` labels for live overlay continuity only;
    stores zero biometric embeddings and resets on session reset/stop.
    """

    def __init__(self, iou_threshold: float = 0.25, max_gap_s: float = 5.0) -> None:
        self._lock = threading.Lock()
        self._iou_threshold = iou_threshold
        self._max_gap_s = max_gap_s
        self._sessions: Dict[str, Tuple[int, Optional[_TrackState]]] = {}

    @staticmethod
    def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        ax1, ay1, aw, ah = a
        bx1, by1, bw, bh = b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = max(1, aw * ah + bw * bh - inter)
        return float(inter) / float(union)

    def assign(self, session_id: str, face: Optional[FaceBox], now_s: float) -> Optional[str]:
        if face is None:
            return None
        box = (face.x, face.y, face.w, face.h)
        with self._lock:
            counter, prev = self._sessions.get(session_id, (0, None))
            if prev is not None and (now_s - prev.last_seen_s) <= self._max_gap_s:
                if self._iou(prev.box, box) >= self._iou_threshold:
                    self._sessions[session_id] = (counter, _TrackState(prev.track_id, box, now_s))
                    return prev.track_id
            counter += 1
            tid = f"face_t{counter}"
            self._sessions[session_id] = (counter, _TrackState(tid, box, now_s))
            return tid

    def reset(self, session_id: Optional[str] = None) -> None:
        with self._lock:
            if session_id is None:
                self._sessions.clear()
            else:
                self._sessions.pop(session_id, None)


session_face_tracker = _SessionFaceTracker()


@dataclass
class _FERRunResult:
    predicted: Optional[str]
    confidence: Optional[float]
    probs: Dict[str, float]
    versions: Dict[str, str]
    abstention_threshold: float
    temperature: float
    model_key: Optional[str]
    model_label: Optional[str]
    imgsz: int
    classes: List[str]
    sha256: Optional[str]


def _run_fer_models(
    face_rgb_128: Optional[np.ndarray], face_gray_48: Optional[np.ndarray]
) -> _FERRunResult:
    global _yolo11_wrapper, _yolov8_wrapper
    versions: Dict[str, str] = {}
    readiness = {item.name: item for item in vision_model_registry.inspect_all()}

    if face_rgb_128 is not None:
        # Prefer YOLOv8n-cls (highest held-out Macro-F1 0.6330), then YOLO11n-cls (lowest ECE 0.0133)
        r8 = readiness.get("fer_yolov8n_cls")
        yolov8_path = vision_model_registry.get_model_path("fer_yolov8n_cls")
        if yolov8_path is not None and r8 is not None and r8.status == "ready":
            if _yolov8_wrapper is None or _yolov8_wrapper.weight_path != yolov8_path:
                _yolov8_wrapper = YOLOClassifierWrapper(yolov8_path)
            imgsz = int(str(r8.input_size).split("x")[0]) if "x" in r8.input_size else 128
            res = _yolov8_wrapper.predict(face_rgb_128, temperature=r8.temperature, imgsz=imgsz)
            if res is not None:
                label = f"yolov8n-cls(T={r8.temperature:.2f})"
                versions["fer"] = label
                return _FERRunResult(
                    predicted=res[0],
                    confidence=res[1],
                    probs=res[2],
                    versions=versions,
                    abstention_threshold=r8.abstention_threshold,
                    temperature=r8.temperature,
                    model_key="fer_yolov8n_cls",
                    model_label=label,
                    imgsz=imgsz,
                    classes=list(r8.classes),
                    sha256=r8.sha256,
                )

        r11 = readiness.get("fer_yolo11n_cls")
        yolo11_path = vision_model_registry.get_model_path("fer_yolo11n_cls")
        if yolo11_path is not None and r11 is not None and r11.status == "ready":
            if _yolo11_wrapper is None or _yolo11_wrapper.weight_path != yolo11_path:
                _yolo11_wrapper = YOLOClassifierWrapper(yolo11_path)
            imgsz = int(str(r11.input_size).split("x")[0]) if "x" in r11.input_size else 128
            res = _yolo11_wrapper.predict(face_rgb_128, temperature=r11.temperature, imgsz=imgsz)
            if res is not None:
                label = f"yolo11n-cls(T={r11.temperature:.2f})"
                versions["fer"] = label
                return _FERRunResult(
                    predicted=res[0],
                    confidence=res[1],
                    probs=res[2],
                    versions=versions,
                    abstention_threshold=r11.abstention_threshold,
                    temperature=r11.temperature,
                    model_key="fer_yolo11n_cls",
                    model_label=label,
                    imgsz=imgsz,
                    classes=list(r11.classes),
                    sha256=r11.sha256,
                )

    if face_gray_48 is not None:
        rcnn = readiness.get("fer_grayscale_cnn")
        cnn_path = vision_model_registry.get_model_path("fer_grayscale_cnn")
        if cnn_path is not None and rcnn is not None and rcnn.status == "ready":
            res = predict_grayscale_cnn(
                cnn_path,
                face_gray_48,
                class_names=tuple(rcnn.classes),
                temperature=rcnn.temperature,
            )
            if res is not None:
                label = f"paper_grayscale_cnn(T={rcnn.temperature:.2f})"
                versions["fer"] = label
                return _FERRunResult(
                    predicted=res[0],
                    confidence=res[1],
                    probs=res[2],
                    versions=versions,
                    abstention_threshold=rcnn.abstention_threshold,
                    temperature=rcnn.temperature,
                    model_key="fer_grayscale_cnn",
                    model_label=label,
                    imgsz=48,
                    classes=list(rcnn.classes),
                    sha256=rcnn.sha256,
                )

    versions["fer"] = "weights_missing"
    return _FERRunResult(
        predicted=None,
        confidence=None,
        probs={},
        versions=versions,
        abstention_threshold=0.35,
        temperature=1.0,
        model_key=None,
        model_label=None,
        imgsz=128,
        classes=[],
        sha256=None,
    )


def _run_optional_posture(face_rgb_128: Optional[np.ndarray]) -> Tuple[Optional[str], Optional[float], str]:
    global _posture_cache
    if face_rgb_128 is None:
        return None, None, "no_frame"
    ckpt = vision_model_registry.get_model_path("hand_posture_mobilenetv2")
    if ckpt is None:
        return None, None, "weights_missing"
    try:
        if _posture_cache is None or _posture_cache[0] != ckpt:
            meta = vision_model_registry.load_metadata("hand_posture_mobilenetv2")
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
            labels = tuple(meta.get("classes") or (state.get("classes") if isinstance(state, dict) else None) or POSTURE_CLASSES)
            temp = float(meta.get("temperature") or (state.get("temperature") if isinstance(state, dict) else 1.0) or 1.0)

            if isinstance(state, dict) and state.get("backbone") == "torchvision_mobilenet_v2":
                import torchvision.models as tvm  # type: ignore

                model = tvm.mobilenet_v2(weights=None)
                model.classifier[1] = torch.nn.Linear(model.last_channel, len(labels))
                model.load_state_dict(sd)
            else:
                model = HandPostureClassifier(num_classes=len(labels))
                model.load_state_dict(sd)
            model.eval()
            _posture_cache = (ckpt, model, labels, temp)

        _, model, labels, temp = _posture_cache
        tensor = (
            torch.from_numpy(face_rgb_128.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        with torch.no_grad():
            probs = torch.softmax(model(tensor) / max(0.05, temp), dim=-1).squeeze(0).numpy()
        idx = int(np.argmax(probs))
        return str(labels[idx]), round(float(probs[idx]), 4), "hand_posture_mobilenetv2"
    except Exception:
        return None, None, "load_error"


def _run_optional_eye_cnn(eye_crop: Optional[np.ndarray]) -> Tuple[Optional[str], str]:
    global _eye_cnn_cache
    if eye_crop is None:
        return None, "no_eye_crop"
    ckpt = vision_model_registry.get_model_path("eye_emotion_cnn")
    if ckpt is None:
        return None, "weights_missing"
    try:
        if _eye_cnn_cache is None or _eye_cnn_cache[0] != ckpt:
            meta = vision_model_registry.load_metadata("eye_emotion_cnn")
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
            labels = tuple(meta.get("classes") or (state.get("classes") if isinstance(state, dict) else None) or ("drowsy_cue", "alert_cue", "strained_cue"))
            temp = float(meta.get("temperature") or (state.get("temperature") if isinstance(state, dict) else 1.0) or 1.0)

            model = EyeEmotionCNN(num_classes=len(labels))
            model.load_state_dict(sd)
            model.eval()
            _eye_cnn_cache = (ckpt, model, labels, temp)

        _, model, labels, temp = _eye_cnn_cache
        tensor = (
            torch.from_numpy(eye_crop.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        with torch.no_grad():
            probs = torch.softmax(model(tensor) / max(0.05, temp), dim=-1).squeeze(0).numpy()
        idx = int(np.argmax(probs))
        return str(labels[idx]), "eye_emotion_cnn"
    except Exception:
        return None, "load_error"


class VisionInferenceService:
    """In-memory frame analyzer with strict privacy consent enforcement and full CV explainability."""

    def compute_gradcam_for_entry(
        self,
        entry: EphemeralAnalysisEntry,
        *,
        target_class: Optional[str] = None,
        alpha: float = 0.45,
    ) -> Dict[str, Any]:
        global _yolov8_wrapper, _yolo11_wrapper
        cache_key = f"{target_class or '__top__'}|{round(alpha, 2)}"
        if cache_key in entry.gradcam_by_class:
            cached = dict(entry.gradcam_by_class[cache_key])
            cached["cached"] = True
            return cached

        if entry.face_rgb_128 is None and entry.face_gray_48 is None:
            return {
                "available": False,
                "status": "no_face_crop",
                "message": "No face crop was available for this analysis.",
            }

        res: Dict[str, Any]
        if entry.fer_model_key == "fer_yolov8n_cls" and entry.face_rgb_128 is not None:
            path = vision_model_registry.get_model_path("fer_yolov8n_cls")
            if path is None:
                return {"available": False, "status": "weights_missing", "message": "YOLOv8n-cls checkpoint missing."}
            if _yolov8_wrapper is None or _yolov8_wrapper.weight_path != path:
                _yolov8_wrapper = YOLOClassifierWrapper(path)
            res = compute_yolo_gradcam(
                _yolov8_wrapper,
                entry.face_rgb_128,
                model_label=entry.fer_model_label or "yolov8n-cls",
                temperature=entry.fer_temperature,
                imgsz=entry.fer_imgsz,
                target_class=target_class,
                display_rgb=entry.face_crop_rgb,
                alpha=alpha,
            )
        elif entry.fer_model_key == "fer_yolo11n_cls" and entry.face_rgb_128 is not None:
            path = vision_model_registry.get_model_path("fer_yolo11n_cls")
            if path is None:
                return {"available": False, "status": "weights_missing", "message": "YOLO11n-cls checkpoint missing."}
            if _yolo11_wrapper is None or _yolo11_wrapper.weight_path != path:
                _yolo11_wrapper = YOLOClassifierWrapper(path)
            res = compute_yolo_gradcam(
                _yolo11_wrapper,
                entry.face_rgb_128,
                model_label=entry.fer_model_label or "yolo11n-cls",
                temperature=entry.fer_temperature,
                imgsz=entry.fer_imgsz,
                target_class=target_class,
                display_rgb=entry.face_crop_rgb,
                alpha=alpha,
            )
        elif entry.fer_model_key == "fer_grayscale_cnn" and entry.face_gray_48 is not None:
            path = vision_model_registry.get_model_path("fer_grayscale_cnn")
            if path is None:
                return {"available": False, "status": "weights_missing", "message": "PaperGrayscaleCNN checkpoint missing."}
            res = compute_grayscale_cnn_gradcam(
                path,
                entry.face_gray_48,
                class_names=tuple(entry.fer_classes),
                temperature=entry.fer_temperature,
                target_class=target_class,
                display_rgb=entry.face_crop_rgb,
                alpha=alpha,
            )
        else:
            res = {
                "available": False,
                "status": "unsupported_or_missing_model",
                "message": "No supported FER convolutional classifier was active for this analysis.",
            }

        res["analysis_id"] = entry.analysis_id
        res["cached"] = False
        if res.get("available"):
            entry.gradcam_by_class[cache_key] = res
        return res

    def compute_gradcam_by_id(
        self,
        analysis_id: str,
        *,
        target_class: Optional[str] = None,
        alpha: float = 0.45,
    ) -> Optional[Dict[str, Any]]:
        entry = vision_analysis_cache.get(analysis_id)
        if entry is None:
            return None
        return self.compute_gradcam_for_entry(entry, target_class=target_class, alpha=alpha)

    def analyze_frame_bytes(
        self,
        image_bytes: bytes,
        *,
        session_id: str = "default-vision-session",
        source_type: str = "image_upload",
        camera_device_id: Optional[str] = None,
        persist_observation: bool = True,
        frame_seq_id: Optional[int] = None,
        include_gradcam: bool = False,
    ) -> Tuple[Optional[VisionObservationRecord], Optional[str]]:
        t_total = time.perf_counter()
        consent = vision_repository.get_consent()
        if consent.paused:
            return None, "vision_monitoring_paused"
        if settings.VISION_DEFAULT_CONSENT_REQUIRED and not (
            consent.camera_enabled and consent.facial_analysis_consent
        ):
            return None, "explicit_consent_required"

        now_iso = utc_now_iso()
        now_s = time.monotonic()
        analysis_id = f"anl_{uuid.uuid4().hex[:10]}"
        stages: List[ProcessingStageRecord] = []

        stages.append(
            ProcessingStageRecord(
                stage="frame_acquisition",
                label="Frame Acquisition & Provenance",
                status="completed",
                duration_ms=0.0,
                summary=f"Received {len(image_bytes):,} bytes from {source_type} (in-memory only).",
                details={
                    "source_type": source_type,
                    "camera_device_id": camera_device_id,
                    "frame_seq_id": frame_seq_id,
                    "payload_bytes": len(image_bytes),
                    "storage_policy": "in_memory_ephemeral",
                },
            )
        )

        pre, err = preprocess_frame_bytes(image_bytes)
        if err or pre is None:
            return None, err or "frame_decode_failed"

        stages.append(
            ProcessingStageRecord(
                stage="decode_dimensions",
                label="Image Decoding & Validation",
                status="completed",
                duration_ms=pre.decode_ms,
                summary=f"Decoded RGB frame {pre.quality.width}x{pre.quality.height} px within 16 MP guard.",
                details={
                    "width": pre.quality.width,
                    "height": pre.quality.height,
                    "aspect_ratio": round(pre.quality.width / max(1, pre.quality.height), 3),
                },
            )
        )

        stages.append(
            ProcessingStageRecord(
                stage="quality_assessment",
                label="Quality, Blur & Lighting Gate",
                status="completed" if pre.quality.valid else "rejected",
                duration_ms=pre.quality_ms,
                summary=(
                    f"Quality score {pre.quality.quality_score:.2f} "
                    f"(blur var={pre.quality.blur_score:.1f}, brightness={pre.quality.brightness_mean:.1f})."
                    if pre.quality.valid
                    else f"Rejected: {pre.quality.rejection_reason}"
                ),
                details=pre.quality.model_dump(),
            )
        )

        if not pre.quality.valid:
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
            timings = {
                "decode_ms": pre.decode_ms,
                "quality_ms": pre.quality_ms,
                "face_detect_ms": 0.0,
                "total_ms": total_ms,
            }
            obs = VisionObservationRecord(
                analysis_id=analysis_id,
                frame_seq_id=frame_seq_id,
                session_id=session_id,
                source_type=source_type,
                camera_device_id=camera_device_id,
                observed_at=now_iso,
                face_detected=False,
                face_count=0,
                quality_score=pre.quality.quality_score,
                quality_flags=pre.quality.flags,
                drowsiness_state="unavailable",
                processing_stages=stages,
                stage_timings_ms=timings,
                inference_status="quality_rejected",
                message=f"Frame rejected by quality gate: {pre.quality.rejection_reason}",
                processing_provenance="in_memory_ephemeral",
                disclaimer=FER_DISCLAIMER,
            )
            if persist_observation:
                obs = vision_repository.insert_observation(obs, retention_hours=consent.retention_hours)
                obs = obs.model_copy(
                    update={
                        "analysis_id": analysis_id,
                        "frame_seq_id": frame_seq_id,
                        "processing_stages": stages,
                        "stage_timings_ms": timings,
                        "inference_status": "quality_rejected",
                        "message": f"Frame rejected by quality gate: {pre.quality.rejection_reason}",
                    }
                )
            vision_analysis_cache.put(
                EphemeralAnalysisEntry(
                    analysis_id=analysis_id,
                    observation_id=obs.id,
                    session_id=session_id,
                    source_type=source_type,
                    observed_at=now_iso,
                    frame_seq_id=frame_seq_id,
                    processing_stages=[s.model_dump() for s in stages],
                    stage_timings_ms=timings,
                    observation_summary=obs.model_dump(exclude={"processing_stages", "gradcam"}),
                )
            )
            return obs, None

        if not pre.face_detected:
            stages.append(
                ProcessingStageRecord(
                    stage="face_detection",
                    label="Face Localization & Session Tracking",
                    status="rejected",
                    duration_ms=pre.face_detect_ms,
                    summary="No face detected by MediaPipe FaceLandmarker, OpenCV Haar, or skin fallback.",
                    details={"face_count": 0, "detector": "none"},
                )
            )
            temporal_analyzer.push_and_predict(
                session_id=session_id,
                timestamp_s=now_s,
                face_detected=False,
                quality_valid=pre.quality.valid,
                face_rgb_128=None,
                frame_probs={},
            )
            sensor_snap = correlate_with_latest_vitals(now_iso)
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
            timings = {
                "decode_ms": pre.decode_ms,
                "quality_ms": pre.quality_ms,
                "face_detect_ms": pre.face_detect_ms,
                "total_ms": total_ms,
            }
            obs = VisionObservationRecord(
                analysis_id=analysis_id,
                frame_seq_id=frame_seq_id,
                session_id=session_id,
                source_type=source_type,
                camera_device_id=camera_device_id,
                observed_at=now_iso,
                face_detected=False,
                face_count=0,
                quality_score=pre.quality.quality_score,
                quality_flags=pre.quality.flags,
                drowsiness_state="occluded_or_missing",
                correlated_hr_bpm=sensor_snap.correlated_hr_bpm,
                correlated_skin_temp_c=sensor_snap.correlated_skin_temp_c,
                correlated_ambient_temp_c=sensor_snap.correlated_ambient_temp_c,
                correlated_ambient_humidity_pct=sensor_snap.correlated_ambient_humidity_pct,
                sensor_sync_delta_s=sensor_snap.sensor_sync_delta_s,
                sensor_sync_status=sensor_snap.sync_status,
                sensor_observed_at=sensor_snap.sensor_observed_at,
                processing_stages=stages,
                stage_timings_ms=timings,
                inference_status="no_face_detected",
                message="No clear face detected in frame.",
                processing_provenance="in_memory_ephemeral",
                disclaimer=FER_DISCLAIMER,
            )
            if persist_observation:
                obs = vision_repository.insert_observation(obs, retention_hours=consent.retention_hours)
                obs = obs.model_copy(
                    update={
                        "analysis_id": analysis_id,
                        "frame_seq_id": frame_seq_id,
                        "sensor_sync_status": sensor_snap.sync_status,
                        "sensor_observed_at": sensor_snap.sensor_observed_at,
                        "processing_stages": stages,
                        "stage_timings_ms": timings,
                        "inference_status": "no_face_detected",
                        "message": "No clear face detected in frame.",
                    }
                )
            vision_analysis_cache.put(
                EphemeralAnalysisEntry(
                    analysis_id=analysis_id,
                    observation_id=obs.id,
                    session_id=session_id,
                    source_type=source_type,
                    observed_at=now_iso,
                    frame_seq_id=frame_seq_id,
                    processing_stages=[s.model_dump() for s in stages],
                    stage_timings_ms=timings,
                    observation_summary=obs.model_dump(exclude={"processing_stages", "gradcam"}),
                )
            )
            return obs, None

        track_id = session_face_tracker.assign(session_id, pre.primary_face, now_s)
        stages.append(
            ProcessingStageRecord(
                stage="face_detection",
                label="Face Localization & Session Tracking",
                status="completed",
                duration_ms=pre.face_detect_ms,
                summary=(
                    f"Localized {pre.face_count} face(s) via {pre.primary_face.detector} "
                    f"(conf={pre.primary_face.confidence:.2f}, session track={track_id})."
                ),
                details={
                    "detector": pre.primary_face.detector,
                    "detection_confidence": pre.primary_face.confidence,
                    "face_count": pre.face_count,
                    "track_id": track_id,
                    "box": {
                        "x": pre.primary_face.x,
                        "y": pre.primary_face.y,
                        "w": pre.primary_face.w,
                        "h": pre.primary_face.h,
                    },
                    "landmarks_found": bool(pre.left_eye_points and pre.right_eye_points),
                },
            )
        )

        stages.append(
            ProcessingStageRecord(
                stage="crop_normalization",
                label="Face & Eye Crop Normalization",
                status="completed",
                duration_ms=0.0,
                summary=(
                    f"Extracted face crop {pre.primary_face.w}x{pre.primary_face.h} -> "
                    "128x128 RGB (YOLO) and 48x48 Gray (CNN) + 128x64 eye-band crop."
                ),
                details={
                    "raw_crop_shape": list(pre.face_crop_rgb.shape) if pre.face_crop_rgb is not None else None,
                    "yolo_input": "128x128 RGB [0,1]",
                    "cnn_input": "48x48 Gray [0,1]",
                    "eye_crop_present": pre.eye_pair_crop is not None,
                },
            )
        )

        t_fer = time.perf_counter()
        fer = _run_fer_models(pre.face_rgb_128, pre.face_gray_48)
        fer_ms = round((time.perf_counter() - t_fer) * 1000.0, 2)
        pred_expr = fer.predicted
        pred_conf = fer.confidence
        prob_map = fer.probs
        model_versions = dict(fer.versions)
        abstention_thr = fer.abstention_threshold

        uncertain = False
        raw_top_expr = pred_expr
        if pred_expr is not None and pred_conf is not None and pred_conf < abstention_thr:
            uncertain = True
            pred_expr = "uncertain"

        stages.append(
            ProcessingStageRecord(
                stage="fer_classification",
                label="Facial Expression Classification & Calibration",
                status="completed" if raw_top_expr is not None else "unavailable",
                duration_ms=fer_ms,
                summary=(
                    f"{fer.model_label}: top={raw_top_expr} ({pred_conf*100:.1f}% calibrated, T={fer.temperature:.2f})"
                    + (f" -> abstained (<{abstention_thr*100:.0f}%)" if uncertain else "")
                    if raw_top_expr is not None and pred_conf is not None
                    else "No verified FER weights loaded."
                ),
                details={
                    "model_key": fer.model_key,
                    "model_label": fer.model_label,
                    "raw_top_class": raw_top_expr,
                    "reported_class": pred_expr,
                    "calibrated_confidence": pred_conf,
                    "temperature": fer.temperature,
                    "abstention_threshold": abstention_thr,
                    "abstained": uncertain,
                    "ontology": "7-class FER-2013",
                    "classes": fer.classes,
                    "sha256": fer.sha256,
                },
            )
        )

        # Mathematical EAR drowsiness using genuine 6-point MediaPipe landmarks (consent gated)
        t_ear = time.perf_counter()
        if consent.drowsiness_alerts_consent:
            ear_res = drowsiness_tracker.update(
                session_id=session_id,
                timestamp_s=now_s,
                left_eye_points=pre.left_eye_points or None,
                right_eye_points=pre.right_eye_points or None,
                fallback_eye_boxes=pre.eye_boxes if not pre.left_eye_points else None,
            )
            ear_status = "completed" if ear_res.ear_value is not None else "unavailable"
        else:
            ear_res = drowsiness_tracker.update(session_id=session_id, timestamp_s=now_s)
            ear_res.drowsiness_state = "unavailable"
            ear_res.ear_value = None
            ear_status = "skipped"
        ear_ms = round((time.perf_counter() - t_ear) * 1000.0, 2)
        model_versions["ear"] = ear_res.landmarks_method

        ear_details = {
            "formula": "EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)",
            "left_ear": ear_res.left_ear,
            "right_ear": ear_res.right_ear,
            "combined_ear": ear_res.ear_value,
            "threshold": ear_res.threshold_used,
            "consecutive_low_frames": ear_res.consecutive_low_frames,
            "drowsiness_state": ear_res.drowsiness_state,
            "drowsiness_duration_s": ear_res.drowsiness_duration_s,
            "landmarks_method": ear_res.landmarks_method,
            "left_eye_point_count": len(pre.left_eye_points),
            "right_eye_point_count": len(pre.right_eye_points),
        }
        stages.append(
            ProcessingStageRecord(
                stage="landmarks_ear",
                label="Eye Landmarks & EAR Drowsiness",
                status=ear_status,
                duration_ms=ear_ms,
                summary=(
                    f"EAR={ear_res.ear_value:.3f} (L={ear_res.left_ear}, R={ear_res.right_ear}, state={ear_res.drowsiness_state})"
                    if ear_res.ear_value is not None
                    else (
                        "Skipped because Drowsiness Monitoring consent is disabled."
                        if ear_status == "skipped"
                        else f"Eye landmarks unavailable ({ear_res.landmarks_method})."
                    )
                ),
                details=ear_details,
            )
        )

        # Temporal CNN+LSTM analysis (ONLY on sequential live frames, never on single uploaded photo)
        t_temp = time.perf_counter()
        temporal_expr = None
        temporal_conf = None
        temporal_win = 0
        temporal_model_used = None
        temporal_status = "skipped"
        temporal_summary = "Skipped because Temporal Sequence consent is disabled."
        is_sequential_source = source_type in ("browser_webcam", "esp32_cam", "esp32_cam_local_gateway")
        if consent.temporal_analysis_consent and is_sequential_source:
            t_res = temporal_analyzer.push_and_predict(
                session_id=session_id,
                timestamp_s=now_s,
                face_detected=pre.face_detected,
                quality_valid=pre.quality.valid,
                face_rgb_128=pre.face_rgb_128,
                frame_probs=prob_map,
            )
            temporal_win = t_res.window_size
            temporal_model_used = t_res.model_used
            temporal_expr = t_res.temporal_expression
            temporal_conf = t_res.temporal_confidence
            model_versions["temporal"] = t_res.model_used
            temporal_status = "completed" if temporal_expr else "unavailable"
            temporal_summary = (
                f"{temporal_model_used}: {temporal_expr} ({temporal_conf*100:.1f}%, window {temporal_win}/4 frames, 6-class CREMA-D)."
                if temporal_expr and temporal_conf is not None
                else f"Collecting sequential buffer ({temporal_win}/4 valid frames required for TemporalCNNLSTM)."
            )
        elif consent.temporal_analysis_consent and not is_sequential_source:
            temporal_model_used = "single_image_not_sequential"
            model_versions["temporal"] = "single_image_not_sequential"
            temporal_status = "skipped"
            temporal_summary = "Skipped for single uploaded image (temporal CNN-LSTM requires sequential webcam/ESP32-CAM frames)."
        temporal_ms = round((time.perf_counter() - t_temp) * 1000.0, 2)

        temporal_details = {
            "is_sequential_source": is_sequential_source,
            "window_size": temporal_win,
            "required_frames": 4,
            "model_used": temporal_model_used,
            "temporal_expression": temporal_expr,
            "temporal_confidence": temporal_conf,
            "ontology": "6-class CREMA-D (separate from 7-class FER-2013)",
        }
        stages.append(
            ProcessingStageRecord(
                stage="temporal_sequence",
                label="Temporal CNN-LSTM Sequence",
                status=temporal_status,
                duration_ms=temporal_ms,
                summary=temporal_summary,
                details=temporal_details,
            )
        )

        # Optional Posture & Secondary Eye-Region models
        t_opt = time.perf_counter()
        posture_cue = None
        posture_conf = None
        posture_status = "skipped"
        if consent.posture_analysis_consent:
            posture_cue, posture_conf, p_status = _run_optional_posture(pre.face_rgb_128)
            model_versions["posture"] = p_status
            posture_status = "completed" if posture_cue else "unavailable"

        eye_cue, eye_status = _run_optional_eye_cnn(pre.eye_pair_crop)
        model_versions["eye_cnn"] = eye_status
        opt_ms = round((time.perf_counter() - t_opt) * 1000.0, 2)
        stages.append(
            ProcessingStageRecord(
                stage="optional_secondary_cues",
                label="Secondary Hand/Posture & Eye-Region Cues",
                status="completed" if (posture_cue or eye_cue) else posture_status,
                duration_ms=opt_ms,
                summary=(
                    f"Hand/Posture={posture_cue or 'skipped/off'} (10-class LeapGestRecog); "
                    f"Eye-CNN={eye_cue or eye_status} (6-class DIU experimental)."
                ),
                details={
                    "posture_consent": consent.posture_analysis_consent,
                    "posture_cue": posture_cue,
                    "posture_confidence": posture_conf,
                    "eye_region_cue": eye_cue,
                    "eye_cnn_status": eye_status,
                },
            )
        )

        sensor_snap = correlate_with_latest_vitals(now_iso)
        stages.append(
            ProcessingStageRecord(
                stage="sensor_correlation",
                label="IoT Vitals Timestamp Alignment",
                status="completed" if sensor_snap.sync_status == "synchronized" else "unavailable",
                duration_ms=0.0,
                summary=(
                    f"Aligned with IoT vitals (status={sensor_snap.sync_status}, "
                    f"HR={sensor_snap.correlated_hr_bpm} BPM, Skin={sensor_snap.correlated_skin_temp_c} C)."
                ),
                details=sensor_snap.model_dump(),
            )
        )

        if pred_expr is None:
            inf_status = "model_weights_missing"
            msg = (
                "No verified FER weights found (yolov8n-cls.pt / yolo11n-cls.pt / paper_grayscale_cnn.pt). "
                "Quality, face detection, and sensor correlation completed honestly."
            )
        elif uncertain:
            inf_status = "uncertain_low_confidence"
            msg = f"Calibrated confidence ({pred_conf:.2f}) below abstention threshold ({abstention_thr:.2f})."
        else:
            inf_status = "ok"
            msg = None

        overlay_payload = None
        if pre.primary_face is not None:
            overlay_payload = {
                "frame_seq_id": frame_seq_id,
                "track_id": track_id,
                "frame_width": int(pre.quality.width),
                "frame_height": int(pre.quality.height),
                "detector": pre.primary_face.detector,
                "detection_confidence": pre.primary_face.confidence,
                "face_box": {
                    "x": pre.primary_face.x,
                    "y": pre.primary_face.y,
                    "w": pre.primary_face.w,
                    "h": pre.primary_face.h,
                },
                "left_eye_points": pre.left_eye_points,
                "right_eye_points": pre.right_eye_points,
                "eye_boxes": pre.eye_boxes,
            }

        timings = {
            "decode_ms": pre.decode_ms,
            "quality_ms": pre.quality_ms,
            "face_detect_ms": pre.face_detect_ms,
            "fer_ms": fer_ms,
            "ear_ms": ear_ms,
            "temporal_ms": temporal_ms,
            "optional_ms": opt_ms,
            "gradcam_ms": 0.0,
            "total_ms": round((time.perf_counter() - t_total) * 1000.0, 2),
        }

        obs = VisionObservationRecord(
            analysis_id=analysis_id,
            frame_seq_id=frame_seq_id,
            track_id=track_id,
            session_id=session_id,
            source_type=source_type,
            camera_device_id=camera_device_id,
            observed_at=now_iso,
            face_detected=True,
            face_count=pre.face_count,
            quality_score=pre.quality.quality_score,
            quality_flags=pre.quality.flags,
            predicted_expression=pred_expr,
            expression_probs=prob_map,
            confidence=pred_conf,
            calibration_temperature=fer.temperature,
            abstention_threshold=abstention_thr,
            temporal_window_size=temporal_win,
            temporal_model_used=temporal_model_used,
            temporal_expression=temporal_expr,
            temporal_confidence=temporal_conf,
            ear_value=ear_res.ear_value,
            left_ear=ear_res.left_ear,
            right_ear=ear_res.right_ear,
            drowsiness_state=ear_res.drowsiness_state,
            drowsiness_duration_s=ear_res.drowsiness_duration_s,
            posture_cue=posture_cue,
            posture_confidence=posture_conf,
            eye_region_cue=eye_cue,
            model_versions=model_versions,
            correlated_hr_bpm=sensor_snap.correlated_hr_bpm,
            correlated_skin_temp_c=sensor_snap.correlated_skin_temp_c,
            correlated_ambient_temp_c=sensor_snap.correlated_ambient_temp_c,
            correlated_ambient_humidity_pct=sensor_snap.correlated_ambient_humidity_pct,
            sensor_sync_delta_s=sensor_snap.sensor_sync_delta_s,
            sensor_sync_status=sensor_snap.sync_status,
            sensor_observed_at=sensor_snap.sensor_observed_at,
            overlay=overlay_payload,
            processing_stages=stages,
            stage_timings_ms=timings,
            ear_details=ear_details,
            processing_provenance="in_memory_ephemeral",
            inference_status=inf_status,
            message=msg,
            disclaimer=FER_DISCLAIMER,
        )
        if persist_observation:
            obs = vision_repository.insert_observation(obs, retention_hours=consent.retention_hours)

        entry = EphemeralAnalysisEntry(
            analysis_id=analysis_id,
            observation_id=obs.id,
            session_id=session_id,
            source_type=source_type,
            observed_at=now_iso,
            frame_seq_id=frame_seq_id,
            track_id=track_id,
            face_crop_rgb=pre.face_crop_rgb,
            face_rgb_128=pre.face_rgb_128,
            face_gray_48=pre.face_gray_48,
            eye_pair_crop=pre.eye_pair_crop,
            fer_model_key=fer.model_key,
            fer_model_label=fer.model_label,
            fer_temperature=fer.temperature,
            fer_abstention_threshold=abstention_thr,
            fer_imgsz=fer.imgsz,
            fer_classes=fer.classes,
            fer_sha256=fer.sha256,
            processing_stages=[s.model_dump() for s in stages],
            stage_timings_ms=timings,
            ear_details=ear_details,
            temporal_details=temporal_details,
            overlay=overlay_payload,
            observation_summary=obs.model_dump(exclude={"processing_stages", "gradcam"}),
        )

        gradcam_payload = None
        if include_gradcam and fer.model_key is not None:
            gradcam_payload = self.compute_gradcam_for_entry(entry)
            g_ms = float(gradcam_payload.get("latency_ms") or 0.0)
            timings["gradcam_ms"] = g_ms
            timings["total_ms"] = round((time.perf_counter() - t_total) * 1000.0, 2)
            stages.append(
                ProcessingStageRecord(
                    stage="gradcam_explainability",
                    label="Grad-CAM Spatial Attribution",
                    status="completed" if gradcam_payload.get("available") else "unavailable",
                    duration_ms=g_ms,
                    summary=(
                        f"Computed Grad-CAM on layer {gradcam_payload.get('target_layer')} "
                        f"for class '{gradcam_payload.get('target_class')}'."
                        if gradcam_payload.get("available")
                        else str(gradcam_payload.get("message") or "Grad-CAM unavailable.")
                    ),
                    details={
                        "target_layer": gradcam_payload.get("target_layer"),
                        "target_class": gradcam_payload.get("target_class"),
                        "feature_map_shape": gradcam_payload.get("feature_map_shape"),
                    },
                )
            )
            entry.processing_stages = [s.model_dump() for s in stages]
            entry.stage_timings_ms = timings

        vision_analysis_cache.put(entry)

        # Event-driven automatic 6-agent orchestration on qualifying sequential observations
        if persist_observation and is_sequential_source and obs.id is not None:
            try:
                from backend.app.vision.multi_agent import wellness_multi_agent_service

                wellness_multi_agent_service.maybe_auto_trigger(session_id, obs.id)
            except Exception:
                pass

        obs = obs.model_copy(
            update={
                "analysis_id": analysis_id,
                "frame_seq_id": frame_seq_id,
                "track_id": track_id,
                "calibration_temperature": fer.temperature,
                "abstention_threshold": abstention_thr,
                "overlay": overlay_payload,
                "processing_stages": stages,
                "stage_timings_ms": timings,
                "ear_details": ear_details,
                "gradcam": gradcam_payload,
                "sensor_sync_status": sensor_snap.sync_status,
                "sensor_observed_at": sensor_snap.sensor_observed_at,
                "inference_status": inf_status,
                "message": msg,
            }
        )
        return obs, None

    def ingest_aggregated_observation(
        self, payload: VisionAggregatedIngestRequest
    ) -> Tuple[Optional[VisionObservationRecord], Optional[str]]:
        consent = vision_repository.get_consent()
        if consent.paused:
            return None, "vision_monitoring_paused"
        if settings.VISION_DEFAULT_CONSENT_REQUIRED and not (
            consent.camera_enabled and consent.facial_analysis_consent
        ):
            return None, "explicit_consent_required"

        now_iso = payload.observed_at or utc_now_iso()
        sensor_snap = correlate_with_latest_vitals(now_iso)
        obs = VisionObservationRecord(
            session_id=payload.session_id,
            source_type=payload.source_type,
            camera_device_id=payload.camera_device_id,
            observed_at=now_iso,
            face_detected=payload.face_detected,
            face_count=payload.face_count,
            quality_score=payload.quality_score,
            quality_flags=payload.quality_flags,
            predicted_expression=payload.predicted_expression,
            expression_probs=payload.expression_probs,
            confidence=payload.confidence,
            temporal_window_size=payload.temporal_window_size,
            temporal_model_used=payload.temporal_model_used,
            temporal_expression=payload.temporal_expression,
            temporal_confidence=payload.temporal_confidence,
            ear_value=payload.ear_value,
            left_ear=payload.left_ear,
            right_ear=payload.right_ear,
            drowsiness_state=payload.drowsiness_state if consent.drowsiness_alerts_consent else "unavailable",
            drowsiness_duration_s=payload.drowsiness_duration_s,
            posture_cue=payload.posture_cue if consent.posture_analysis_consent else None,
            posture_confidence=payload.posture_confidence if consent.posture_analysis_consent else None,
            eye_region_cue=payload.eye_region_cue,
            model_versions=payload.model_versions,
            correlated_hr_bpm=sensor_snap.correlated_hr_bpm,
            correlated_skin_temp_c=sensor_snap.correlated_skin_temp_c,
            correlated_ambient_temp_c=sensor_snap.correlated_ambient_temp_c,
            correlated_ambient_humidity_pct=sensor_snap.correlated_ambient_humidity_pct,
            sensor_sync_delta_s=sensor_snap.sensor_sync_delta_s,
            processing_provenance=payload.processing_provenance,
            inference_status="ok" if payload.predicted_expression else "aggregated_no_expression",
            disclaimer=FER_DISCLAIMER,
        )
        saved = vision_repository.insert_observation(obs, retention_hours=consent.retention_hours)
        return saved, None


vision_inference_service = VisionInferenceService()
