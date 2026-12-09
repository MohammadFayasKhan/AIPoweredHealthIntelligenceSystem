"""
Image validation, genuine MediaPipe 478-point face/eye landmark localization
(with OpenCV Haar fallback), quality gating, and crop normalization.

Implements:
- 16 MP decompression bomb protection (`MAX_IMAGE_PIXELS = 16_000_000`)
- Corrupt byte / non-image guard
- Brightness & Laplacian-gradient blur scoring
- MediaPipe FaceLandmarker (`data/vision/models/face_landmarker.task`) extracting
  exact 6-point left/right eye contours for mathematical EAR and tight face crops
- OpenCV Haar face + eye fallback when MediaPipe is absent, plus YCbCr skin
  geometry fallback only when no OpenCV/MediaPipe face is found
- Exact crop preparation for 48x48 grayscale CNN and 128x128 RGB YOLO / MobileNetV2
"""

from __future__ import annotations

import io
import logging
import threading
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from backend.app.config import settings
from backend.app.vision.schemas import QualityAssessment

logger = logging.getLogger("health_monitor.vision.preprocessing")

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB upload cap
MAX_IMAGE_PIXELS = 16_000_000  # 16 MP decompression guard
MIN_DIMENSION = 48
MIN_BLUR_VARIANCE = 18.0

# MediaPipe 478-point standard 6-point EAR eye indices
MP_LEFT_EYE_IDX = (33, 160, 158, 133, 153, 144)
MP_RIGHT_EYE_IDX = (362, 385, 387, 263, 373, 380)

try:
    import cv2  # type: ignore

    cv2.setNumThreads(0)
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore

_mp_lock = threading.Lock()
_mp_landmarker = None
_mp_init_attempted = False


def _get_mediapipe_landmarker():
    global _mp_landmarker, _mp_init_attempted
    if _mp_init_attempted:
        return _mp_landmarker
    with _mp_lock:
        if _mp_init_attempted:
            return _mp_landmarker
        _mp_init_attempted = True
        task_path = settings.vision_models_dir / "face_landmarker.task"
        if not task_path.exists():
            return None
        try:
            from mediapipe.tasks import python as mp_py  # type: ignore
            from mediapipe.tasks.python import vision as mp_vis  # type: ignore

            try:
                base_opts = mp_py.BaseOptions(
                    model_asset_path=str(task_path),
                    delegate=mp_py.BaseOptions.Delegate.CPU,
                )
            except Exception:
                base_opts = mp_py.BaseOptions(model_asset_path=str(task_path))

            opts = mp_vis.FaceLandmarkerOptions(
                base_options=base_opts,
                num_faces=3,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
            )
            _mp_landmarker = mp_vis.FaceLandmarker.create_from_options(opts)
        except Exception as exc:
            logger.warning("MediaPipe FaceLandmarker init failed (using OpenCV Haar fallback): %s", exc)
            _mp_landmarker = None
        return _mp_landmarker


@dataclass
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    detector: str
    confidence: float


@dataclass
class PreprocessedFrame:
    rgb: np.ndarray
    quality: QualityAssessment
    face_detected: bool
    face_count: int
    primary_face: Optional[FaceBox]
    face_rgb_128: Optional[np.ndarray]
    face_gray_48: Optional[np.ndarray]
    eye_pair_crop: Optional[np.ndarray]
    eye_boxes: List[Tuple[int, int, int, int]]
    left_eye_points: List[Tuple[float, float]] = field(default_factory=list)
    right_eye_points: List[Tuple[float, float]] = field(default_factory=list)
    face_crop_rgb: Optional[np.ndarray] = None
    decode_ms: float = 0.0
    quality_ms: float = 0.0
    face_detect_ms: float = 0.0


def decode_image_safely(image_bytes: bytes) -> Tuple[Optional[Image.Image], Optional[str]]:
    """Decodes JPEG/PNG bytes strictly with 16 MP decompression-bomb guard."""
    if not image_bytes:
        return None, "empty_payload"
    if len(image_bytes) > MAX_IMAGE_BYTES:
        return None, f"payload_exceeds_{MAX_IMAGE_BYTES}_bytes"
    old_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            if width * height > MAX_IMAGE_PIXELS:
                return None, "image_exceeds_16mp_limit"
            if width < MIN_DIMENSION or height < MIN_DIMENSION:
                return None, f"resolution_below_{MIN_DIMENSION}px"
            img = ImageOps.exif_transpose(img).convert("RGB")
            return img.copy(), None
    except Image.DecompressionBombError:
        return None, "decompression_bomb_rejected"
    except Exception:
        return None, "corrupt_or_unsupported_image"
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit


def _laplacian_variance(gray: np.ndarray) -> float:
    """Computes discrete 4-neighbor Laplacian variance in pure NumPy."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    g = gray.astype(np.float32)
    lap = (
        g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(np.var(lap))


def assess_image_quality(rgb: np.ndarray) -> QualityAssessment:
    h, w = rgb.shape[:2]
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    blur_var = _laplacian_variance(gray)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    flags: List[str] = []
    if w < 96 or h < 96:
        flags.append("low_resolution")
    if blur_var < MIN_BLUR_VARIANCE:
        flags.append("blurry_or_flat")
    if brightness < 38.0:
        flags.append("underexposed")
    elif brightness > 228.0:
        flags.append("overexposed")
    if contrast < 12.0:
        flags.append("low_contrast")

    blur_norm = min(1.0, blur_var / 140.0)
    exposure_norm = max(0.0, 1.0 - abs(brightness - 128.0) / 128.0)
    contrast_norm = min(1.0, contrast / 48.0)
    score = round(0.45 * blur_norm + 0.35 * exposure_norm + 0.20 * contrast_norm, 3)

    rejection = None
    valid = True
    if "underexposed" in flags and brightness < 15.0:
        valid = False
        rejection = "frame_too_dark"
    elif "low_contrast" in flags and contrast < 3.0:
        valid = False
        rejection = "blank_or_uniform_frame"

    return QualityAssessment(
        valid=valid,
        width=int(w),
        height=int(h),
        blur_score=round(blur_var, 2),
        brightness_mean=round(brightness, 2),
        quality_score=score,
        flags=flags,
        rejection_reason=rejection,
    )


def _detect_faces_mediapipe(
    rgb: np.ndarray,
) -> Tuple[List[FaceBox], List[Tuple[float, float]], List[Tuple[float, float]]]:
    landmarker = _get_mediapipe_landmarker()
    if landmarker is None:
        return [], [], []
    try:
        import mediapipe as mp  # type: ignore

        h, w = rgb.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        with _mp_lock:
            res = landmarker.detect(mp_img)
        if not res.face_landmarks:
            return [], [], []

        boxes: List[FaceBox] = []
        primary_left: List[Tuple[float, float]] = []
        primary_right: List[Tuple[float, float]] = []

        scored = []
        for lms in res.face_landmarks:
            xs = [lm.x * w for lm in lms]
            ys = [lm.y * h for lm in lms]
            x1, x2 = max(0, int(min(xs))), min(w, int(max(xs)))
            y1, y2 = max(0, int(min(ys))), min(h, int(max(ys)))
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            # Slight padding (12%) for full facial expression context
            pad_x, pad_y = int(bw * 0.12), int(bh * 0.12)
            px1 = max(0, x1 - pad_x)
            py1 = max(0, y1 - pad_y)
            px2 = min(w, x2 + pad_x)
            py2 = min(h, y2 + pad_y)
            scored.append(
                (
                    (px2 - px1) * (py2 - py1),
                    FaceBox(
                        x=px1,
                        y=py1,
                        w=px2 - px1,
                        h=py2 - py1,
                        detector="mediapipe_face_landmarker",
                        confidence=0.95,
                    ),
                    lms,
                )
            )
        scored.sort(key=lambda item: item[0], reverse=True)
        boxes = [item[1] for item in scored]
        top_lms = scored[0][2]
        if len(top_lms) > max(MP_RIGHT_EYE_IDX):
            primary_left = [
                (round(float(top_lms[i].x * w), 1), round(float(top_lms[i].y * h), 1))
                for i in MP_LEFT_EYE_IDX
            ]
            primary_right = [
                (round(float(top_lms[i].x * w), 1), round(float(top_lms[i].y * h), 1))
                for i in MP_RIGHT_EYE_IDX
            ]
        return boxes, primary_left, primary_right
    except Exception:
        return [], [], []


def _detect_faces_cv2(rgb: np.ndarray) -> Tuple[List[FaceBox], List[Tuple[int, int, int, int]]]:
    if cv2 is None:
        return [], []
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    face_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    eye_xml = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
    face_cascade = cv2.CascadeClassifier(face_xml)
    eye_cascade = cv2.CascadeClassifier(eye_xml)
    if face_cascade.empty():
        return [], []
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(48, 48))
    boxes = [
        FaceBox(x=int(x), y=int(y), w=int(w), h=int(h), detector="opencv_haar", confidence=0.85)
        for (x, y, w, h) in faces
    ]
    boxes.sort(key=lambda b: b.w * b.h, reverse=True)

    eye_boxes: List[Tuple[int, int, int, int]] = []
    if boxes and not eye_cascade.empty():
        p = boxes[0]
        roi = gray[p.y : p.y + int(p.h * 0.6), p.x : p.x + p.w]
        detected_eyes = eye_cascade.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=4, minSize=(16, 12))
        for (ex, ey, ew, eh) in detected_eyes[:2]:
            eye_boxes.append((p.x + int(ex), p.y + int(ey), int(ew), int(eh)))
    return boxes, eye_boxes


def _detect_face_skin_fallback(rgb: np.ndarray) -> List[FaceBox]:
    """
    Lightweight YCbCr skin-chrominance estimator used ONLY when MediaPipe and OpenCV
    Haar return zero detections (e.g. unit-test synthetic patches or extreme lighting).
    """
    h, w = rgb.shape[:2]
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    y = 0.299 * r + 0.587 * g + 0.114 * b

    skin = (y > 45) & (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)
    ratio = float(np.mean(skin))
    if ratio < 0.06 or ratio > 0.85:
        return []

    ys, xs = np.where(skin)
    if len(xs) < 60:
        return []
    x1, x2 = int(np.percentile(xs, 5)), int(np.percentile(xs, 95))
    y1, y2 = int(np.percentile(ys, 5)), int(np.percentile(ys, 95))
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    aspect = bw / float(bh)
    if bw < w * 0.12 or bh < h * 0.15 or aspect < 0.45 or aspect > 1.8:
        return []
    return [FaceBox(x=x1, y=y1, w=bw, h=bh, detector="ycbcr_skin_fallback", confidence=0.55)]


def preprocess_frame_bytes(image_bytes: bytes) -> Tuple[Optional[PreprocessedFrame], Optional[str]]:
    """Decodes image bytes safely, evaluates quality, localizes face & eye landmarks, and crops."""
    import time

    t_dec = time.perf_counter()
    pil_img, err = decode_image_safely(image_bytes)
    decode_ms = round((time.perf_counter() - t_dec) * 1000.0, 2)
    if err or pil_img is None:
        return None, err

    rgb = np.asarray(pil_img, dtype=np.uint8)
    t_qual = time.perf_counter()
    quality = assess_image_quality(rgb)
    quality_ms = round((time.perf_counter() - t_qual) * 1000.0, 2)

    t_det = time.perf_counter()
    boxes, left_pts, right_pts = _detect_faces_mediapipe(rgb)
    eye_boxes: List[Tuple[int, int, int, int]] = []
    if not boxes:
        boxes, eye_boxes = _detect_faces_cv2(rgb)
    if not boxes:
        boxes = _detect_face_skin_fallback(rgb)
    face_detect_ms = round((time.perf_counter() - t_det) * 1000.0, 2)

    face_detected = len(boxes) > 0
    primary = boxes[0] if boxes else None
    face_crop_rgb = None
    face_rgb_128 = None
    face_gray_48 = None
    eye_pair_crop = None

    if primary is not None:
        h, w = rgb.shape[:2]
        x1 = max(0, primary.x)
        y1 = max(0, primary.y)
        x2 = min(w, primary.x + primary.w)
        y2 = min(h, primary.y + primary.h)
        face_crop_rgb = rgb[y1:y2, x1:x2].copy()
        crop = Image.fromarray(face_crop_rgb)
        face_rgb_128 = np.asarray(crop.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.uint8)
        face_gray_48 = np.asarray(
            crop.convert("L").resize((48, 48), Image.Resampling.BILINEAR), dtype=np.uint8
        )
        eh = max(16, int((y2 - y1) * 0.35))
        ey1 = y1 + int((y2 - y1) * 0.18)
        ey2 = min(y2, ey1 + eh)
        if ey2 > ey1 + 4 and x2 > x1 + 4:
            eye_crop_img = Image.fromarray(rgb[ey1:ey2, x1:x2]).resize(
                (128, 64), Image.Resampling.BILINEAR
            )
            eye_pair_crop = np.asarray(eye_crop_img, dtype=np.uint8)

    return (
        PreprocessedFrame(
            rgb=rgb,
            quality=quality,
            face_detected=face_detected,
            face_count=len(boxes),
            primary_face=primary,
            face_rgb_128=face_rgb_128,
            face_gray_48=face_gray_48,
            eye_pair_crop=eye_pair_crop,
            eye_boxes=eye_boxes,
            left_eye_points=left_pts,
            right_eye_points=right_pts,
            face_crop_rgb=face_crop_rgb,
            decode_ms=decode_ms,
            quality_ms=quality_ms,
            face_detect_ms=face_detect_ms,
        ),
        None,
    )
