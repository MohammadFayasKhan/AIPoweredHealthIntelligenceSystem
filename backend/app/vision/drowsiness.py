"""
Mathematical Eye Aspect Ratio (EAR) drowsiness & blink persistence detector.

Implements the paper's EAR formula:
    EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
with per-session temporal state distinguishing brief blinks (< 0.5s) from
early drowsiness (>= 1.5s) and sustained drowsiness (>= 3.0s). Handles missing
or occluded eye landmarks cleanly without inventing values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

from backend.app.vision.schemas import EARMetrics

Point2D = Tuple[float, float]


def _dist(a: Point2D, b: Point2D) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def compute_ear(eye_points: Sequence[Point2D]) -> Optional[float]:
    """
    Computes Eye Aspect Ratio for a 6-point eye contour `[p1, p2, p3, p4, p5, p6]`.
    Returns None if points are invalid or horizontal width is zero.
    """
    if len(eye_points) != 6:
        return None
    p1, p2, p3, p4, p5, p6 = eye_points
    horiz = _dist(p1, p4)
    if horiz <= 1e-5:
        return None
    vert1 = _dist(p2, p6)
    vert2 = _dist(p3, p5)
    ear = (vert1 + vert2) / (2.0 * horiz)
    return round(float(ear), 4)


@dataclass
class _SessionEARState:
    low_start_ts: Optional[float] = None
    consecutive_low_frames: int = 0
    last_ts: Optional[float] = None


class DrowsinessTracker:
    """Tracks EAR across timestamps per session to distinguish blinks vs drowsiness."""

    def __init__(
        self,
        ear_threshold: float = 0.21,
        early_drowsy_seconds: float = 1.5,
        sustained_drowsy_seconds: float = 3.0,
    ) -> None:
        self.ear_threshold = ear_threshold
        self.early_drowsy_seconds = early_drowsy_seconds
        self.sustained_drowsy_seconds = sustained_drowsy_seconds
        self._sessions: Dict[str, _SessionEARState] = {}

    def reset(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def update(
        self,
        session_id: str,
        timestamp_s: float,
        left_eye_points: Optional[Sequence[Point2D]] = None,
        right_eye_points: Optional[Sequence[Point2D]] = None,
        fallback_eye_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    ) -> EARMetrics:
        state = self._sessions.setdefault(session_id, _SessionEARState())

        # Reset tracker if large gap (> 5s) occurred between frames
        if state.last_ts is not None and (timestamp_s - state.last_ts) > 5.0:
            state.low_start_ts = None
            state.consecutive_low_frames = 0
        state.last_ts = timestamp_s

        left_ear = compute_ear(left_eye_points) if left_eye_points else None
        right_ear = compute_ear(right_eye_points) if right_eye_points else None
        method = "6pt_landmarks"

        valid_ears = [v for v in (left_ear, right_ear) if v is not None]
        mean_ear: Optional[float] = None
        if valid_ears:
            mean_ear = round(sum(valid_ears) / len(valid_ears), 4)
        elif fallback_eye_boxes:
            # Box aspect proxy only when Haar eye boxes exist without 6-pt landmarks
            ratios = [h / float(w) for (_, _, w, h) in fallback_eye_boxes if w > 0]
            if ratios:
                # Haar eye box height/width scales higher than tight lid contour (~2.2x)
                mean_ear = round(min(0.45, (sum(ratios) / len(ratios)) * 0.45), 4)
                method = "opencv_eye_box_proxy"

        if mean_ear is None:
            state.low_start_ts = None
            state.consecutive_low_frames = 0
            return EARMetrics(
                ear_value=None,
                left_ear=left_ear,
                right_ear=right_ear,
                drowsiness_state="occluded_or_missing",
                drowsiness_duration_s=0.0,
                consecutive_low_frames=0,
                threshold_used=self.ear_threshold,
                landmarks_method="unavailable",
            )

        if mean_ear < self.ear_threshold:
            if state.low_start_ts is None:
                state.low_start_ts = timestamp_s
            state.consecutive_low_frames += 1
            duration = max(0.0, timestamp_s - state.low_start_ts)
            if duration >= self.sustained_drowsy_seconds:
                d_state = "sustained_drowsiness"
            elif duration >= self.early_drowsy_seconds:
                d_state = "early_drowsiness"
            else:
                d_state = "blink"
            return EARMetrics(
                ear_value=mean_ear,
                left_ear=left_ear,
                right_ear=right_ear,
                drowsiness_state=d_state,  # type: ignore[arg-type]
                drowsiness_duration_s=round(duration, 2),
                consecutive_low_frames=state.consecutive_low_frames,
                threshold_used=self.ear_threshold,
                landmarks_method=method,
            )

        state.low_start_ts = None
        state.consecutive_low_frames = 0
        return EARMetrics(
            ear_value=mean_ear,
            left_ear=left_ear,
            right_ear=right_ear,
            drowsiness_state="alert",
            drowsiness_duration_s=0.0,
            consecutive_low_frames=0,
            threshold_used=self.ear_threshold,
            landmarks_method=method,
        )


drowsiness_tracker = DrowsinessTracker()
