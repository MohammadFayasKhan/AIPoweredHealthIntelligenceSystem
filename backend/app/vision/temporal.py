"""
Bounded temporal emotion sequence buffer and CNN+LSTM inference coordinator.

Enforces quality gating (drops blurred, invalid, or no-face frames), resets
sequences across subject absence or timestamp gaps, and uses trained
TemporalCNNLSTM checkpoints when available (never faking LSTM outputs).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import numpy as np
import torch

from backend.app.vision.models import TemporalCNNLSTM
from backend.app.vision.registry import vision_model_registry
from backend.app.vision.schemas import EXPRESSION_CLASSES


@dataclass
class TemporalFrameSample:
    timestamp_s: float
    face_rgb_128: np.ndarray
    expression_probs: Dict[str, float]


@dataclass
class TemporalPrediction:
    window_size: int
    model_used: str
    temporal_expression: Optional[str]
    temporal_confidence: Optional[float]


class TemporalSequenceAnalyzer:
    """Maintains quality-filtered bounded frame windows per session."""

    def __init__(self, max_window: int = 16, min_frames: int = 4, gap_reset_s: float = 8.0) -> None:
        self.max_window = max_window
        self.min_frames = min_frames
        self.gap_reset_s = gap_reset_s
        self._buffers: Dict[str, Deque[TemporalFrameSample]] = {}
        self._lstm_model: Optional[TemporalCNNLSTM] = None
        self._lstm_classes: Tuple[str, ...] = EXPRESSION_CLASSES
        self._lstm_temperature: float = 1.0

    def reset_session(self, session_id: str) -> None:
        self._buffers.pop(session_id, None)

    def _load_lstm(self) -> Optional[TemporalCNNLSTM]:
        if self._lstm_model is not None:
            return self._lstm_model
        ckpt = vision_model_registry.get_model_path("temporal_cnn_lstm")
        if ckpt is None:
            return None
        try:
            meta = vision_model_registry.load_metadata("temporal_cnn_lstm")
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
            classes = (
                tuple(meta.get("classes"))
                if meta.get("classes")
                else tuple(state.get("classes"))
                if isinstance(state, dict) and state.get("classes")
                else EXPRESSION_CLASSES
            )
            if isinstance(sd, dict) and "head.1.weight" in sd:
                n_out = int(sd["head.1.weight"].shape[0])
                if n_out != len(classes):
                    classes = EXPRESSION_CLASSES[:n_out]
            model = TemporalCNNLSTM(num_classes=len(classes))
            model.load_state_dict(sd)
            model.eval()
            self._lstm_model = model
            self._lstm_classes = classes
            self._lstm_temperature = float(
                meta.get("temperature") or (state.get("temperature") if isinstance(state, dict) else 1.0) or 1.0
            )
            return self._lstm_model
        except Exception:
            return None

    def push_and_predict(
        self,
        session_id: str,
        timestamp_s: float,
        face_detected: bool,
        quality_valid: bool,
        face_rgb_128: Optional[np.ndarray],
        frame_probs: Dict[str, float],
    ) -> TemporalPrediction:
        buf = self._buffers.setdefault(session_id, deque(maxlen=self.max_window))

        if not face_detected or not quality_valid or face_rgb_128 is None:
            # Exclude low-quality / no-face frames; reset if missing too long
            if buf and (timestamp_s - buf[-1].timestamp_s) > self.gap_reset_s:
                buf.clear()
            return TemporalPrediction(
                window_size=len(buf),
                model_used="excluded_invalid_frame",
                temporal_expression=None,
                temporal_confidence=None,
            )

        if buf and (timestamp_s - buf[-1].timestamp_s) > self.gap_reset_s:
            buf.clear()

        buf.append(
            TemporalFrameSample(
                timestamp_s=timestamp_s,
                face_rgb_128=face_rgb_128,
                expression_probs=frame_probs,
            )
        )

        if len(buf) < self.min_frames:
            return TemporalPrediction(
                window_size=len(buf),
                model_used="buffering_min_frames",
                temporal_expression=None,
                temporal_confidence=None,
            )

        lstm = self._load_lstm()
        if lstm is not None:
            arr = np.stack([item.face_rgb_128.astype(np.float32) / 255.0 for item in buf], axis=0)
            arr = np.transpose(arr, (0, 3, 1, 2))  # (T, C, H, W)
            tensor = torch.from_numpy(arr).unsqueeze(0)
            with torch.no_grad():
                logits = lstm(tensor) / max(0.05, float(self._lstm_temperature))
                probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
            idx = int(np.argmax(probs))
            return TemporalPrediction(
                window_size=len(buf),
                model_used="temporal_cnn_lstm",
                temporal_expression=self._lstm_classes[idx],
                temporal_confidence=round(float(probs[idx]), 4),
            )

        # If TemporalCNNLSTM weights are missing, aggregate real valid frame probabilities if present
        non_empty = [s.expression_probs for s in buf if s.expression_probs]
        if non_empty:
            agg: Dict[str, float] = {}
            for cls in EXPRESSION_CLASSES:
                vals = [p.get(cls, 0.0) for p in non_empty]
                agg[cls] = sum(vals) / len(non_empty)
            top = max(agg.items(), key=lambda kv: kv[1])
            return TemporalPrediction(
                window_size=len(buf),
                model_used="temporal_probability_window",
                temporal_expression=top[0],
                temporal_confidence=round(float(top[1]), 4),
            )

        return TemporalPrediction(
            window_size=len(buf),
            model_used="temporal_weights_missing",
            temporal_expression=None,
            temporal_confidence=None,
        )


temporal_analyzer = TemporalSequenceAnalyzer()
