"""
Genuine dynamic-layer Grad-CAM explainability and bounded in-memory analysis cache
for the Health Vision subsystem.

Strict guarantees:
- Computes real PyTorch forward activations and backward gradients on the actual
  loaded checkpoint (`YOLOv8n-cls`, `YOLO11n-cls`, or `PaperGrayscaleCNN`).
- Dynamically discovers the last spatial `nn.Conv2d` layer (`H >= 2, W >= 2`);
  never hardcodes fragile layer indices and never fabricates heatmaps.
- Stores ephemeral face crops, normalized inputs, eye crops, and stage breakdowns
  strictly in memory (bounded LRU, never written to SQLite or disk) and clears
  them immediately on session reset, pause, or 24h data wipe.
"""

from __future__ import annotations

import base64
import io
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from backend.app.vision.models import PaperGrayscaleCNN, YOLOClassifierWrapper

GRADCAM_DISCLAIMER = (
    "Grad-CAM highlights image regions that most influenced the classifier's logit "
    "for the selected class. It explains model attention only and does not prove "
    "subjective psychological emotion or clinical state."
)


def _rgb_to_data_uri(rgb: np.ndarray, max_dim: Optional[int] = None) -> str:
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    if max_dim is not None and max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _apply_jet_colormap(cam_01: np.ndarray) -> np.ndarray:
    """Maps a normalized [0, 1] 2D saliency array to RGB using a clean Jet-like ramp."""
    v = np.clip(cam_01.astype(np.float32), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _discover_last_spatial_conv(net: nn.Module, sample_input: torch.Tensor) -> Tuple[Optional[str], Optional[nn.Module], Optional[Tuple[int, ...]]]:
    """
    Runs a lightweight hook pass to find the deepest `nn.Conv2d` layer whose
    output feature map still preserves spatial resolution (`H >= 2 and W >= 2`).
    """
    candidates: List[Tuple[str, nn.Module, Tuple[int, ...]]] = []
    handles = []

    def _make_hook(layer_name: str, layer_mod: nn.Module):
        def _hook(_mod, _inp, out):
            if isinstance(out, torch.Tensor) and out.ndim == 4:
                if int(out.shape[2]) >= 2 and int(out.shape[3]) >= 2:
                    candidates.append((layer_name, layer_mod, tuple(int(d) for d in out.shape)))
        return _hook

    for name, mod in net.named_modules():
        if isinstance(mod, nn.Conv2d):
            handles.append(mod.register_forward_hook(_make_hook(name, mod)))

    try:
        with torch.no_grad():
            _ = net(sample_input)
    finally:
        for h in handles:
            h.remove()

    if not candidates:
        return None, None, None
    return candidates[-1]


def _extract_logits_from_output(out: Any) -> torch.Tensor:
    if isinstance(out, (tuple, list)):
        if len(out) > 1 and isinstance(out[1], torch.Tensor):
            return out[1]
        probs = out[0]
        return torch.log(torch.clamp(probs, min=1e-7, max=1.0))
    return out


def compute_yolo_gradcam(
    wrapper: YOLOClassifierWrapper,
    face_rgb_128: np.ndarray,
    *,
    model_label: str,
    temperature: float = 1.0,
    imgsz: int = 128,
    target_class: Optional[str] = None,
    display_rgb: Optional[np.ndarray] = None,
    alpha: float = 0.45,
) -> Dict[str, Any]:
    """
    Computes genuine Grad-CAM for a loaded Ultralytics classification checkpoint
    (`YOLOv8n-cls` or `YOLO11n-cls`) directly via its PyTorch module.
    """
    t0 = time.perf_counter()
    if not wrapper.load() or wrapper._model is None:
        return {
            "available": False,
            "status": "model_not_loaded",
            "model_used": model_label,
            "message": "Classifier checkpoint is not loaded.",
            "disclaimer": GRADCAM_DISCLAIMER,
        }

    if face_rgb_128.shape[:2] != (imgsz, imgsz):
        proc_rgb = np.asarray(
            Image.fromarray(face_rgb_128).convert("RGB").resize((imgsz, imgsz), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    else:
        proc_rgb = face_rgb_128

    names_raw = getattr(wrapper._model, "names", {}) or {}
    if isinstance(names_raw, dict):
        class_names = [str(names_raw[i]) for i in sorted(names_raw.keys())]
    else:
        class_names = [str(n) for n in names_raw]

    net: nn.Module = wrapper._model.model
    net.eval()

    # Temporarily enable parameter gradients only if needed; input tensor requires grad
    tensor = (
        torch.from_numpy(proc_rgb.astype(np.float32) / 255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .clone()
        .detach()
        .requires_grad_(True)
    )

    layer_name, target_layer, fmap_shape = _discover_last_spatial_conv(net, tensor.detach())
    if target_layer is None or layer_name is None:
        return {
            "available": False,
            "status": "no_spatial_conv_layer",
            "model_used": model_label,
            "message": "Could not locate a spatial convolutional layer in the loaded model.",
            "disclaimer": GRADCAM_DISCLAIMER,
        }

    saved_activations: List[torch.Tensor] = []
    saved_gradients: List[torch.Tensor] = []

    def _fwd_hook(_mod, _inp, output):
        if isinstance(output, torch.Tensor):
            saved_activations.append(output)

    def _bwd_hook(_mod, _grad_in, grad_out):
        if grad_out and isinstance(grad_out[0], torch.Tensor):
            saved_gradients.append(grad_out[0])

    # Ensure target_layer parameters don't block autograd graph creation
    prev_grad_flags = [p.requires_grad for p in net.parameters()]
    for p in net.parameters():
        p.requires_grad_(True)

    h_fwd = target_layer.register_forward_hook(_fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(_bwd_hook)
    try:
        net.zero_grad(set_to_none=True)
        with torch.enable_grad():
            out = net(tensor)
            logits = _extract_logits_from_output(out).squeeze(0)
            scaled_logits = logits / max(0.05, float(temperature))
            probs = torch.softmax(scaled_logits, dim=-1).detach().cpu().numpy()

            pred_idx = int(np.argmax(probs))
            pred_class = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)

            if target_class and target_class in class_names:
                sel_idx = class_names.index(target_class)
                sel_class = target_class
            else:
                sel_idx = pred_idx
                sel_class = pred_class

            target_score = logits[sel_idx]
            target_score.backward()
    finally:
        h_fwd.remove()
        h_bwd.remove()
        net.zero_grad(set_to_none=True)
        for p, flag in zip(net.parameters(), prev_grad_flags):
            p.requires_grad_(flag)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if not saved_activations or not saved_gradients:
        return {
            "available": False,
            "status": "gradient_capture_failed",
            "model_used": model_label,
            "target_layer": layer_name,
            "latency_ms": latency_ms,
            "message": "Forward activations or backward gradients were empty.",
            "disclaimer": GRADCAM_DISCLAIMER,
        }

    acts = saved_activations[0].detach()[0]  # (C, H, W)
    grads = saved_gradients[0].detach()[0]  # (C, H, W)
    weights = grads.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
    cam = torch.relu((weights * acts).sum(dim=0)).cpu().numpy()

    cam_max = float(np.max(cam))
    cam_min = float(np.min(cam))
    if cam_max <= 1e-12 or (cam_max - cam_min) <= 1e-12:
        return {
            "available": False,
            "status": "flat_gradient",
            "model_used": model_label,
            "target_layer": layer_name,
            "feature_map_shape": list(fmap_shape or ()),
            "target_class": sel_class,
            "predicted_class": pred_class,
            "target_probability": round(float(probs[sel_idx]), 4),
            "available_classes": class_names,
            "latency_ms": latency_ms,
            "message": "Gradient response for this class was near zero; no fabricated heatmap was generated.",
            "disclaimer": GRADCAM_DISCLAIMER,
        }

    cam_norm = (cam - cam_min) / (cam_max - cam_min)
    base_rgb = display_rgb if display_rgb is not None else proc_rgb
    target_h, target_w = base_rgb.shape[:2]
    cam_resized = (
        np.asarray(
            Image.fromarray((cam_norm * 255.0).astype(np.uint8), mode="L").resize(
                (target_w, target_h), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        / 255.0
    )
    heatmap_rgb = _apply_jet_colormap(cam_resized)
    blend_alpha = float(np.clip(alpha, 0.1, 0.9))
    blended_rgb = (
        (1.0 - blend_alpha) * base_rgb.astype(np.float32) + blend_alpha * heatmap_rgb.astype(np.float32)
    ).astype(np.uint8)

    prob_map = {
        (class_names[i] if i < len(class_names) else str(i)): round(float(probs[i]), 4)
        for i in range(len(probs))
    }

    return {
        "available": True,
        "status": "ok",
        "model_used": model_label,
        "target_layer": layer_name,
        "feature_map_shape": list(fmap_shape or ()),
        "target_class": sel_class,
        "predicted_class": pred_class,
        "target_probability": round(float(probs[sel_idx]), 4),
        "class_probabilities": prob_map,
        "available_classes": class_names,
        "latency_ms": latency_ms,
        "heatmap_data_uri": _rgb_to_data_uri(heatmap_rgb, max_dim=256),
        "blended_data_uri": _rgb_to_data_uri(blended_rgb, max_dim=256),
        "disclaimer": GRADCAM_DISCLAIMER,
    }


def compute_grayscale_cnn_gradcam(
    weight_path,
    face_gray_48: np.ndarray,
    *,
    class_names: Tuple[str, ...],
    temperature: float = 1.0,
    target_class: Optional[str] = None,
    display_rgb: Optional[np.ndarray] = None,
    alpha: float = 0.45,
) -> Dict[str, Any]:
    """Genuine Grad-CAM fallback for `PaperGrayscaleCNN` if YOLO weights are absent."""
    t0 = time.perf_counter()
    if not weight_path.exists():
        return {
            "available": False,
            "status": "model_not_loaded",
            "model_used": "paper_grayscale_cnn",
            "message": "Grayscale CNN checkpoint not found.",
            "disclaimer": GRADCAM_DISCLAIMER,
        }
    try:
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
        labels = list(state.get("classes", class_names)) if isinstance(state, dict) else list(class_names)
        model = PaperGrayscaleCNN(num_classes=len(labels))
        model.load_state_dict(sd)
        model.eval()

        tensor = (
            torch.from_numpy(face_gray_48.astype(np.float32) / 255.0)
            .unsqueeze(0)
            .unsqueeze(0)
            .requires_grad_(True)
        )
        layer_name, target_layer, fmap_shape = _discover_last_spatial_conv(model, tensor.detach())
        if target_layer is None:
            return {"available": False, "status": "no_spatial_conv_layer", "model_used": "paper_grayscale_cnn", "disclaimer": GRADCAM_DISCLAIMER}

        acts_list: List[torch.Tensor] = []
        grads_list: List[torch.Tensor] = []
        h1 = target_layer.register_forward_hook(lambda _m, _i, o: acts_list.append(o))
        h2 = target_layer.register_full_backward_hook(lambda _m, _gi, go: grads_list.append(go[0]))
        try:
            with torch.enable_grad():
                logits = model(tensor).squeeze(0)
                probs = torch.softmax(logits / max(0.05, float(temperature)), dim=-1).detach().cpu().numpy()
                pred_idx = int(np.argmax(probs))
                pred_class = labels[pred_idx]
                sel_idx = labels.index(target_class) if (target_class and target_class in labels) else pred_idx
                sel_class = labels[sel_idx]
                logits[sel_idx].backward()
        finally:
            h1.remove()
            h2.remove()

        acts = acts_list[0].detach()[0]
        grads = grads_list[0].detach()[0]
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=0)).cpu().numpy()
        cmax, cmin = float(np.max(cam)), float(np.min(cam))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if cmax - cmin <= 1e-12:
            return {
                "available": False,
                "status": "flat_gradient",
                "model_used": "paper_grayscale_cnn",
                "target_layer": layer_name,
                "latency_ms": latency_ms,
                "disclaimer": GRADCAM_DISCLAIMER,
            }
        cam_norm = (cam - cmin) / (cmax - cmin)
        base_rgb = display_rgb if display_rgb is not None else np.stack([face_gray_48] * 3, axis=-1)
        th, tw = base_rgb.shape[:2]
        cam_resized = np.asarray(
            Image.fromarray((cam_norm * 255.0).astype(np.uint8), mode="L").resize((tw, th), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        heatmap_rgb = _apply_jet_colormap(cam_resized)
        blended_rgb = ((1.0 - alpha) * base_rgb.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)).astype(np.uint8)
        return {
            "available": True,
            "status": "ok",
            "model_used": "paper_grayscale_cnn",
            "target_layer": layer_name,
            "feature_map_shape": list(fmap_shape or ()),
            "target_class": sel_class,
            "predicted_class": pred_class,
            "target_probability": round(float(probs[sel_idx]), 4),
            "available_classes": labels,
            "latency_ms": latency_ms,
            "heatmap_data_uri": _rgb_to_data_uri(heatmap_rgb, max_dim=256),
            "blended_data_uri": _rgb_to_data_uri(blended_rgb, max_dim=256),
            "disclaimer": GRADCAM_DISCLAIMER,
        }
    except Exception as exc:
        return {
            "available": False,
            "status": "error",
            "model_used": "paper_grayscale_cnn",
            "message": str(exc),
            "disclaimer": GRADCAM_DISCLAIMER,
        }


@dataclass
class EphemeralAnalysisEntry:
    analysis_id: str
    observation_id: Optional[int]
    session_id: str
    source_type: str
    observed_at: str
    frame_seq_id: Optional[int] = None
    track_id: Optional[str] = None
    face_crop_rgb: Optional[np.ndarray] = None
    face_rgb_128: Optional[np.ndarray] = None
    face_gray_48: Optional[np.ndarray] = None
    eye_pair_crop: Optional[np.ndarray] = None
    fer_model_key: Optional[str] = None
    fer_model_label: Optional[str] = None
    fer_temperature: float = 1.0
    fer_abstention_threshold: float = 0.40
    fer_imgsz: int = 128
    fer_classes: List[str] = field(default_factory=list)
    fer_sha256: Optional[str] = None
    processing_stages: List[Dict[str, Any]] = field(default_factory=list)
    stage_timings_ms: Dict[str, float] = field(default_factory=dict)
    ear_details: Dict[str, Any] = field(default_factory=dict)
    temporal_details: Dict[str, Any] = field(default_factory=dict)
    overlay: Optional[Dict[str, Any]] = None
    observation_summary: Dict[str, Any] = field(default_factory=dict)
    gradcam_by_class: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    created_monotonic: float = field(default_factory=time.monotonic)

    def to_breakdown_dict(self, include_images: bool = True) -> Dict[str, Any]:
        artifacts: Dict[str, Optional[str]] = {
            "original_crop_data_uri": None,
            "normalized_input_data_uri": None,
            "eye_crop_data_uri": None,
        }
        if include_images:
            if self.face_crop_rgb is not None:
                artifacts["original_crop_data_uri"] = _rgb_to_data_uri(self.face_crop_rgb, max_dim=256)
            if self.face_rgb_128 is not None:
                artifacts["normalized_input_data_uri"] = _rgb_to_data_uri(self.face_rgb_128, max_dim=192)
            if self.eye_pair_crop is not None:
                artifacts["eye_crop_data_uri"] = _rgb_to_data_uri(self.eye_pair_crop, max_dim=240)

        return {
            "analysis_id": self.analysis_id,
            "observation_id": self.observation_id,
            "session_id": self.session_id,
            "source_type": self.source_type,
            "observed_at": self.observed_at,
            "frame_seq_id": self.frame_seq_id,
            "track_id": self.track_id,
            "calibration": {
                "model_key": self.fer_model_key,
                "model_label": self.fer_model_label,
                "temperature": self.fer_temperature,
                "abstention_threshold": self.fer_abstention_threshold,
                "input_size": f"{self.fer_imgsz}x{self.fer_imgsz}",
                "classes": self.fer_classes,
                "sha256": self.fer_sha256,
            },
            "processing_stages": self.processing_stages,
            "stage_timings_ms": self.stage_timings_ms,
            "ear_details": self.ear_details,
            "temporal_details": self.temporal_details,
            "overlay": self.overlay,
            "observation": self.observation_summary,
            "artifacts": artifacts,
            "cached_gradcam_classes": list(self.gradcam_by_class.keys()),
            "latest_gradcam": next(iter(self.gradcam_by_class.values()), None),
            "ephemeral_note": "Held in server RAM only for this active session; never persisted to SQLite or disk.",
        }


class VisionAnalysisCache:
    """Thread-safe bounded LRU cache for ephemeral per-analysis CV artifacts."""

    def __init__(self, max_entries: int = 16) -> None:
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, EphemeralAnalysisEntry]" = OrderedDict()

    def put(self, entry: EphemeralAnalysisEntry) -> None:
        with self._lock:
            self._entries[entry.analysis_id] = entry
            self._entries.move_to_end(entry.analysis_id)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def get(self, analysis_id: str) -> Optional[EphemeralAnalysisEntry]:
        with self._lock:
            item = self._entries.get(analysis_id)
            if item is not None:
                self._entries.move_to_end(analysis_id)
            return item

    def get_latest(self, session_id: Optional[str] = None) -> Optional[EphemeralAnalysisEntry]:
        with self._lock:
            for item in reversed(self._entries.values()):
                if session_id is None or item.session_id == session_id:
                    return item
            return None

    def list_recent(self, session_id: Optional[str] = None, limit: int = 8) -> List[Dict[str, Any]]:
        with self._lock:
            out: List[Dict[str, Any]] = []
            for item in reversed(self._entries.values()):
                if session_id is not None and item.session_id != session_id:
                    continue
                out.append(
                    {
                        "analysis_id": item.analysis_id,
                        "observation_id": item.observation_id,
                        "observed_at": item.observed_at,
                        "source_type": item.source_type,
                        "frame_seq_id": item.frame_seq_id,
                        "track_id": item.track_id,
                        "predicted_expression": item.observation_summary.get("predicted_expression"),
                        "confidence": item.observation_summary.get("confidence"),
                        "drowsiness_state": item.observation_summary.get("drowsiness_state"),
                        "total_ms": item.stage_timings_ms.get("total_ms"),
                    }
                )
                if len(out) >= limit:
                    break
            return out

    def clear_session(self, session_id: str) -> int:
        with self._lock:
            keys = [k for k, v in self._entries.items() if v.session_id == session_id]
            for k in keys:
                del self._entries[k]
            return len(keys)

    def clear_all(self) -> int:
        with self._lock:
            n = len(self._entries)
            self._entries.clear()
            return n


vision_analysis_cache = VisionAnalysisCache(max_entries=16)
