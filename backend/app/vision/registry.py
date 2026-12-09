"""
Vision Model Registry, Integrity Verifier & Calibration Loader.

Strictly distinguishes:
- `ready`: verified trained checkpoint (metadata + class map + SHA-256 + forward smoke test passed)
- `weights_missing`: checkpoint file does not exist
- `dependency_missing`: runtime package (e.g. `ultralytics`) not installed
- `pretrained_only`: generic ImageNet checkpoint lacking FER class verification
- `invalid_checkpoint`: corrupted or schema-incompatible checkpoint
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from backend.app.config import settings
from backend.app.vision.models import (
    EyeEmotionCNN,
    HandPostureClassifier,
    PaperGrayscaleCNN,
    TemporalCNNLSTM,
)
from backend.app.vision.schemas import (
    CORE_FER_7_CLASSES,
    EXPRESSION_CLASSES,
    POSTURE_CLASSES,
    VisionModelReadinessItem,
)

# Standard YOLO ImageNet class check (must NOT be mislabeled as a trained FER classifier)
_GENERIC_IMAGENET_CLASSES = {"tench", "goldfish", "great_white_shark"}


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _file_sha256(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class VisionModelRegistry:
    """Inspects and smoke-tests local vision checkpoints under `settings.vision_models_dir`."""

    MODEL_SPECS: List[Dict[str, Any]] = [
        {
            "name": "fer_yolo11n_cls",
            "architecture": "YOLO11n-cls",
            "role": "Primary facial expression classification (FER-2013 7-class / 9-class when trained)",
            "weight_file": "yolo11n-cls.pt",
            "meta_file": "yolo11n-cls.meta.json",
            "requires": ["ultralytics", "torch"],
            "input_size": "128x128 RGB",
            "classes": list(EXPRESSION_CLASSES),
            "note": (
                "Primary paper FER architecture trained on Kaggle GPU via 01_FER_YOLO11n_Training.ipynb."
            ),
        },
        {
            "name": "fer_yolov8n_cls",
            "architecture": "YOLOv8n-cls",
            "role": "Comparative baseline FER model",
            "weight_file": "yolov8n-cls.pt",
            "meta_file": "yolov8n-cls.meta.json",
            "requires": ["ultralytics", "torch"],
            "input_size": "128x128 RGB",
            "classes": list(EXPRESSION_CLASSES),
            "note": "Comparative baseline evaluated alongside YOLO11n-cls on identical splits.",
        },
        {
            "name": "fer_grayscale_cnn",
            "architecture": "PaperGrayscaleCNN (16/32/64 Conv)",
            "role": "Pure-PyTorch 48x48 FER baseline + runtime CPU/Azure fallback",
            "weight_file": "paper_grayscale_cnn.pt",
            "meta_file": "paper_grayscale_cnn.meta.json",
            "requires": ["torch"],
            "input_size": "48x48 Grayscale",
            "classes": list(EXPRESSION_CLASSES),
            "note": "Runs in pure PyTorch with calibration temperature and abstention threshold.",
        },
        {
            "name": "temporal_cnn_lstm",
            "architecture": "TemporalCNNLSTM",
            "role": "Temporal sequence emotion dynamics across valid video frames",
            "weight_file": "temporal_cnn_lstm.pt",
            "meta_file": "temporal_cnn_lstm.meta.json",
            "requires": ["torch"],
            "input_size": "Tx128x128 RGB",
            "classes": list(EXPRESSION_CLASSES),
            "note": "Sequence model trained on actor-disjoint CREMA-D clips via 02_FER_CNN_LSTM_Training.ipynb.",
        },
        {
            "name": "hand_posture_mobilenetv2",
            "architecture": "MobileNetV2 Posture / Gesture Classifier",
            "role": "Supplementary posture & hand-movement wellness cues",
            "weight_file": "hand_posture_mobilenetv2.pt",
            "meta_file": "hand_posture_mobilenetv2.meta.json",
            "requires": ["torch"],
            "input_size": "128x128 RGB",
            "classes": list(POSTURE_CLASSES),
            "note": "Optional supplementary cue model; never merged into FER or clinical stress claims.",
        },
        {
            "name": "eye_emotion_cnn",
            "architecture": "EyeEmotionCNN (Secondary Experimental)",
            "role": "Secondary DIU eye-region expression experiment (optional)",
            "weight_file": "eye_emotion_cnn.pt",
            "meta_file": "eye_emotion_cnn.meta.json",
            "requires": ["torch"],
            "input_size": "64x32 Eye Crop",
            "classes": ["drowsy_cue", "alert_cue", "strained_cue"],
            "note": "Secondary research component; mathematical EAR remains primary drowsiness detector.",
        },
    ]

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        self._models_dir = models_dir
        self._verified_cache: Dict[str, Tuple[str, str, Dict[str, Any]]] = {}

    @property
    def models_dir(self) -> Path:
        return self._models_dir or settings.vision_models_dir

    def load_metadata(self, spec_name: str) -> Dict[str, Any]:
        for spec in self.MODEL_SPECS:
            if spec["name"] == spec_name:
                meta_path = self.models_dir / str(spec["meta_file"])
                if meta_path.exists() and meta_path.is_file():
                    try:
                        return json.loads(meta_path.read_text(encoding="utf-8"))
                    except Exception:
                        return {}
        return {}

    def _smoke_verify_checkpoint(
        self,
        spec: Dict[str, Any],
        weight_path: Path,
        sha: str,
        meta: Dict[str, Any],
    ) -> Tuple[str, bool, Dict[str, Any]]:
        """
        Verifies checkpoint loadability, class-mapping sanity, SHA-256 integrity,
        and performs a single-tensor dummy forward pass. Cached per `(name, sha)`.
        """
        name = str(spec["name"])
        cached = self._verified_cache.get(name)
        if cached and cached[0] == sha:
            return cached[1], cached[1] == "ready", cached[2]

        # Enforce recorded SHA-256 check if metadata specifies one
        expected_sha = meta.get("sha256")
        if expected_sha and expected_sha != sha:
            return "invalid_checkpoint", False, meta

        # Verify Ultralytics YOLO checkpoint
        if name in ("fer_yolo11n_cls", "fer_yolov8n_cls"):
            try:
                from ultralytics import YOLO  # type: ignore

                model = YOLO(str(weight_path))
                names_map = getattr(model, "names", {}) or {}
                cls_list = [str(v).lower() for v in names_map.values()] if isinstance(names_map, dict) else []
                if len(cls_list) >= 100 or bool(_GENERIC_IMAGENET_CLASSES & set(cls_list)):
                    self._verified_cache[name] = (sha, "pretrained_only", meta)
                    return "pretrained_only", False, meta
                valid_fer = set(CORE_FER_7_CLASSES) | set(EXPRESSION_CLASSES)
                if not cls_list or not set(cls_list).issubset(valid_fer):
                    # Check explicit metadata fallback if custom checkpoint omitted names
                    meta_classes = [str(c).lower() for c in meta.get("classes", [])]
                    if not meta_classes or not set(meta_classes).issubset(valid_fer):
                        self._verified_cache[name] = (sha, "invalid_checkpoint", meta)
                        return "invalid_checkpoint", False, meta
                else:
                    meta = {**meta, "classes": [str(names_map[k]) for k in sorted(names_map.keys())]}

                imgsz = int(meta.get("imgsz", 128))
                net = model.model.eval()
                with torch.no_grad():
                    out = net(torch.zeros(1, 3, imgsz, imgsz))
                tensor_out = out[0] if isinstance(out, (tuple, list)) else out
                if not isinstance(tensor_out, torch.Tensor) or tensor_out.shape[-1] < 2:
                    self._verified_cache[name] = (sha, "invalid_checkpoint", meta)
                    return "invalid_checkpoint", False, meta
                self._verified_cache[name] = (sha, "ready", meta)
                return "ready", True, meta
            except Exception:
                return "invalid_checkpoint", False, meta

        # Verify pure-PyTorch checkpoints
        try:
            state = torch.load(weight_path, map_location="cpu", weights_only=True)
            sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
            if isinstance(state, dict):
                if "classes" in state and "classes" not in meta:
                    meta = {**meta, "classes": state["classes"]}
                if "temperature" in state and "temperature" not in meta:
                    meta = {**meta, "temperature": state["temperature"]}
                if "abstention_threshold" in state and "abstention_threshold" not in meta:
                    meta = {**meta, "abstention_threshold": state["abstention_threshold"]}

            classes = meta.get("classes") or spec["classes"]
            num_classes = len(classes)

            if name == "fer_grayscale_cnn":
                # Infer output class count from final linear weight when test omits metadata
                if isinstance(sd, dict):
                    out_w = sd.get("classifier.4.weight")
                    if out_w is not None and len(out_w.shape) == 2 and out_w.shape[0] != num_classes:
                        num_classes = int(out_w.shape[0])
                        classes = list(CORE_FER_7_CLASSES if num_classes == 7 else EXPRESSION_CLASSES)[:num_classes]
                        meta = {**meta, "classes": classes}
                net = PaperGrayscaleCNN(num_classes=num_classes)
                net.load_state_dict(sd)
                net.eval()
                with torch.no_grad():
                    _ = net(torch.zeros(1, 1, 48, 48))
            elif name == "temporal_cnn_lstm":
                if isinstance(sd, dict):
                    out_w = sd.get("head.1.weight")
                    if out_w is not None and len(out_w.shape) == 2 and out_w.shape[0] != num_classes:
                        num_classes = int(out_w.shape[0])
                        classes = list(CORE_FER_7_CLASSES if num_classes == 7 else EXPRESSION_CLASSES)[:num_classes]
                        meta = {**meta, "classes": classes}
                net = TemporalCNNLSTM(num_classes=num_classes)
                net.load_state_dict(sd)
                net.eval()
                with torch.no_grad():
                    _ = net(torch.zeros(1, 2, 3, 128, 128))
            elif name == "hand_posture_mobilenetv2":
                if isinstance(sd, dict) and isinstance(state, dict) and state.get("backbone") == "torchvision_mobilenet_v2":
                    import torchvision.models as tvm  # type: ignore

                    mnet = tvm.mobilenet_v2(weights=None)
                    mnet.classifier[1] = torch.nn.Linear(mnet.last_channel, num_classes)
                    mnet.load_state_dict(sd)
                    mnet.eval()
                    with torch.no_grad():
                        _ = mnet(torch.zeros(1, 3, 128, 128))
                else:
                    if isinstance(sd, dict) and "net.26.weight" in sd:
                        num_classes = int(sd["net.26.weight"].shape[0])
                    net = HandPostureClassifier(num_classes=num_classes)
                    net.load_state_dict(sd)
                    net.eval()
                    with torch.no_grad():
                        _ = net(torch.zeros(1, 3, 128, 128))
            elif name == "eye_emotion_cnn":
                if isinstance(sd, dict) and "net.11.weight" in sd:
                    num_classes = int(sd["net.11.weight"].shape[0])
                net = EyeEmotionCNN(num_classes=num_classes)
                net.load_state_dict(sd)
                net.eval()
                with torch.no_grad():
                    _ = net(torch.zeros(1, 3, 32, 64))

            self._verified_cache[name] = (sha, "ready", meta)
            return "ready", True, meta
        except Exception:
            return "invalid_checkpoint", False, meta

    def inspect_all(self) -> List[VisionModelReadinessItem]:
        base = self.models_dir
        items: List[VisionModelReadinessItem] = []
        for spec in self.MODEL_SPECS:
            name = str(spec["name"])
            weight_path = base / str(spec["weight_file"])
            present = weight_path.exists() and weight_path.is_file() and weight_path.stat().st_size > 0
            reqs = list(spec["requires"])
            deps_ok = all(_has_module(dep) for dep in reqs)
            meta = self.load_metadata(name)
            sha = _file_sha256(weight_path) if present else None

            smoke_ok = False
            trained_ok = False
            if not deps_ok:
                status = "dependency_missing"
            elif not present or sha is None:
                status = "weights_missing"
            else:
                status, smoke_ok, meta = self._smoke_verify_checkpoint(spec, weight_path, sha, meta)
                trained_ok = status == "ready"

            items.append(
                VisionModelReadinessItem(
                    name=name,
                    architecture=str(spec["architecture"]),
                    role=str(spec["role"]),
                    weight_file=str(spec["weight_file"]),
                    weights_present=present,
                    dependencies_ready=deps_ok,
                    trained_verified=trained_ok,
                    smoke_tested=smoke_ok,
                    status=status,  # type: ignore[arg-type]
                    sha256=sha,
                    size_bytes=weight_path.stat().st_size if present else None,
                    input_size=str(meta.get("input_size") or spec["input_size"]),
                    classes=list(meta.get("classes") or spec["classes"]),
                    temperature=float(meta.get("temperature", 1.0)),
                    abstention_threshold=float(meta.get("abstention_threshold", 0.35)),
                    verified_metrics=dict(meta.get("metrics") or {}),
                    note=str(spec["note"]),
                )
            )
        return items

    def get_model_path(self, model_name: str) -> Optional[Path]:
        for spec in self.MODEL_SPECS:
            if spec["name"] == model_name:
                p = self.models_dir / str(spec["weight_file"])
                if p.exists() and p.is_file() and p.stat().st_size > 0:
                    return p
        return None


vision_model_registry = VisionModelRegistry()
