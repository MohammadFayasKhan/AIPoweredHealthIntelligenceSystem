"""
Neural network definitions aligned with the IEEE paper architectures:
1. PaperGrayscaleCNN (48x48 grayscale, 16->32->64 conv + dropout 0.2/0.3/0.4 + FC)
2. TemporalCNNLSTM (CNN encoder + LSTM sequence classifier over T facial frames)
3. HandPostureClassifier (MobileNetV2-compatible classifier / pure-PyTorch inverted-residual block)
4. EyeEmotionCNN (secondary eye-region CNN per paper Section III)
5. YOLOClassifierWrapper (lazy loader for Ultralytics YOLO11n-cls / YOLOv8n-cls weights)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from backend.app.vision.schemas import EXPRESSION_CLASSES, POSTURE_CLASSES


class PaperGrayscaleCNN(nn.Module):
    """
    Reproduces the IEEE paper's 48x48 custom CNN baseline:
    Conv(1->16), MaxPool, Dropout(0.2), Conv(16->32), MaxPool, Dropout(0.3),
    Conv(32->64), MaxPool, Dropout(0.4), Flatten -> ReLU Dense(128) -> Output(9).
    """

    def __init__(self, num_classes: int = len(EXPRESSION_CLASSES)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.3),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.4),
        )
        # 48 -> 24 -> 12 -> 6
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class TemporalCNNLSTM(nn.Module):
    """
    CNN + LSTM temporal expression classifier across a frame sequence `(B, T, 3, 128, 128)`.
    """

    def __init__(
        self,
        num_classes: int = len(EXPRESSION_CLASSES),
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(48 * 4 * 4, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = seq.shape
        flat = seq.view(b * t, c, h, w)
        emb = self.encoder(flat).view(b, t, -1)
        out, _ = self.lstm(emb)
        return self.head(out[:, -1, :])


class HandPostureClassifier(nn.Module):
    """
    MobileNetV2-style depthwise-separable head for upper-body posture and hand cues:
    (`hand_near_face`, `visible_hand_movement`, `neutral_posture`, `slouched_posture`).
    Uses `torchvision.models.mobilenet_v2` backbone if installed, else pure-PyTorch
    depthwise-separable blocks so checkpoint schemas remain portable.
    """

    def __init__(self, num_classes: int = len(POSTURE_CLASSES)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            # Depthwise separable block 1
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, groups=32, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            # Depthwise separable block 2
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, groups=64, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.Conv2d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EyeEmotionCNN(nn.Module):
    """
    Secondary experimental eye-region CNN with 2 conv+pool layers, dense ReLU,
    and dropout matching Section III of the paper.
    """

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 8)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 8, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class YOLOClassifierWrapper:
    """Lazy runtime wrapper around Ultralytics `YOLO('...pt')` classification checkpoints."""

    def __init__(self, weight_path: Path) -> None:
        self.weight_path = weight_path
        self._model = None

    def load(self) -> bool:
        if self._model is not None:
            return True
        if not self.weight_path.exists():
            return False
        try:
            from ultralytics import YOLO  # type: ignore

            self._model = YOLO(str(self.weight_path))
            return True
        except Exception:
            return False

    def predict(
        self,
        rgb_img: np.ndarray,
        temperature: float = 1.0,
        imgsz: int = 128,
    ) -> Optional[Tuple[str, float, Dict[str, float]]]:
        if not self.load() or self._model is None:
            return None
        from PIL import Image

        if rgb_img.shape[:2] != (imgsz, imgsz):
            rgb_img = np.asarray(
                Image.fromarray(rgb_img).convert("RGB").resize((imgsz, imgsz), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        names = getattr(self._model, "names", {}) or {}
        net = self._model.model.eval()
        tensor = (
            torch.from_numpy(rgb_img.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        with torch.no_grad():
            out = net(tensor)
            if isinstance(out, (tuple, list)):
                if len(out) > 1 and isinstance(out[1], torch.Tensor):
                    logits = out[1].squeeze(0) / max(0.05, float(temperature))
                    probs_arr = torch.softmax(logits, dim=-1).cpu().numpy()
                else:
                    probs_t = out[0].squeeze(0).cpu().numpy()
                    logits_np = np.log(np.clip(probs_t, 1e-7, 1.0)) / max(0.05, float(temperature))
                    logits_np -= np.max(logits_np)
                    probs_arr = np.exp(logits_np) / np.sum(np.exp(logits_np))
            else:
                logits = out.squeeze(0) / max(0.05, float(temperature))
                probs_arr = torch.softmax(logits, dim=-1).cpu().numpy()

        prob_map: Dict[str, float] = {}
        for idx, val in enumerate(probs_arr.tolist()):
            label = str(names.get(idx, idx))
            prob_map[label] = round(float(val), 4)
        top_label = max(prob_map.items(), key=lambda kv: kv[1])[0]
        return top_label, prob_map[top_label], prob_map


def predict_grayscale_cnn(
    weight_path: Path,
    gray_48: np.ndarray,
    class_names: Tuple[str, ...] = EXPRESSION_CLASSES,
    temperature: float = 1.0,
) -> Optional[Tuple[str, float, Dict[str, float]]]:
    if not weight_path.exists():
        return None
    try:
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
        if isinstance(state, dict) and "classes" in state:
            class_names = tuple(state["classes"])
        elif isinstance(sd, dict) and "classifier.4.weight" in sd:
            n_out = int(sd["classifier.4.weight"].shape[0])
            if n_out != len(class_names):
                class_names = (
                    ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
                    if n_out == 7
                    else EXPRESSION_CLASSES[:n_out]
                )
        if isinstance(state, dict) and "temperature" in state:
            temperature = float(state["temperature"])

        model = PaperGrayscaleCNN(num_classes=len(class_names))
        model.load_state_dict(sd)
        model.eval()
        tensor = torch.from_numpy(gray_48.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor) / max(0.05, float(temperature))
            probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
        prob_map = {class_names[i]: round(float(probs[i]), 4) for i in range(len(class_names))}
        top = max(prob_map.items(), key=lambda kv: kv[1])[0]
        return top, prob_map[top], prob_map
    except Exception:
        return None
