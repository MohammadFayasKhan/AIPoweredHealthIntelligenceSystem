#!/usr/bin/env python3
"""
Independent Evaluation & Calibration Audit Script for Health Vision Models.

Evaluates locally verified checkpoints (`yolo11n-cls.pt`, `yolov8n-cls.pt`,
`paper_grayscale_cnn.pt`) on the held-out test split and computes:
- Top-1 accuracy & Balanced accuracy
- Macro Precision, Macro Recall, Macro F1
- Per-class precision/recall/F1 & confusion matrix
- One-vs-Rest ROC-AUC
- Expected Calibration Error (ECE) & confidence stats
Never fabricates results or copies reference-paper metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.vision.models import YOLOClassifierWrapper, predict_grayscale_cnn  # noqa: E402
from backend.app.vision.registry import vision_model_registry  # noqa: E402


def compute_ece(confs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(confs)) * abs(np.mean(correct[mask]) - np.mean(confs[mask]))
    return round(float(ece), 4)


def _compute_full_metrics(
    y_true: List[str],
    y_pred: List[str],
    confs: List[float],
    prob_matrix: np.ndarray,
    classes: List[str],
) -> Dict[str, Any]:
    correct = np.array([1.0 if a == b else 0.0 for a, b in zip(y_true, y_pred)])
    conf_arr = np.asarray(confs, dtype=np.float64)
    metrics: Dict[str, Any] = {
        "status": "evaluated",
        "samples": len(y_true),
        "classes": classes,
        "top1_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "ece": compute_ece(conf_arr, correct),
        "mean_confidence": round(float(np.mean(conf_arr)), 4) if len(conf_arr) else 0.0,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "per_class": classification_report(
            y_true, y_pred, labels=classes, output_dict=True, zero_division=0
        ),
    }
    try:
        y_idx = np.array([classes.index(lbl) for lbl in y_true])
        if len(set(y_true)) > 1 and prob_matrix.shape[1] == len(classes):
            metrics["roc_auc_ovr"] = round(
                float(roc_auc_score(y_idx, prob_matrix, multi_class="ovr")), 4
            )
    except Exception:
        metrics["roc_auc_ovr"] = None
    return metrics


def evaluate(test_dir: Path) -> Dict[str, Any]:
    readiness = vision_model_registry.inspect_all()
    readiness_map = {r.name: r for r in readiness}
    report: Dict[str, Any] = {
        "registry": [r.model_dump() for r in readiness],
        "evaluations": {},
    }

    samples: List[tuple[Path, str]] = []
    detected_classes = sorted([d.name for d in test_dir.iterdir() if d.is_dir()]) if test_dir.exists() else []
    for cls in detected_classes:
        for p in sorted((test_dir / cls).glob("*")):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                samples.append((p, cls))

    if not samples:
        report["status"] = "no_test_samples_present"
        return report

    y_true = [lbl for _, lbl in samples]
    evals: Dict[str, Any] = {}

    for model_name in ("fer_yolo11n_cls", "fer_yolov8n_cls"):
        item = readiness_map.get(model_name)
        ckpt = vision_model_registry.get_model_path(model_name)
        if ckpt is None or item is None or item.status != "ready":
            evals[model_name] = {"status": item.status if item else "weights_missing"}
            continue
        classes = item.classes
        imgsz = int(str(item.input_size).split("x")[0]) if "x" in item.input_size else 128
        wrapper = YOLOClassifierWrapper(ckpt)
        y_pred, confs, p_rows = [], [], []
        for p, _ in samples:
            with Image.open(p) as im:
                rgb = np.asarray(im.convert("RGB").resize((imgsz, imgsz)), dtype=np.uint8)
            res = wrapper.predict(rgb, temperature=item.temperature, imgsz=imgsz)
            if res:
                y_pred.append(res[0])
                confs.append(res[1])
                p_rows.append([res[2].get(c, 0.0) for c in classes])
            else:
                y_pred.append("unknown")
                confs.append(0.0)
                p_rows.append([0.0] * len(classes))
        evals[model_name] = _compute_full_metrics(y_true, y_pred, confs, np.array(p_rows), classes)

    item_cnn = readiness_map.get("fer_grayscale_cnn")
    cnn_ckpt = vision_model_registry.get_model_path("fer_grayscale_cnn")
    if cnn_ckpt is not None and item_cnn is not None and item_cnn.status == "ready":
        classes = item_cnn.classes
        y_pred, confs, p_rows = [], [], []
        for p, _ in samples:
            with Image.open(p) as im:
                g48 = np.asarray(im.convert("L").resize((48, 48)), dtype=np.uint8)
            res = predict_grayscale_cnn(
                cnn_ckpt, g48, class_names=tuple(classes), temperature=item_cnn.temperature
            )
            if res:
                y_pred.append(res[0])
                confs.append(res[1])
                p_rows.append([res[2].get(c, 0.0) for c in classes])
            else:
                y_pred.append("unknown")
                confs.append(0.0)
                p_rows.append([0.0] * len(classes))
        evals["fer_grayscale_cnn"] = _compute_full_metrics(y_true, y_pred, confs, np.array(p_rows), classes)
    else:
        evals["fer_grayscale_cnn"] = {"status": item_cnn.status if item_cnn else "weights_missing"}

    report["evaluations"] = evals
    report["status"] = "completed"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate local Health Vision models honestly")
    parser.add_argument("--test-dir", type=Path, default=Path("data/vision/datasets/prepared/res_128/test"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.test_dir), indent=2))


if __name__ == "__main__":
    main()
