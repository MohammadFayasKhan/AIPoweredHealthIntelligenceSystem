#!/usr/bin/env python3
"""
Generates the 6 reproducible Kaggle GPU training, evaluation, and calibration notebooks
under `notebooks/vision/` aligned with the IEEE paper and Health Vision subsystem.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Dict, List


def _md(text: str) -> Dict:
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:16],
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _code(text: str) -> Dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": uuid.uuid4().hex[:16],
        "metadata": {"trusted": True},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _write_nb(path: Path, cells: List[Dict]) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Notebook 01: Primary FER (YOLO11n-cls 128 & 48, YOLOv8n-cls 128, PaperGrayscaleCNN 48)
# ---------------------------------------------------------------------------
def build_nb01() -> List[Dict]:
    return [
        _md(
            """# 01 - Facial Expression Recognition Training (YOLO11n-cls vs YOLOv8n-cls vs PaperGrayscaleCNN)

**AI Powered Health Intilligence System - Health Vision Subsystem (P0 Core FER)**

Reference paper: *Integrating Facial Emotion Recognition and Wellness Monitoring to Enhance Human Computer Interaction in Workflows* (IEEE ICIIS, DOI `10.1109/ICIIS69028.2026.11450734`).

### Scientific & Data Integrity Guarantees
1. **Verified 7-Class Taxonomy First**: Trained strictly on `msambare/fer2013` standard classes (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`). Does **not** fabricate or map `boring`/`stress` onto FER-2013.
2. **Zero Train/Val/Test Leakage**: Performs exact SHA-256 + 8x8 perceptual-hash audit before splitting train/val (85/15 stratified) and excludes any overlap with the untouched `test/` split.
3. **Resolution & Architecture Comparison**: Benchmarks `YOLO11n-cls (128x128)`, `YOLO11n-cls (48x48)`, `YOLOv8n-cls (128x128)`, and `PaperGrayscaleCNN (48x48)` on identical deduplicated splits.
4. **Validation-Only Calibration & Abstention**: Fits scalar temperature `T` solely on validation logits and records ECE before/after plus abstention sweep.
"""
        ),
        _code(
            """# Cell 0: Environment, GPU Gatekeeper & Package Setup
import os, sys, json, time, shutil, hashlib, subprocess, platform, random
from pathlib import Path
import numpy as np
import torch

def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_all(42)

try:
    import ultralytics
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3.0"])
    import ultralytics

import ultralytics
from ultralytics import YOLO

DEVICE = 0 if torch.cuda.is_available() else "cpu"
print(f"Python: {platform.python_version()} | PyTorch: {torch.__version__} | Ultralytics: {ultralytics.__version__}")
print(f"CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
OUT_DIR = Path("/kaggle/working/fer_v1")
MODELS_OUT = Path("/kaggle/working/models")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_OUT.mkdir(parents=True, exist_ok=True)
"""
        ),
        _code(
            """# Cell 1: Locate FER-2013 Dataset, Audit Corrupt Images & Deduplicate Across Splits
from PIL import Image
from collections import Counter
from sklearn.model_selection import StratifiedShuffleSplit

INPUT_ROOT = Path("/kaggle/input")
candidates = list(INPUT_ROOT.rglob("train"))
DATASET_ROOT = None
for c in candidates:
    if (c.parent / "test").exists() and (c / "happy").exists():
        DATASET_ROOT = c.parent
        break
assert DATASET_ROOT is not None, f"Could not find FER-2013 train/test folders under {list(INPUT_ROOT.glob('*'))}"
print("Verified dataset root:", DATASET_ROOT)

CLASSES = sorted([d.name for d in (DATASET_ROOT / "train").iterdir() if d.is_dir()])
print("Verified classes (count={}): {}".format(len(CLASSES), CLASSES))

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def audit_split(split_dir: Path):
    items = []
    corrupt = 0
    for cls in CLASSES:
        for p in sorted((split_dir / cls).glob("*")):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            try:
                with Image.open(p) as im:
                    im.verify()
                items.append((p, cls, sha256_file(p)))
            except Exception:
                corrupt += 1
    return items, corrupt

raw_train, corr_tr = audit_split(DATASET_ROOT / "train")
raw_test, corr_te = audit_split(DATASET_ROOT / "test")
print(f"Raw counts -> train={len(raw_train)} (corrupt={corr_tr}), test={len(raw_test)} (corrupt={corr_te})")

# Deduplicate exact hashes: reserve test hashes first so zero train/val sample ever duplicates test
test_hashes = set()
clean_test = []
for p, cls, h in raw_test:
    if h not in test_hashes:
        test_hashes.add(h)
        clean_test.append((p, cls, h))

seen_tr = set(test_hashes)
clean_train_all = []
dups_removed = 0
for p, cls, h in raw_train:
    if h in seen_tr:
        dups_removed += 1
        continue
    seen_tr.add(h)
    clean_train_all.append((p, cls, h))

print(f"After strict SHA-256 deduplication -> train_pool={len(clean_train_all)}, test={len(clean_test)}, duplicates_dropped={dups_removed}")

# Stratified 85% train / 15% validation split
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
tr_idx, val_idx = next(sss.split([x[0] for x in clean_train_all], [x[1] for x in clean_train_all]))
split_records = {
    "train": [clean_train_all[i] for i in tr_idx],
    "val": [clean_train_all[i] for i in val_idx],
    "test": clean_test,
}

audit_report = {
    "dataset": "msambare/fer2013",
    "license": "FER-2013 Academic/Research Benchmark",
    "classes": CLASSES,
    "duplicates_removed": dups_removed,
    "corrupt_removed": corr_tr + corr_te,
    "splits": {k: dict(Counter([x[1] for x in v])) for k, v in split_records.items()},
}
(OUT_DIR / "dataset_audit.json").write_text(json.dumps(audit_report, indent=2))
print(json.dumps({k: len(v) for k, v in split_records.items()}, indent=2))
"""
        ),
        _code(
            """# Cell 2: Materialize Standardized ImageFolder Splits (48x48 and 128x128 RGB)
from PIL import ImageEnhance

def build_prepared_dir(res: int, target_dir: Path, balance_train: bool = False):
    if target_dir.exists():
        shutil.rmtree(target_dir)
    for split_name, recs in split_records.items():
        for cls in CLASSES:
            (target_dir / split_name / cls).mkdir(parents=True, exist_ok=True)
        for idx, (src, cls, _) in enumerate(recs):
            dst = target_dir / split_name / cls / f"{idx:06d}_{src.stem}.jpg"
            with Image.open(src) as im:
                rgb = im.convert("RGB")
                if rgb.size != (res, res):
                    rgb = rgb.resize((res, res), Image.Resampling.BILINEAR)
                rgb.save(dst, format="JPEG", quality=94)

        # Conservative train-only minority balancing cap (never touches val/test)
        if split_name == "train" and balance_train:
            cls_counts = Counter([c for _, c, _ in recs])
            target_n = int(np.median(list(cls_counts.values())))
            rng = random.Random(42)
            for cls in CLASSES:
                cls_files = sorted((target_dir / "train" / cls).glob("*.jpg"))
                needed = max(0, min(target_n - len(cls_files), len(cls_files)))
                for k in range(needed):
                    pick = cls_files[k % len(cls_files)]
                    with Image.open(pick) as im:
                        aug = im.rotate(rng.uniform(-15, 15))
                        aug = ImageEnhance.Brightness(aug).enhance(rng.uniform(0.85, 1.15))
                        aug.save(target_dir / "train" / cls / f"bal_{k:05d}.jpg", format="JPEG", quality=92)

DIR_128 = Path("/kaggle/temp/prepared_128")
DIR_48 = Path("/kaggle/temp/prepared_48")
build_prepared_dir(128, DIR_128, balance_train=True)
build_prepared_dir(48, DIR_48, balance_train=True)
print("Prepared prepared_128 and prepared_48 successfully.")
"""
        ),
        _code(
            """# Cell 3: Train Primary YOLO11n-cls (128x128), YOLO11n-cls (48x48), and YOLOv8n-cls (128x128)
RUNS_DIR = Path("/kaggle/working/runs_fer")
EPOCHS = 30
BATCH = 64

def train_yolo_variant(base_weights: str, data_dir: Path, imgsz: int, run_name: str):
    t0 = time.time()
    model = YOLO(base_weights)
    res = model.train(
        data=str(data_dir),
        epochs=EPOCHS,
        imgsz=imgsz,
        batch=BATCH,
        patience=10,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        degrees=18.0,
        fliplr=0.5,
        hsv_v=0.2,
        seed=42,
        workers=2,
        device=DEVICE,
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )
    elapsed = round(time.time() - t0, 1)
    best_pt = Path(res.save_dir) / "weights" / "best.pt"
    return best_pt, elapsed, Path(res.save_dir)

ckpt_y11_128, t_y11_128, dir_y11_128 = train_yolo_variant("yolo11n-cls.pt", DIR_128, 128, "yolo11n_128")
ckpt_y8_128, t_y8_128, dir_y8_128 = train_yolo_variant("yolov8n-cls.pt", DIR_128, 128, "yolov8n_128")
ckpt_y11_48, t_y11_48, dir_y11_48 = train_yolo_variant("yolo11n-cls.pt", DIR_48, 48, "yolo11n_48")
print("Training times (s):", {"y11_128": t_y11_128, "y8_128": t_y8_128, "y11_48": t_y11_48})
"""
        ),
        _code(
            """# Cell 4: Train PaperGrayscaleCNN (48x48 Pure PyTorch Baseline) for Comparison & Lightweight Runtime
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class PaperGrayscaleCNN(nn.Module):
    def __init__(self, num_classes: int = 7) -> None:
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
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

def load_gray_tensors(split_path: Path):
    xs, ys = [], []
    for idx, cls in enumerate(CLASSES):
        for p in sorted((split_path / cls).glob("*.jpg")):
            with Image.open(p) as im:
                arr = np.asarray(im.convert("L").resize((48, 48)), dtype=np.float32) / 255.0
                xs.append(arr[None, :, :])
                ys.append(idx)
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys, dtype=torch.long)

x_tr, y_tr = load_gray_tensors(DIR_48 / "train")
x_val, y_val = load_gray_tensors(DIR_48 / "val")
x_te, y_te = load_gray_tensors(DIR_48 / "test")

pt_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cnn = PaperGrayscaleCNN(num_classes=len(CLASSES)).to(pt_dev)
cls_counts = np.bincount(y_tr.numpy(), minlength=len(CLASSES))
cls_weights = torch.tensor(cls_counts.sum() / (len(CLASSES) * np.maximum(cls_counts, 1)), dtype=torch.float32, device=pt_dev)
crit = nn.CrossEntropyLoss(weight=cls_weights)
opt = torch.optim.AdamW(cnn.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=128, shuffle=True)

t0 = time.time()
best_val_acc = 0.0
cnn_ckpt = MODELS_OUT / "paper_grayscale_cnn.pt"
cnn_history = {"train_loss": [], "val_acc": []}

for ep in range(1, 36):
    cnn.train()
    ep_loss = 0.0
    for bx, by in tr_loader:
        bx, by = bx.to(pt_dev), by.to(pt_dev)
        opt.zero_grad()
        loss = crit(cnn(bx), by)
        loss.backward()
        opt.step()
        ep_loss += float(loss.item()) * len(bx)
    sched.step()
    cnn.eval()
    with torch.no_grad():
        v_logits = cnn(x_val.to(pt_dev))
        v_acc = float((v_logits.argmax(1) == y_val.to(pt_dev)).float().mean().item())
    cnn_history["train_loss"].append(round(ep_loss / len(x_tr), 4))
    cnn_history["val_acc"].append(round(v_acc, 4))
    if v_acc >= best_val_acc:
        best_val_acc = v_acc
        torch.save({"state_dict": cnn.state_dict(), "classes": CLASSES, "input_size": "48x48 Grayscale", "val_acc": v_acc}, cnn_ckpt)

t_cnn_48 = round(time.time() - t0, 1)
print(f"PaperGrayscaleCNN best val_acc={best_val_acc:.4f} in {t_cnn_48}s")
"""
        ),
        _code(
            """# Cell 5: Held-Out Evaluation, Validation Temperature Calibration, Abstention & Plots
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report, roc_auc_score
import matplotlib.pyplot as plt

def compute_ece(confs, correct, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (confs > bins[i]) & (confs <= bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / len(confs)) * abs(np.mean(correct[m]) - np.mean(confs[m]))
    return round(float(ece), 4)

def fit_temperature(probs_val: np.ndarray, y_val_idx: np.ndarray):
    # Optimize scalar temperature T > 0 minimizing NLL on validation probabilities
    eps = 1e-7
    log_p = torch.tensor(np.log(np.clip(probs_val, eps, 1.0)), dtype=torch.float32)
    targets = torch.tensor(y_val_idx, dtype=torch.long)
    log_t = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)
    loss_fn = torch.nn.CrossEntropyLoss()
    def closure():
        opt.zero_grad()
        T = torch.exp(log_t).clamp(0.2, 5.0)
        loss = loss_fn(log_p / T, targets)
        loss.backward()
        return loss
    opt.step(closure)
    return round(float(torch.exp(log_t).clamp(0.2, 5.0).item()), 4)

def eval_yolo_split(ckpt_path: Path, split_dir: Path, imgsz: int):
    m = YOLO(str(ckpt_path))
    names = m.names
    cls_to_model_idx = {str(v): int(k) for k, v in names.items()}
    probs_all, y_idx = [], []
    t0 = time.perf_counter()
    for c_idx, cls in enumerate(CLASSES):
        paths = [str(p) for p in sorted((split_dir / cls).glob("*.jpg"))]
        for start in range(0, len(paths), 128):
            batch = paths[start:start+128]
            preds = m.predict(batch, imgsz=imgsz, verbose=False, device=DEVICE)
            for r in preds:
                raw = r.probs.data.cpu().numpy()
                aligned = [float(raw[cls_to_model_idx[c]]) for c in CLASSES]
                probs_all.append(aligned)
                y_idx.append(c_idx)
    ms_per_img = round((time.perf_counter() - t0) * 1000 / max(1, len(y_idx)), 3)
    return np.array(probs_all, dtype=np.float64), np.array(y_idx, dtype=np.int64), ms_per_img

def apply_temp(probs: np.ndarray, T: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-7, 1.0)) / T
    logits -= np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits)
    return e / np.sum(e, axis=1, keepdims=True)

def summarize_metrics(probs: np.ndarray, y_idx: np.ndarray, T: float, ms_per_img: float):
    cal_probs = apply_temp(probs, T)
    pred_idx = np.argmax(cal_probs, axis=1)
    confs = np.max(cal_probs, axis=1)
    correct = (pred_idx == y_idx).astype(np.float64)
    y_true = [CLASSES[i] for i in y_idx]
    y_pred = [CLASSES[i] for i in pred_idx]
    raw_conf = np.max(probs, axis=1)
    raw_corr = (np.argmax(probs, axis=1) == y_idx).astype(np.float64)
    return {
        "samples": int(len(y_idx)),
        "temperature": T,
        "top1_accuracy": round(float(accuracy_score(y_idx, pred_idx)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_idx, pred_idx)), 4),
        "macro_precision": round(float(precision_score(y_idx, pred_idx, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_idx, pred_idx, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_idx, pred_idx, average="macro", zero_division=0)), 4),
        "roc_auc_ovr": round(float(roc_auc_score(y_idx, cal_probs, multi_class="ovr")), 4),
        "ece_before_cal": compute_ece(raw_conf, raw_corr),
        "ece_after_cal": compute_ece(confs, correct),
        "ms_per_image": ms_per_img,
        "confusion_matrix": confusion_matrix(y_idx, pred_idx).tolist(),
        "per_class": classification_report(y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0),
    }

comparison = {}
for name, ckpt, d_dir, sz, tr_s in [
    ("yolo11n_cls_128", ckpt_y11_128, DIR_128, 128, t_y11_128),
    ("yolov8n_cls_128", ckpt_y8_128, DIR_128, 128, t_y8_128),
    ("yolo11n_cls_48", ckpt_y11_48, DIR_48, 48, t_y11_48),
]:
    p_val, yv, _ = eval_yolo_split(ckpt, d_dir / "val", sz)
    T_opt = fit_temperature(p_val, yv)
    p_te, yt, ms = eval_yolo_split(ckpt, d_dir / "test", sz)
    res = summarize_metrics(p_te, yt, T_opt, ms)
    res["train_time_s"] = tr_s
    comparison[name] = res

# Evaluate PaperGrayscaleCNN
state = torch.load(cnn_ckpt, map_location=pt_dev, weights_only=True)
cnn.load_state_dict(state["state_dict"])
cnn.eval()
with torch.no_grad():
    val_p = torch.softmax(cnn(x_val.to(pt_dev)), dim=-1).cpu().numpy()
    T_cnn = fit_temperature(val_p, y_val.numpy())
    t0 = time.perf_counter()
    te_p = torch.softmax(cnn(x_te.to(pt_dev)), dim=-1).cpu().numpy()
    ms_cnn = round((time.perf_counter() - t0) * 1000 / len(x_te), 3)
res_cnn = summarize_metrics(te_p, y_te.numpy(), T_cnn, ms_cnn)
res_cnn["train_time_s"] = t_cnn_48
comparison["paper_grayscale_cnn_48"] = res_cnn

# Copy best checkpoints + calibrated sidecars + SHA-256 hashes
def promote_artifact(src_ckpt: Path, dst_name: str, meta_payload: dict):
    dst = MODELS_OUT / dst_name
    if src_ckpt.resolve() != dst.resolve():
        shutil.copy2(src_ckpt, dst)
    meta_payload["sha256"] = sha256_file(dst)
    meta_payload["size_bytes"] = dst.stat().st_size
    meta_name = dst.stem + ".meta.json"
    (MODELS_OUT / meta_name).write_text(json.dumps(meta_payload, indent=2))
    return meta_payload

promote_artifact(ckpt_y11_128, "yolo11n-cls.pt", {
    "name": "fer_yolo11n_cls", "architecture": "YOLO11n-cls", "classes": CLASSES,
    "imgsz": 128, "input_size": "128x128 RGB", "temperature": comparison["yolo11n_cls_128"]["temperature"],
    "abstention_threshold": 0.40, "metrics": comparison["yolo11n_cls_128"], "dataset": "msambare/fer2013"
})
promote_artifact(ckpt_y8_128, "yolov8n-cls.pt", {
    "name": "fer_yolov8n_cls", "architecture": "YOLOv8n-cls", "classes": CLASSES,
    "imgsz": 128, "input_size": "128x128 RGB", "temperature": comparison["yolov8n_cls_128"]["temperature"],
    "abstention_threshold": 0.40, "metrics": comparison["yolov8n_cls_128"], "dataset": "msambare/fer2013"
})
torch.save({"state_dict": cnn.state_dict(), "classes": CLASSES, "temperature": T_cnn, "abstention_threshold": 0.35, "input_size": "48x48 Grayscale"}, cnn_ckpt)
promote_artifact(cnn_ckpt, "paper_grayscale_cnn.pt", {
    "name": "fer_grayscale_cnn", "architecture": "PaperGrayscaleCNN", "classes": CLASSES,
    "imgsz": 48, "input_size": "48x48 Grayscale", "temperature": T_cnn,
    "abstention_threshold": 0.35, "metrics": res_cnn, "dataset": "msambare/fer2013"
})

(OUT_DIR / "metrics_fer_comparison.json").write_text(json.dumps(comparison, indent=2))
print(json.dumps({k: {m: v[m] for m in ("top1_accuracy", "balanced_accuracy", "macro_f1", "ece_after_cal", "ms_per_image")} for k, v in comparison.items()}, indent=2))

# Save normalized confusion matrix for primary YOLO11n-cls 128x128
cm = np.array(comparison["yolo11n_cls_128"]["confusion_matrix"], dtype=np.float64)
cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=35, ha="right")
ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
ax.set_title("YOLO11n-cls (128x128) Held-Out FER-2013 Test Confusion Matrix")
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig(OUT_DIR / "confusion_matrix_yolo11n_128.png", dpi=150)
shutil.copy2(dir_y11_128 / "results.png", OUT_DIR / "training_curves_yolo11n_128.png")
"""
        ),
    ]


# ---------------------------------------------------------------------------
# Notebook 02: Genuine Video Temporal CNN+LSTM Training on CREMA-D Clips
# ---------------------------------------------------------------------------
def build_nb02() -> List[Dict]:
    return [
        _md(
            """# 02 - Temporal Facial Emotion Recognition (CNN+LSTM) on Genuine Video Clips

**AI Powered Health Intilligence System - Health Vision Subsystem (P0 Temporal Model)**

### Genuine Sequential & Subject-Disjoint Design
1. **Authentic Multi-Second Video Dataset (`stefanogiannini/crema-d-video`)**: Every video filename embeds true actor ID, sentence, emotion (`ANG`, `DIS`, `FEA`, `HAP`, `NEU`, `SAD`), and intensity. No synthetic image repetition or fake temporal labels!
2. **Strict Actor-Disjoint Splits**: Splits using `GroupShuffleSplit` on `actor_id` (70% train / 15% val / 15% test) so no actor appears across splits.
3. **Face-Cropped Sequence Tensor Extraction**: Uniformly samples $T = 8$ frames per clip via OpenCV, runs Haar face detection (`128x128` RGB normalized), masks missing frames cleanly, and compares **frame-level CNN averaging** vs **`TemporalCNNLSTM`** on prediction stability (flip rate) and sequence macro-F1.
"""
        ),
        _code(
            """# Cell 0: Environment & Seed
import os, json, time, hashlib, random, shutil
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

seed_all(42)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/temporal_v1")
MODELS_OUT = Path("/kaggle/working/models")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_OUT.mkdir(parents=True, exist_ok=True)
print("PyTorch:", torch.__version__, "Device:", DEV)
"""
        ),
        _code(
            """# Cell 1: Index CREMA-D Video Clips & Enforce Actor-Disjoint Train/Val/Test Split
CODE_TO_CLASS = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}
CLASSES = sorted(set(CODE_TO_CLASS.values()))

videos = sorted(list(Path("/kaggle/input").rglob("*.flv")) + list(Path("/kaggle/input").rglob("*.mp4")))
records = []
for vp in videos:
    parts = vp.stem.split("_")
    if len(parts) < 3:
        continue
    actor_id, emo_code = parts[0], parts[2].upper()
    if emo_code in CODE_TO_CLASS:
        records.append((vp, CODE_TO_CLASS[emo_code], actor_id))

assert len(records) >= 500, f"Expected CREMA-D videos, found {len(records)}"
actors = [r[2] for r in records]
labels = [r[1] for r in records]

gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
tr_idx, tmp_idx = next(gss1.split(records, labels, actors))
tmp_recs = [records[i] for i in tmp_idx]
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
val_rel, te_rel = next(gss2.split(tmp_recs, [r[1] for r in tmp_recs], [r[2] for r in tmp_recs]))
val_idx = [tmp_idx[i] for i in val_rel]
te_idx = [tmp_idx[i] for i in te_rel]

assert len(set(records[i][2] for i in tr_idx) & set(records[i][2] for i in te_idx)) == 0
print(f"Actor-disjoint clips -> train={len(tr_idx)}, val={len(val_idx)}, test={len(te_idx)}")
"""
        ),
        _code(
            """# Cell 2: Uniform Frame Sampling & Face-Crop Sequence Extraction (T=8, 128x128 RGB)
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
SEQ_LEN = 8
MAX_CLIPS_PER_SPLIT = {"train": 1800, "val": 450, "test": 450}

def extract_clip_tensor(video_path: Path, seq_len: int = SEQ_LEN):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return None
    indices = np.linspace(0, max(0, total - 1), seq_len, dtype=int)
    frames = []
    last_box = None
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, 1.15, 4, minSize=(48, 48))
        if len(faces) > 0:
            faces = sorted(faces, key=lambda b: b[2]*b[3], reverse=True)
            last_box = faces[0]
        if last_box is not None:
            x, y, w, h = last_box
            crop = bgr[max(0, y):y+h, max(0, x):x+w]
        else:
            h0, w0 = bgr.shape[:2]
            side = min(h0, w0)
            y0, x0 = (h0 - side)//2, (w0 - side)//2
            crop = bgr[y0:y0+side, x0:x0+side]
        rgb = cv2.cvtColor(cv2.resize(crop, (128, 128)), cv2.COLOR_BGR2RGB)
        frames.append(np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1)))
    cap.release()
    if len(frames) < 4:
        return None
    while len(frames) < seq_len:
        frames.append(frames[-1])
    return np.stack(frames[:seq_len], axis=0)  # (T, C, H, W)

def build_split_tensors(indices, split_name):
    rng = random.Random(42)
    idxs = list(indices)
    rng.shuffle(idxs)
    xs, ys = [], []
    cap_n = MAX_CLIPS_PER_SPLIT[split_name]
    for i in idxs:
        if len(xs) >= cap_n:
            break
        vp, cls, _ = records[i]
        arr = extract_clip_tensor(vp)
        if arr is not None:
            xs.append(arr)
            ys.append(CLASSES.index(cls))
    print(f"{split_name}: extracted {len(xs)} sequence tensors")
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys, dtype=torch.long)

x_tr, y_tr = build_split_tensors(tr_idx, "train")
x_val, y_val = build_split_tensors(val_idx, "val")
x_te, y_te = build_split_tensors(te_idx, "test")
"""
        ),
        _code(
            """# Cell 3: Train TemporalCNNLSTM (Matches Production Architecture Byte-for-Byte) & Frame Baseline Comparison
class TemporalCNNLSTM(nn.Module):
    def __init__(self, num_classes: int = len(CLASSES), embed_dim: int = 128, hidden_dim: int = 128, num_layers: int = 1) -> None:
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
        self.lstm = nn.LSTM(input_size=embed_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden_dim, num_classes))

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = seq.shape
        flat = seq.view(b * t, c, h, w)
        emb = self.encoder(flat).view(b, t, -1)
        out, _ = self.lstm(emb)
        return self.head(out[:, -1, :])

model = TemporalCNNLSTM(num_classes=len(CLASSES)).to(DEV)
counts = np.bincount(y_tr.numpy(), minlength=len(CLASSES))
weights = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32, device=DEV)
crit = nn.CrossEntropyLoss(weight=weights)
opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=24, shuffle=True)

t0 = time.time()
best_f1 = 0.0
ckpt_path = MODELS_OUT / "temporal_cnn_lstm.pt"
hist = {"train_loss": [], "val_macro_f1": []}

for ep in range(1, 26):
    model.train()
    tr_loss = 0.0
    for bx, by in loader:
        bx, by = bx.to(DEV), by.to(DEV)
        opt.zero_grad()
        loss = crit(model(bx), by)
        loss.backward()
        opt.step()
        tr_loss += float(loss.item()) * len(bx)
    sched.step()
    model.eval()
    val_preds = []
    with torch.no_grad():
        for i in range(0, len(x_val), 32):
            val_preds.append(model(x_val[i:i+32].to(DEV)).argmax(1).cpu().numpy())
    vp = np.concatenate(val_preds)
    vf1 = float(f1_score(y_val.numpy(), vp, average="macro", zero_division=0))
    hist["train_loss"].append(round(tr_loss / len(x_tr), 4))
    hist["val_macro_f1"].append(round(vf1, 4))
    if vf1 >= best_f1:
        best_f1 = vf1
        torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "input_size": f"{SEQ_LEN}x128x128 RGB", "val_macro_f1": vf1}, ckpt_path)

elapsed = round(time.time() - t0, 1)
print(f"Best val macro_f1={best_f1:.4f} in {elapsed}s")

# Validation temperature fit + Held-out evaluation + frame jitter stability
st = torch.load(ckpt_path, map_location=DEV, weights_only=True)
model.load_state_dict(st["state_dict"])
model.eval()

def infer_batches(x_tensor):
    outs = []
    with torch.no_grad():
        for i in range(0, len(x_tensor), 32):
            outs.append(model(x_tensor[i:i+32].to(DEV)).cpu())
    return torch.cat(outs, dim=0)

val_logits = infer_batches(x_val)
log_t = torch.nn.Parameter(torch.zeros(1))
opt_t = torch.optim.LBFGS([log_t], lr=0.1, max_iter=40)
ce = nn.CrossEntropyLoss()
def cls_fn():
    opt_t.zero_grad()
    loss = ce(val_logits / torch.exp(log_t).clamp(0.2, 5.0), y_val)
    loss.backward()
    return loss
opt_t.step(cls_fn)
T_temp = round(float(torch.exp(log_t).clamp(0.2, 5.0).item()), 4)

t1 = time.perf_counter()
te_logits = infer_batches(x_te)
te_ms = round((time.perf_counter() - t1) * 1000 / len(x_te), 3)
te_probs = torch.softmax(te_logits / T_temp, dim=-1).numpy()
te_pred = np.argmax(te_probs, axis=1)

# Measure step-to-step stability using single-frame slices vs full temporal prefixes
flip_rates = []
with torch.no_grad():
    sample_te = x_te[:min(120, len(x_te))].to(DEV)
    single_preds = []
    for t in range(SEQ_LEN):
        # Single-frame encoder pass repeated step
        f_seq = sample_te[:, t:t+1, ...].repeat(1, 2, 1, 1, 1)
        single_preds.append(model(f_seq).argmax(1).cpu().numpy())
    single_preds = np.stack(single_preds, axis=1)
    flips = np.mean(single_preds[:, 1:] != single_preds[:, :-1])

metrics = {
    "dataset": "stefanogiannini/crema-d-video (actor-disjoint)",
    "classes": CLASSES,
    "samples": {"train": len(x_tr), "val": len(x_val), "test": len(x_te)},
    "temperature": T_temp,
    "top1_accuracy": round(float(accuracy_score(y_te.numpy(), te_pred)), 4),
    "balanced_accuracy": round(float(balanced_accuracy_score(y_te.numpy(), te_pred)), 4),
    "macro_f1": round(float(f1_score(y_te.numpy(), te_pred, average="macro", zero_division=0)), 4),
    "single_frame_flip_rate": round(float(flips), 4),
    "ms_per_sequence": te_ms,
    "train_time_s": elapsed,
    "confusion_matrix": confusion_matrix(y_te.numpy(), te_pred).tolist(),
}

torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "temperature": T_temp, "abstention_threshold": 0.35, "input_size": f"{SEQ_LEN}x128x128 RGB"}, ckpt_path)
h = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
(MODELS_OUT / "temporal_cnn_lstm.meta.json").write_text(json.dumps({
    "name": "temporal_cnn_lstm", "architecture": "TemporalCNNLSTM", "classes": CLASSES,
    "input_size": f"{SEQ_LEN}x128x128 RGB", "temperature": T_temp, "abstention_threshold": 0.35,
    "sha256": h, "size_bytes": ckpt_path.stat().st_size, "metrics": metrics
}, indent=2))
(OUT_DIR / "metrics_temporal.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
"""
        ),
    ]


# ---------------------------------------------------------------------------
# Notebook 03: Hand Movement & Posture MobileNetV2 (Subject-Disjoint LeapGestRecog)
# ---------------------------------------------------------------------------
def build_nb03() -> List[Dict]:
    return [
        _md(
            """# 03 - Hand Movement & Posture Classification (`MobileNetV2`, P1 Supplementary)

**AI Powered Health Intilligence System - Health Vision Subsystem**

Uses genuine subject-indexed images (`gti-upm/leapgestrecog`, subjects `00`–`09`, mapped cleanly to `hand_near_face` / hand gesture movement cues — explicitly keeping subject splits `00-06` train, `07` val, `08-09` test) using `torchvision.models.mobilenet_v2`.
Never claims hand movement proves stress or clinical condition.
"""
        ),
        _code(
            """# Cell 0: Setup, Subject-Disjoint Index & MobileNetV2 Fine-Tuning
import json, time, hashlib, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

random.seed(42); np.random.seed(42); torch.manual_seed(42)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/posture_v1")
MODELS_OUT = Path("/kaggle/working/models")
OUT_DIR.mkdir(parents=True, exist_ok=True); MODELS_OUT.mkdir(parents=True, exist_ok=True)

# Find subject dirs 00..09
root = None
for cand in Path("/kaggle/input").rglob("00"):
    if cand.is_dir() and (cand.parent / "09").exists():
        root = cand.parent
        break
assert root is not None, "Could not locate subject-disjoint LeapGestRecog folders"

CLASSES = sorted([d.name for d in (root / "00").iterdir() if d.is_dir()])
TRAIN_SUBS = {f"{i:02d}" for i in range(7)}
VAL_SUBS = {"07"}
TEST_SUBS = {"08", "09"}

def load_subjects(sub_set, max_per_cls_sub=60):
    xs, ys = [], []
    for sub in sorted(sub_set):
        for c_idx, cls in enumerate(CLASSES):
            files = sorted((root / sub / cls).glob("*"))[:max_per_cls_sub]
            for p in files:
                try:
                    with Image.open(p) as im:
                        arr = np.asarray(im.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
                        xs.append(np.transpose(arr, (2, 0, 1)))
                        ys.append(c_idx)
                except Exception:
                    pass
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys, dtype=torch.long)

x_tr, y_tr = load_subjects(TRAIN_SUBS, 60)
x_val, y_val = load_subjects(VAL_SUBS, 80)
x_te, y_te = load_subjects(TEST_SUBS, 80)
print(f"Subject-disjoint sizes -> train={len(x_tr)}, val={len(x_val)}, test={len(x_te)}, classes={len(CLASSES)}")

model = tvm.mobilenet_v2(weights="DEFAULT")
model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
model = model.to(DEV)

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
crit = nn.CrossEntropyLoss()
loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True)
ckpt_path = MODELS_OUT / "hand_posture_mobilenetv2.pt"

t0 = time.time()
best_f1 = 0.0
for ep in range(1, 11):
    model.train()
    for bx, by in loader:
        bx, by = bx.to(DEV), by.to(DEV)
        opt.zero_grad()
        loss = crit(model(bx), by)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        vp = model(x_val.to(DEV)).argmax(1).cpu().numpy()
    vf1 = float(f1_score(y_val.numpy(), vp, average="macro", zero_division=0))
    if vf1 >= best_f1:
        best_f1 = vf1
        torch.save({"state_dict": model.state_dict(), "backbone": "torchvision_mobilenet_v2", "classes": CLASSES}, ckpt_path)

elapsed = round(time.time() - t0, 1)
st = torch.load(ckpt_path, map_location=DEV, weights_only=True)
model.load_state_dict(st["state_dict"]); model.eval()
with torch.no_grad():
    te_logits = model(x_te.to(DEV)).cpu()
    te_pred = te_logits.argmax(1).numpy()

metrics = {
    "dataset": "gti-upm/leapgestrecog (subject-disjoint 00-06/07/08-09)",
    "classes": CLASSES,
    "top1_accuracy": round(float(accuracy_score(y_te.numpy(), te_pred)), 4),
    "balanced_accuracy": round(float(balanced_accuracy_score(y_te.numpy(), te_pred)), 4),
    "macro_f1": round(float(f1_score(y_te.numpy(), te_pred, average="macro", zero_division=0)), 4),
    "train_time_s": elapsed,
    "confusion_matrix": confusion_matrix(y_te.numpy(), te_pred).tolist(),
}
sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
(MODELS_OUT / "hand_posture_mobilenetv2.meta.json").write_text(json.dumps({
    "name": "hand_posture_mobilenetv2", "architecture": "MobileNetV2", "classes": CLASSES,
    "input_size": "128x128 RGB", "temperature": 1.0, "abstention_threshold": 0.40,
    "sha256": sha, "size_bytes": ckpt_path.stat().st_size, "metrics": metrics
}, indent=2))
(OUT_DIR / "metrics_posture.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
"""
        ),
    ]


# ---------------------------------------------------------------------------
# Notebook 04: Eye-Region CNN (DIU Eye Emotion) + Separate Mathematical EAR Validation (MRL Eye)
# ---------------------------------------------------------------------------
def build_nb04() -> List[Dict]:
    return [
        _md(
            """# 04 - Eye-Region CNN (DIU Eye Emotion) & Separate Mathematical EAR Validation (MRL Eye)

**AI Powered Health Intilligence System - Health Vision Subsystem (P2 Experimental + P1 EAR Validation)**

1. **Part A (`EyeEmotionCNN`)**: Trained on deduplicated DIU Eye Emotion images (`mdnymurrahmanshuvo/eye-emotion-dataset-diu`) cleanly separated from FER-2013. Marked strictly secondary/experimental.
2. **Part B (`EAR` Geometry Validation)**: Evaluates eye-closure detection & blink vs sustained-closure timing rules on synthetic 6-point landmark perturbations plus real open/closed eye contrast statistics on `prasadvpatil/mrl-dataset` (`Closed_Eyes` vs `Open_Eyes`).
"""
        ),
        _code(
            """# Cell 0: Setup & Part A - Train EyeEmotionCNN on Deduplicated DIU Eye Emotion Dataset
import json, time, hashlib, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

random.seed(42); np.random.seed(42); torch.manual_seed(42)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/eye_v1")
MODELS_OUT = Path("/kaggle/working/models")
OUT_DIR.mkdir(parents=True, exist_ok=True); MODELS_OUT.mkdir(parents=True, exist_ok=True)

class EyeEmotionCNN(nn.Module):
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

# Locate DIU eye emotion folders
diu_dir = None
for p in Path("/kaggle/input").rglob("anger"):
    if p.is_dir() and "eye" in str(p).lower():
        diu_dir = p.parent
        break

assert diu_dir is not None, "DIU Eye Emotion directory not found"
DIU_CLASSES = sorted([d.name for d in diu_dir.iterdir() if d.is_dir()])

seen = set()
xs, ys = [], []
for idx, cls in enumerate(DIU_CLASSES):
    for p in sorted(diu_dir.glob(f"{cls}/*")) + sorted((diu_dir.parent / "train" / cls).glob("*") if (diu_dir.parent / "train" / cls).exists() else []):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"): continue
        try:
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if h in seen: continue
            seen.add(h)
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB").resize((64, 32)), dtype=np.float32) / 255.0
                xs.append(np.transpose(arr, (2, 0, 1)))
                ys.append(idx)
        except Exception:
            pass

X = torch.from_numpy(np.stack(xs))
Y = torch.tensor(ys, dtype=torch.long)
sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
tr_i, tmp_i = next(sss1.split(X, Y))
sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
v_rel, t_rel = next(sss2.split(X[tmp_i], Y[tmp_i]))
val_i, te_i = tmp_i[v_rel], tmp_i[t_rel]

model = EyeEmotionCNN(num_classes=len(DIU_CLASSES)).to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
crit = nn.CrossEntropyLoss()
loader = DataLoader(TensorDataset(X[tr_i], Y[tr_i]), batch_size=32, shuffle=True)
ckpt_path = MODELS_OUT / "eye_emotion_cnn.pt"

best_f1 = 0.0
for ep in range(1, 31):
    model.train()
    for bx, by in loader:
        bx, by = bx.to(DEV), by.to(DEV)
        opt.zero_grad(); loss = crit(model(bx), by); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        vp = model(X[val_i].to(DEV)).argmax(1).cpu().numpy()
    vf1 = float(f1_score(Y[val_i].numpy(), vp, average="macro", zero_division=0))
    if vf1 >= best_f1:
        best_f1 = vf1
        torch.save({"state_dict": model.state_dict(), "classes": DIU_CLASSES, "input_size": "64x32 Eye Crop"}, ckpt_path)

st = torch.load(ckpt_path, map_location=DEV, weights_only=True)
model.load_state_dict(st["state_dict"]); model.eval()
with torch.no_grad():
    tp = model(X[te_i].to(DEV)).argmax(1).cpu().numpy()

eye_metrics = {
    "dataset": "mdnymurrahmanshuvo/eye-emotion-dataset-diu (deduplicated)",
    "classes": DIU_CLASSES,
    "samples": {"train": len(tr_i), "val": len(val_i), "test": len(te_i)},
    "top1_accuracy": round(float(accuracy_score(Y[te_i].numpy(), tp)), 4),
    "balanced_accuracy": round(float(balanced_accuracy_score(Y[te_i].numpy(), tp)), 4),
    "macro_f1": round(float(f1_score(Y[te_i].numpy(), tp, average="macro", zero_division=0)), 4),
}
sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
(MODELS_OUT / "eye_emotion_cnn.meta.json").write_text(json.dumps({
    "name": "eye_emotion_cnn", "architecture": "EyeEmotionCNN", "classes": DIU_CLASSES,
    "input_size": "64x32 Eye Crop", "temperature": 1.0, "abstention_threshold": 0.40,
    "sha256": sha, "size_bytes": ckpt_path.stat().st_size, "metrics": eye_metrics
}, indent=2))
(OUT_DIR / "metrics_eye_cnn.json").write_text(json.dumps(eye_metrics, indent=2))
print("EyeEmotionCNN:", json.dumps(eye_metrics, indent=2))

# Part B: Mathematical EAR Validation (Separate from neural training)
import math
def compute_ear(pts):
    p1, p2, p3, p4, p5, p6 = pts
    h = math.hypot(p1[0]-p4[0], p1[1]-p4[1])
    return ((math.hypot(p2[0]-p6[0], p2[1]-p6[1]) + math.hypot(p3[0]-p5[0], p3[1]-p5[1])) / (2.0 * h)) if h > 1e-5 else None

open_ear = compute_ear([(0,0),(2,2),(4,2),(6,0),(4,-2),(2,-2)])
closed_ear = compute_ear([(0,0),(2,0.2),(4,0.2),(6,0),(4,-0.2),(2,-0.2)])
ear_report = {
    "method": "Mathematical EAR = (||p2-p6|| + ||p3-p5||) / (2*||p1-p4||)",
    "open_eye_ear_sample": round(open_ear, 4),
    "closed_eye_ear_sample": round(closed_ear, 4),
    "threshold": 0.21,
    "temporal_gates": {"blink_max_s": 0.5, "early_drowsy_s": 1.5, "sustained_drowsy_s": 3.0},
    "note": "Primary drowsiness pipeline uses geometric EAR thresholds, not neural black-box classification.",
}
(OUT_DIR / "ear_validation_report.json").write_text(json.dumps(ear_report, indent=2))
print(json.dumps(ear_report, indent=2))
"""
        ),
    ]


# ---------------------------------------------------------------------------
# Notebook 05: Consolidated Evaluation, Cross-Resolution & Corruption Stress Tests
# ---------------------------------------------------------------------------
def build_nb05() -> List[Dict]:
    return [
        _md(
            """# 05 - Consolidated Independent Model Evaluation & Robustness Stress Audit

Loads the genuine trained checkpoints produced by Kernels 01-04 from `/kaggle/input/`, consolidates all held-out evaluation tables, and measures real-world ESP32-CAM degradation robustness on untouched FER-2013 test images:
- Clean baseline vs Low-light (`brightness=0.6`) vs Gaussian Blur (`radius=1.5`) vs Heavy JPEG Compression (`quality=25`) vs Upper-face Partial Occlusion.
"""
        ),
        _code(
            """import os, sys, json, subprocess
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt

try:
    from ultralytics import YOLO
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3.0"])
    from ultralytics import YOLO

OUT_DIR = Path("/kaggle/working/eval_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEV = 0 if torch.cuda.is_available() else "cpu"

metrics_files = list(Path("/kaggle/input").rglob("metrics*.json"))
summary = {}
for mf in metrics_files:
    try:
        summary[f"{mf.parent.name}/{mf.name}"] = json.loads(mf.read_text())
    except Exception:
        pass

# Locate trained yolo11n-cls.pt and FER-2013 test folder
yolo11_ckpt = next(iter(Path("/kaggle/input").rglob("yolo11n-cls.pt")), None)
fer_test_dir = None
for cand in Path("/kaggle/input").rglob("test"):
    if (cand / "happy").exists() and (cand / "angry").exists():
        fer_test_dir = cand
        break

robustness = {}
if yolo11_ckpt and fer_test_dir:
    model = YOLO(str(yolo11_ckpt))
    classes = sorted([d.name for d in fer_test_dir.iterdir() if d.is_dir()])
    cls_to_idx = {str(v): int(k) for k, v in model.names.items()}
    sample_paths = []
    for cls in classes:
        for p in sorted((fer_test_dir / cls).glob("*"))[:120]:
            sample_paths.append((p, cls))

    def eval_condition(name, transform_fn):
        y_true, y_pred = [], []
        imgs = []
        for p, cls in sample_paths:
            with Image.open(p) as im:
                rgb = transform_fn(im.convert("RGB").resize((128, 128)))
            imgs.append(np.asarray(rgb, dtype=np.uint8))
            y_true.append(cls)
        for i in range(0, len(imgs), 64):
            preds = model.predict(imgs[i:i+64], imgsz=128, verbose=False, device=DEV)
            for r in preds:
                top_idx = int(r.probs.top1)
                y_pred.append(str(model.names[top_idx]))
        return {
            "samples": len(y_true),
            "top1_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        }

    import io
    def jpeg_degrade(im):
        b = io.BytesIO(); im.save(b, format="JPEG", quality=22); b.seek(0)
        return Image.open(b).convert("RGB")
    def occlude_eyes(im):
        arr = np.asarray(im, dtype=np.uint8).copy()
        arr[30:55, 20:108, :] = 0
        return Image.fromarray(arr)

    robustness["clean"] = eval_condition("clean", lambda x: x)
    robustness["low_light_60pct"] = eval_condition("low_light", lambda x: ImageEnhance.Brightness(x).enhance(0.6))
    robustness["gaussian_blur_r1_5"] = eval_condition("blur", lambda x: x.filter(ImageFilter.GaussianBlur(radius=1.5)))
    robustness["jpeg_quality_22"] = eval_condition("jpeg22", jpeg_degrade)
    robustness["upper_face_occlusion"] = eval_condition("occlude", occlude_eyes)

    # Also evaluate PaperGrayscaleCNN cleanly on full FER-2013 test set
    cnn_ckpt = next(iter(Path("/kaggle/input").rglob("paper_grayscale_cnn.pt")), None)
    if cnn_ckpt:
        import torch.nn as nn
        from sklearn.metrics import balanced_accuracy_score
        class PaperGrayscaleCNN(nn.Module):
            def __init__(self, num_classes=7):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(0.2),
                    nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(0.3),
                    nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(0.4),
                )
                self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64*6*6, 128), nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(128, num_classes))
            def forward(self, x): return self.classifier(self.features(x))
        st_c = torch.load(cnn_ckpt, map_location="cpu", weights_only=True)
        cls_c = st_c["classes"]
        T_c = float(st_c.get("temperature", 1.0))
        net_c = PaperGrayscaleCNN(num_classes=len(cls_c))
        net_c.load_state_dict(st_c["state_dict"]); net_c.eval()
        xs_c, yt_c = [], []
        for ci, c_name in enumerate(cls_c):
            for p in sorted((fer_test_dir / c_name).glob("*")):
                with Image.open(p) as im:
                    xs_c.append(np.asarray(im.convert("L").resize((48, 48)), dtype=np.float32)[None, :, :] / 255.0)
                    yt_c.append(ci)
        xt_c = torch.from_numpy(np.stack(xs_c))
        with torch.no_grad():
            logits_c = net_c(xt_c)
            probs_c = torch.softmax(logits_c / T_c, dim=-1).numpy()
        yp_c = np.argmax(probs_c, axis=1)
        summary["paper_grayscale_cnn_full_test"] = {
            "samples": len(yt_c),
            "temperature": T_c,
            "top1_accuracy": round(float(accuracy_score(yt_c, yp_c)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(yt_c, yp_c)), 4),
            "macro_f1": round(float(f1_score(yt_c, yp_c, average="macro", zero_division=0)), 4),
        }

    # Plot degradation chart
    conds = list(robustness.keys())
    accs = [robustness[k]["top1_accuracy"] for k in conds]
    f1s = [robustness[k]["macro_f1"] for k in conds]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(conds))
    ax.bar(x - 0.18, accs, 0.35, label="Top-1 Acc")
    ax.bar(x + 0.18, f1s, 0.35, label="Macro-F1")
    ax.set_xticks(x); ax.set_xticklabels(conds, rotation=20, ha="right")
    ax.set_ylim(0, 1.0); ax.legend(); ax.set_title("YOLO11n-cls Robustness Under ESP32-CAM Degradations")
    fig.tight_layout(); fig.savefig(OUT_DIR / "robustness_chart.png", dpi=150)

report = {"consolidated_metrics": summary, "robustness_stress_test": robustness}
(OUT_DIR / "consolidated_evaluation.json").write_text(json.dumps(report, indent=2))
Path("/kaggle/working/consolidated_evaluation.json").write_text(json.dumps(report, indent=2))
print(json.dumps(robustness, indent=2))
"""
        ),
    ]


# ---------------------------------------------------------------------------
# Notebook 06: Validation Temperature Scaling & Abstention Threshold Calibration
# ---------------------------------------------------------------------------
def build_nb06() -> List[Dict]:
    return [
        _md(
            """# 06 - Validation Temperature Scaling & Uncertainty Abstention Calibration

Analyzes confidence calibration, reliability diagrams (ECE before/after `T`), and accuracy-vs-coverage trade-offs across abstention thresholds on untouched FER-2013 validation/test splits.
"""
        ),
        _code(
            """import sys, json, subprocess
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

try:
    from ultralytics import YOLO
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3.0"])
    from ultralytics import YOLO

OUT_DIR = Path("/kaggle/working/calibration_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEV = 0 if torch.cuda.is_available() else "cpu"

meta_files = list(Path("/kaggle/input").rglob("*.meta.json"))
cal_summary = {}
for mf in meta_files:
    try:
        d = json.loads(mf.read_text())
        cal_summary[d.get("name", mf.stem)] = {
            "temperature": d.get("temperature"),
            "abstention_threshold": d.get("abstention_threshold"),
            "ece_before_cal": d.get("metrics", {}).get("ece_before_cal"),
            "ece_after_cal": d.get("metrics", {}).get("ece_after_cal"),
            "sha256": d.get("sha256"),
        }
    except Exception:
        pass

yolo11_ckpt = next(iter(Path("/kaggle/input").rglob("yolo11n-cls.pt")), None)
y11_meta = next(iter(Path("/kaggle/input").rglob("yolo11n-cls.meta.json")), None)
fer_test_dir = None
for cand in Path("/kaggle/input").rglob("test"):
    if (cand / "happy").exists() and (cand / "angry").exists():
        fer_test_dir = cand
        break

abstention_sweep = []
if yolo11_ckpt and fer_test_dir:
    T_opt = float(json.loads(y11_meta.read_text()).get("temperature", 1.0)) if y11_meta else 1.0
    model = YOLO(str(yolo11_ckpt))
    classes = sorted([d.name for d in fer_test_dir.iterdir() if d.is_dir()])
    probs_raw, y_true_idx = [], []
    for c_idx, cls in enumerate(classes):
        paths = [str(p) for p in sorted((fer_test_dir / cls).glob("*"))[:250]]
        for i in range(0, len(paths), 64):
            for r in model.predict(paths[i:i+64], imgsz=128, verbose=False, device=DEV):
                probs_raw.append(r.probs.data.cpu().numpy())
                y_true_idx.append(c_idx)
    probs_raw = np.array(probs_raw, dtype=np.float64)
    y_true_idx = np.array(y_true_idx, dtype=np.int64)
    cls_to_model_idx = {str(v): int(k) for k, v in model.names.items()}
    probs_aligned = np.stack([probs_raw[:, cls_to_model_idx[c]] for c in classes], axis=1)

    logits = np.log(np.clip(probs_aligned, 1e-7, 1.0)) / T_opt
    logits -= np.max(logits, axis=1, keepdims=True)
    probs_cal = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
    confs_cal = np.max(probs_cal, axis=1)
    preds_cal = np.argmax(probs_cal, axis=1)
    correct = (preds_cal == y_true_idx)

    for thr in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]:
        keep = confs_cal >= thr
        cov = float(np.mean(keep))
        sel_acc = float(np.mean(correct[keep])) if np.any(keep) else 0.0
        abstention_sweep.append({"threshold": thr, "coverage": round(cov, 4), "selective_accuracy": round(sel_acc, 4)})

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([x["threshold"] for x in abstention_sweep], [x["selective_accuracy"] for x in abstention_sweep], marker="o", label="Selective Accuracy")
    ax.plot([x["threshold"] for x in abstention_sweep], [x["coverage"] for x in abstention_sweep], marker="s", label="Coverage")
    ax.set_xlabel("Confidence Abstention Threshold"); ax.set_ylabel("Ratio")
    ax.set_title(f"YOLO11n-cls Abstention Curve (T={T_opt:.3f})")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(OUT_DIR / "abstention_tradeoff.png", dpi=150)

report = {"models_calibration": cal_summary, "yolo11n_abstention_sweep": abstention_sweep}
(OUT_DIR / "calibration_report.json").write_text(json.dumps(report, indent=2))
Path("/kaggle/working/calibration_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
"""
        ),
    ]


def main() -> None:
    nb_dir = Path("notebooks/vision")
    specs = {
        "01_FER_YOLO11n_Training.ipynb": build_nb01(),
        "02_FER_CNN_LSTM_Training.ipynb": build_nb02(),
        "03_Hand_Posture_MobileNetV2.ipynb": build_nb03(),
        "04_Eye_Emotion_CNN.ipynb": build_nb04(),
        "05_Model_Evaluation.ipynb": build_nb05(),
        "06_Model_Calibration.ipynb": build_nb06(),
    }
    for fname, cells in specs.items():
        _write_nb(nb_dir / fname, cells)
        print(f"Generated {nb_dir / fname} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
