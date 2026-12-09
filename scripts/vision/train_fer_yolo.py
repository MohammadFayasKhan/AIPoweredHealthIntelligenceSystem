#!/usr/bin/env python3
"""
Reproducible Training Script for 9-Class FER Models:
- `--arch yolo11n` -> YOLO11n-cls at 128x128 (primary paper architecture)
- `--arch yolov8n` -> YOLOv8n-cls at 128x128 (comparative baseline)
- `--arch grayscale_cnn` -> PaperGrayscaleCNN at 48x48 (pure PyTorch)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.vision.models import PaperGrayscaleCNN  # noqa: E402
from backend.app.vision.schemas import EXPRESSION_CLASSES  # noqa: E402


def _train_yolo(arch: str, data_dir: Path, models_dir: Path, imgsz: int, epochs: int, batch: int) -> None:
    from ultralytics import YOLO  # type: ignore

    base = "yolo11n-cls.pt" if arch == "yolo11n" else "yolov8n-cls.pt"
    model = YOLO(base)
    results = model.train(
        data=str(data_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(models_dir / "runs"),
        name=arch,
        exist_ok=True,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        target = models_dir / base
        models_dir.mkdir(parents=True, exist_ok=True)
        target.write_bytes(best_pt.read_bytes())
        print(f"Saved trained checkpoint to {target}")


def _load_grayscale_split(split_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for idx, cls in enumerate(EXPRESSION_CLASSES):
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.glob("*.jpg")):
            with Image.open(p) as im:
                arr = np.asarray(im.convert("L").resize((48, 48)), dtype=np.float32) / 255.0
                xs.append(arr[None, :, :])
                ys.append(idx)
    if not xs:
        raise RuntimeError(f"No 48x48 samples found in {split_dir}")
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys, dtype=torch.long)


def _train_grayscale_cnn(data_dir: Path, models_dir: Path, epochs: int, batch: int, lr: float) -> None:
    x_tr, y_tr = _load_grayscale_split(data_dir / "train")
    x_val, y_val = _load_grayscale_split(data_dir / "val")
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch, shuffle=True)

    model = PaperGrayscaleCNN(num_classes=len(EXPRESSION_CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_acc = 0.0
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / "paper_grayscale_cnn.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in loader:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            preds = model(x_val).argmax(dim=-1)
            val_acc = float((preds == y_val).float().mean().item())
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save({"state_dict": model.state_dict(), "val_acc": val_acc}, out_path)
        print(f"Epoch {epoch}/{epochs} - val_acc={val_acc:.4f}")

    print(json.dumps({"saved": str(out_path), "best_val_acc": round(best_acc, 4)}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Health Vision 9-class FER model")
    parser.add_argument("--arch", choices=["yolo11n", "yolov8n", "grayscale_cnn"], default="yolo11n")
    parser.add_argument("--data-dir", type=Path, default=Path("data/vision/datasets/prepared/res_128"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/vision/models"))
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    if args.arch == "grayscale_cnn":
        _train_grayscale_cnn(args.data_dir, args.models_dir, args.epochs, args.batch, args.lr)
    else:
        _train_yolo(args.arch, args.data_dir, args.models_dir, args.imgsz, args.epochs, args.batch)


if __name__ == "__main__":
    main()
