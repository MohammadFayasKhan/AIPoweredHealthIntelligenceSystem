#!/usr/bin/env python3
"""
Reproducible Training Script for TemporalCNNLSTM over video frame sequences.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.vision.models import TemporalCNNLSTM  # noqa: E402
from backend.app.vision.schemas import EXPRESSION_CLASSES  # noqa: E402


def _load_sequences(split_dir: Path, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    seqs: List[np.ndarray] = []
    ys: List[int] = []
    for idx, cls in enumerate(EXPRESSION_CLASSES):
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            continue
        for seq_folder in sorted(cls_dir.iterdir()):
            if not seq_folder.is_dir():
                continue
            frames = sorted(seq_folder.glob("*.jpg"))[:seq_len]
            if len(frames) < seq_len:
                continue
            arr = []
            for fp in frames:
                with Image.open(fp) as im:
                    rgb = np.asarray(im.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
                    arr.append(np.transpose(rgb, (2, 0, 1)))
            seqs.append(np.stack(arr, axis=0))
            ys.append(idx)
    if not seqs:
        raise RuntimeError(f"No sequence directories of length >= {seq_len} found in {split_dir}")
    return torch.from_numpy(np.stack(seqs)), torch.tensor(ys, dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TemporalCNNLSTM sequence FER classifier")
    parser.add_argument("--data-dir", type=Path, default=Path("data/vision/datasets/sequences"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/vision/models"))
    parser.add_argument("--seq-len", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    x_tr, y_tr = _load_sequences(args.data_dir / "train", args.seq_len)
    x_val, y_val = _load_sequences(args.data_dir / "val", args.seq_len)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=args.batch, shuffle=True)

    model = TemporalCNNLSTM(num_classes=len(EXPRESSION_CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_acc = 0.0
    args.models_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.models_dir / "temporal_cnn_lstm.pt"

    for epoch in range(1, args.epochs + 1):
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
        print(f"Epoch {epoch}/{args.epochs} - val_acc={val_acc:.4f}")

    print(json.dumps({"saved": str(out_path), "best_val_acc": round(best_acc, 4)}))


if __name__ == "__main__":
    main()
