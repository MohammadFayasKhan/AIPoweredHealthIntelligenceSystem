"""
Sequence Modeling (BiLSTM + Bahdanau Additive Attention) and
Fine-Tuned Transformer Classification (DistilBERT) for Healthcare Intent Routing.

Loads trained checkpoints from `data/models/` when available, and exposes
calibrated probability distributions plus token-level attention weights.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from backend.app.config import settings

logger = logging.getLogger("health_monitor.nlp.sequence_models")

INTENT_LABELS: List[str] = [
    "query_current_vitals",
    "analyze_vital_trends",
    "interpret_measurement",
    "clinical_guideline_lookup",
    "summarize_document",
    "check_alerts_status",
    "device_diagnostics",
    "personalized_diagnosis_request",
    "medical_emergency_escalation",
]


def tokenize_for_bilstm(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


class BahdanauAttention(nn.Module):
    """Additive attention over BiLSTM hidden states returning normalized token weights."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, encoder_outputs: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # encoder_outputs: (B, T, H)
        energy = torch.tanh(self.proj(encoder_outputs))
        scores = self.v(energy).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class BiLSTMAttentionClassifier(nn.Module):
    """2-layer Bidirectional LSTM with Bahdanau Attention for clinical intent classification."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 96,
        hidden_dim: int = 96,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.attention = BahdanauAttention(hidden_dim * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 96),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(96, num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = input_ids != 0
        emb = self.dropout(self.embedding(input_ids))
        enc, _ = self.lstm(emb)
        ctx, attn_weights = self.attention(enc, mask)
        logits = self.classifier(ctx)
        return logits, attn_weights


class IntentClassifierService:
    """Serves both trained BiLSTM+Attention and DistilBERT classifiers with honest status reporting."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or settings.models_dir
        self._lock = threading.RLock()
        self._bilstm_model: Optional[BiLSTMAttentionClassifier] = None
        self._bilstm_vocab: Dict[str, int] = {}
        self._bilstm_labels: List[str] = list(INTENT_LABELS)
        self._bilstm_max_len: int = 40

        self._bert_tok = None
        self._bert_model = None
        self._bert_labels: List[str] = list(INTENT_LABELS)

    def load_checkpoints(self) -> Dict[str, bool]:
        with self._lock:
            bilstm_path = self.models_dir / "bilstm_attention.pt"
            if bilstm_path.exists():
                ckpt = torch.load(bilstm_path, map_location="cpu", weights_only=False)
                self._bilstm_vocab = ckpt["vocab"]
                self._bilstm_labels = ckpt["labels"]
                self._bilstm_max_len = int(ckpt.get("max_len", 40))
                model = BiLSTMAttentionClassifier(
                    vocab_size=len(self._bilstm_vocab),
                    num_classes=len(self._bilstm_labels),
                    embed_dim=int(ckpt.get("embed_dim", 96)),
                    hidden_dim=int(ckpt.get("hidden_dim", 96)),
                )
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                self._bilstm_model = model
                logger.info("Loaded BiLSTM+Attention checkpoint from %s", bilstm_path)

            bert_dir = self.models_dir / "distilbert_intent"
            has_bert_weights = (
                (bert_dir / "model.safetensors").exists()
                or (bert_dir / "pytorch_model.bin").exists()
            )
            if bert_dir.exists() and (bert_dir / "config.json").exists() and has_bert_weights:
                try:
                    from transformers import AutoModelForSequenceClassification, AutoTokenizer

                    self._bert_tok = AutoTokenizer.from_pretrained(str(bert_dir))
                    self._bert_model = AutoModelForSequenceClassification.from_pretrained(str(bert_dir))
                    self._bert_model.eval()
                    label_file = bert_dir / "labels.json"
                    if label_file.exists():
                        self._bert_labels = json.loads(label_file.read_text(encoding="utf-8"))
                    logger.info("Loaded fine-tuned DistilBERT intent checkpoint from %s", bert_dir)
                except Exception as exc:
                    self._bert_tok = None
                    self._bert_model = None
                    logger.warning("Skipping DistilBERT intent checkpoint (%s); continuing with BiLSTM.", exc)
            elif bert_dir.exists():
                logger.info(
                    "DistilBERT weights not found in %s; using BiLSTM+Attention intent classifier.",
                    bert_dir,
                )

            return {
                "bilstm_loaded": self._bilstm_model is not None,
                "distilbert_loaded": self._bert_model is not None,
            }

    @property
    def status(self) -> Dict[str, bool]:
        return {
            "bilstm_loaded": self._bilstm_model is not None,
            "distilbert_loaded": self._bert_model is not None,
        }

    def predict_bilstm(self, text: str) -> Dict[str, Any]:
        with self._lock:
            if self._bilstm_model is None:
                self.load_checkpoints()
            if self._bilstm_model is None:
                return {"available": False, "reason": "BiLSTM checkpoint not trained yet."}

            tokens = tokenize_for_bilstm(text)[: self._bilstm_max_len]
            if not tokens:
                tokens = ["<unk>"]
            ids = [self._bilstm_vocab.get(t, self._bilstm_vocab.get("<unk>", 1)) for t in tokens]
            padded = ids + [0] * (self._bilstm_max_len - len(ids))
            tensor = torch.tensor([padded], dtype=torch.long)

            with torch.no_grad():
                logits, attn = self._bilstm_model(tensor)
                probs = torch.softmax(logits, dim=-1)[0].tolist()
                weights = attn[0, : len(tokens)].tolist()

            top_idx = max(range(len(probs)), key=lambda i: probs[i])
            return {
                "available": True,
                "model": "BiLSTM-Attention (2-layer)",
                "predicted_intent": self._bilstm_labels[top_idx],
                "confidence": round(float(probs[top_idx]), 4),
                "probabilities": {
                    lbl: round(float(p), 4)
                    for lbl, p in sorted(zip(self._bilstm_labels, probs), key=lambda x: -x[1])
                },
                "token_attention": [
                    {"token": tok, "weight": round(float(w), 4)} for tok, w in zip(tokens, weights)
                ],
            }

    def predict_distilbert(self, text: str) -> Dict[str, Any]:
        with self._lock:
            if self._bert_model is None:
                self.load_checkpoints()
            if self._bert_model is None or self._bert_tok is None:
                return {"available": False, "reason": "DistilBERT intent checkpoint not trained yet."}

            enc = self._bert_tok(text, return_tensors="pt", truncation=True, max_length=96)
            with torch.no_grad():
                out = self._bert_model(**enc)
                probs = torch.softmax(out.logits, dim=-1)[0].tolist()
            top_idx = max(range(len(probs)), key=lambda i: probs[i])
            return {
                "available": True,
                "model": "Fine-Tuned DistilBERT",
                "predicted_intent": self._bert_labels[top_idx],
                "confidence": round(float(probs[top_idx]), 4),
                "probabilities": {
                    lbl: round(float(p), 4)
                    for lbl, p in sorted(zip(self._bert_labels, probs), key=lambda x: -x[1])
                },
            }

    def classify(self, text: str, model_type: str = "both") -> Dict[str, Any]:
        res: Dict[str, Any] = {"text": text}
        if model_type in ("bilstm", "both"):
            res["bilstm"] = self.predict_bilstm(text)
        if model_type in ("distilbert", "both"):
            res["distilbert"] = self.predict_distilbert(text)
        return res


intent_classifier_service = IntentClassifierService()
