"""
Transformer Architecture Internals:
- Inspectable PyTorch Sinusoidal Positional Encoding
- Scaled Dot-Product Self-Attention & Multi-Head Attention
- Subword Tokenization Inspection (WordPiece vs GPT-2 BPE)
- Real DistilBERT Multi-Head Self-Attention Weight Extraction
"""

from __future__ import annotations

import math
import threading
from typing import Any, Dict, List

import torch
import torch.nn as nn

from backend.app.config import settings


class SinusoidalPositionalEncoding(nn.Module):
    """Vaswani et al. (2017) deterministic sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class MultiHeadSelfAttentionBlock(nn.Module):
    """Educational Multi-Head Scaled Dot-Product Self-Attention exposing raw attention weights."""

    def __init__(self, d_model: int = 64, num_heads: int = 4) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        q = self.w_q(x).view(bsz, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, v)
        concat = context.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.w_o(concat), attn_weights


class TransformerInspector:
    """Inspects WordPiece vs BPE tokenization and real DistilBERT multi-head attention matrices."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._bert_tok = None
        self._bert_model = None
        self._bpe_tok = None

    def _ensure_loaded(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        if self._bert_tok is None or self._bert_model is None:
            self._bert_tok = AutoTokenizer.from_pretrained(settings.INTENT_TRANSFORMER_MODEL_NAME)
            self._bert_model = AutoModel.from_pretrained(
                settings.INTENT_TRANSFORMER_MODEL_NAME,
                output_attentions=True,
                attn_implementation="eager",
            )
            self._bert_model.eval()
        if self._bpe_tok is None:
            self._bpe_tok = AutoTokenizer.from_pretrained(settings.CAUSAL_LM_MODEL_NAME)

    def inspect(self, text: str, layer: int = -1, head: int = 0) -> Dict[str, Any]:
        with self._lock:
            self._ensure_loaded()
            assert self._bert_tok is not None and self._bert_model is not None and self._bpe_tok is not None

            wp_tokens = self._bert_tok.tokenize(text)
            wp_ids = self._bert_tok.encode(text, add_special_tokens=True)
            bpe_tokens = self._bpe_tok.tokenize(text)
            bpe_ids = self._bpe_tok.encode(text)

            enc = self._bert_tok(text, return_tensors="pt", truncation=True, max_length=64)
            with torch.no_grad():
                out = self._bert_model(**enc, output_attentions=True)

            attentions = out.attentions  # tuple of (1, num_heads, seq, seq)
            num_layers = len(attentions)
            resolved_layer = layer if layer >= 0 else num_layers + layer
            resolved_layer = max(0, min(num_layers - 1, resolved_layer))

            layer_attn = attentions[resolved_layer][0]  # (num_heads, seq, seq)
            num_heads = layer_attn.shape[0]
            resolved_head = max(0, min(num_heads - 1, head))

            matrix = layer_attn[resolved_head].cpu().numpy()
            tokens = self._bert_tok.convert_ids_to_tokens(enc["input_ids"][0].tolist())

            # Educational sinusoidal positional encoding sample
            pe_mod = SinusoidalPositionalEncoding(d_model=16, max_len=max(16, len(tokens)))
            pe_sample = pe_mod.pe[0, : min(8, len(tokens)), :8].numpy().round(4).tolist()

            # Top attended pairs (excluding [CLS]/[SEP] self-loops where useful)
            top_links: List[Dict[str, Any]] = []
            for i, src_tok in enumerate(tokens):
                row = matrix[i]
                best_j = int(row.argmax())
                top_links.append(
                    {
                        "source": src_tok,
                        "target": tokens[best_j],
                        "weight": round(float(row[best_j]), 4),
                    }
                )

            return {
                "text": text,
                "wordpiece": {
                    "model": settings.INTENT_TRANSFORMER_MODEL_NAME,
                    "tokens": wp_tokens,
                    "token_ids": wp_ids,
                    "count": len(wp_tokens),
                },
                "bpe": {
                    "model": settings.CAUSAL_LM_MODEL_NAME,
                    "tokens": bpe_tokens,
                    "token_ids": bpe_ids,
                    "count": len(bpe_tokens),
                },
                "attention": {
                    "model": settings.INTENT_TRANSFORMER_MODEL_NAME,
                    "num_layers": num_layers,
                    "num_heads": num_heads,
                    "layer": resolved_layer,
                    "head": resolved_head,
                    "tokens": tokens,
                    "matrix": [[round(float(v), 4) for v in r] for r in matrix],
                    "top_links": top_links,
                },
                "positional_encoding_preview": pe_sample,
            }


transformer_inspector = TransformerInspector()
