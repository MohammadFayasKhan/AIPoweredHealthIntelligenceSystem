"""
Medical Document Summarization comparing:
1. Attention-Weighted TF-IDF Extractive Summarizer (Graph/Centroid Attention)
2. Seq2Seq Transformer (`google/flan-t5-small`) Abstractive Summarizer
Evaluated using ROUGE-1, ROUGE-2, and ROUGE-L F-measure.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Dict, Optional

import numpy as np
from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.app.config import settings

logger = logging.getLogger("health_monitor.nlp.summarization")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def extractive_attention_summarize(text: str, num_sentences: int = 3) -> Dict[str, Any]:
    """Scores sentences via TF-IDF self-similarity attention centrality + lead position prior."""
    t0 = time.perf_counter()
    sentences = [s.strip() for s in _SENT_RE.split(text.strip()) if len(s.strip()) > 15]
    if not sentences:
        return {"summary": text.strip(), "selected_indices": [], "latency_ms": 0.0}
    if len(sentences) <= num_sentences:
        return {
            "summary": " ".join(sentences),
            "selected_indices": list(range(len(sentences))),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    vec = TfidfVectorizer(stop_words="english")
    mat = vec.fit_transform(sentences)
    sim = cosine_similarity(mat)
    np.fill_diagonal(sim, 0.0)
    # Softmax attention weights over sentence-sentence similarity centrality
    centrality = sim.sum(axis=1)
    pos_prior = np.array([1.0 / (1.0 + 0.15 * i) for i in range(len(sentences))])
    scores = centrality * pos_prior
    top_idx = sorted(np.argsort(-scores)[:num_sentences].tolist())
    summary = " ".join(sentences[i] for i in top_idx)
    return {
        "summary": summary,
        "selected_indices": top_idx,
        "sentence_scores": [round(float(s), 4) for s in scores],
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def compute_rouge(prediction: str, reference: str) -> Dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, prediction)
    return {
        "rouge1": round(scores["rouge1"].fmeasure, 4),
        "rouge2": round(scores["rouge2"].fmeasure, 4),
        "rougeL": round(scores["rougeL"].fmeasure, 4),
    }


class SummarizationService:
    """Provides both Extractive Attention and Seq2Seq Flan-T5-Small summarization."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.SUMMARIZATION_MODEL_NAME
        self._lock = threading.RLock()
        self._tok = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        logger.info("Loading Seq2Seq summarizer %s ...", self.model_name)
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self._model.eval()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def summarize_seq2seq(self, text: str, max_new_tokens: int = 120) -> Dict[str, Any]:
        with self._lock:
            self._load()
            assert self._tok is not None and self._model is not None
            t0 = time.perf_counter()
            prompt = (
                "Summarize the following clinical guideline accurately in 2-3 concise sentences "
                "without inventing numbers:\n\n" + text[:2400]
            )
            enc = self._tok(prompt, return_tensors="pt", truncation=True, max_length=512)
            out_ids = self._model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                min_length=20,
                num_beams=4,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
            summary = self._tok.decode(out_ids[0], skip_special_tokens=True).strip()
            return {
                "model": self.model_name,
                "summary": summary,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

    def summarize_and_compare(
        self,
        text: str,
        reference_summary: Optional[str] = None,
        max_new_tokens: int = 120,
    ) -> Dict[str, Any]:
        ext = extractive_attention_summarize(text, num_sentences=3)
        seq = self.summarize_seq2seq(text, max_new_tokens=max_new_tokens)

        result: Dict[str, Any] = {
            "extractive_attention": ext,
            "seq2seq_transformer": seq,
        }
        if reference_summary:
            result["rouge_scores"] = {
                "extractive_attention": compute_rouge(ext["summary"], reference_summary),
                "seq2seq_transformer": compute_rouge(seq["summary"], reference_summary),
            }
        return result


summarization_service = SummarizationService()
