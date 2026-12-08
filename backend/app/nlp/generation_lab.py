"""
Generative NLP Decoding Laboratory using a pretrained Causal Language Model (`distilgpt2`).

Compares Greedy Decoding, Beam Search, Top-K Sampling, and Nucleus (Top-P) Sampling,
measuring Distinct-1/2 lexical diversity, repetition rate, generation latency, and
token-grounding overlap against optional reference context to illustrate hallucination risk.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional

import torch

from backend.app.config import settings

logger = logging.getLogger("health_monitor.nlp.generation_lab")


def _ngram_metrics(text: str) -> Dict[str, float]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        return {"distinct_1": 0.0, "distinct_2": 0.0, "repetition_rate": 0.0}
    unigrams = tokens
    bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    d1 = len(set(unigrams)) / len(unigrams)
    d2 = (len(set(bigrams)) / len(bigrams)) if bigrams else 1.0
    rep = 1.0 - d2
    return {
        "distinct_1": round(d1, 4),
        "distinct_2": round(d2, 4),
        "repetition_rate": round(max(0.0, rep), 4),
    }


def _context_overlap(generated: str, context: Optional[str]) -> Optional[float]:
    if not context:
        return None
    gen_toks = set(re.findall(r"[a-z0-9]{3,}", generated.lower()))
    ctx_toks = set(re.findall(r"[a-z0-9]{3,}", context.lower()))
    if not gen_toks:
        return 0.0
    return round(len(gen_toks & ctx_toks) / len(gen_toks), 4)


class GenerationLabService:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.CAUSAL_LM_MODEL_NAME
        self._lock = threading.RLock()
        self._tok = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Loading causal LM %s for decoding experiments ...", self.model_name)
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name)
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        self._model.eval()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def compare_decoding_strategies(
        self,
        prompt: str,
        max_new_tokens: int = 48,
        reference_context: Optional[str] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        with self._lock:
            self._load()
            assert self._tok is not None and self._model is not None

            enc = self._tok(prompt, return_tensors="pt", truncation=True, max_length=256)
            prompt_len = enc["input_ids"].shape[1]

            configs = [
                ("greedy", {"do_sample": False}),
                ("beam_search", {"do_sample": False, "num_beams": 4, "early_stopping": True}),
                ("top_k", {"do_sample": True, "top_k": 40, "temperature": 0.8}),
                ("nucleus_top_p", {"do_sample": True, "top_p": 0.9, "top_k": 0, "temperature": 0.8}),
            ]

            strategies: List[Dict[str, Any]] = []
            for name, kwargs in configs:
                torch.manual_seed(seed)
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = self._model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=self._tok.pad_token_id,
                        **kwargs,
                    )
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                cont_ids = out[0][prompt_len:]
                generated_text = self._tok.decode(cont_ids, skip_special_tokens=True).strip()
                metrics = _ngram_metrics(generated_text)
                strategies.append(
                    {
                        "strategy": name,
                        "params": kwargs,
                        "generated_text": generated_text,
                        "latency_ms": latency_ms,
                        **metrics,
                        "context_overlap": _context_overlap(generated_text, reference_context),
                    }
                )

            return {
                "model": self.model_name,
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
                "strategies": strategies,
                "engineering_note": (
                    "Small ungrounded causal LMs (distilgpt2) demonstrate decoding trade-offs "
                    "(greedy repetition vs nucleus diversity) and can hallucinate clinical numbers "
                    "without RAG grounding."
                ),
            }


generation_lab_service = GenerationLabService()
