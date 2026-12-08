"""
Data contracts for NLP lab endpoints (preprocessing, classification, NER, attention, summarization, decoding).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class TextInputRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=8000)


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=2000)
    model_type: str = Field(default="both", pattern="^(bilstm|distilbert|both)$")


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=30, max_length=12000)
    reference_summary: Optional[str] = None
    max_new_tokens: int = Field(default=120, ge=24, le=256)


class AttentionInspectRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=512)
    layer: int = Field(default=-1, ge=-6, le=5)
    head: int = Field(default=0, ge=0, le=11)


class DecodingCompareRequest(BaseModel):
    prompt: str = Field(..., min_length=4, max_length=1000)
    max_new_tokens: int = Field(default=48, ge=16, le=120)
    reference_context: Optional[str] = None


class NLPLabGenericResponse(BaseModel):
    status: str = "ok"
    data: Dict[str, Any]
