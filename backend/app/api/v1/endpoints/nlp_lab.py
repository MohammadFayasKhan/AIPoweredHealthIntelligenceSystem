"""
Deep Learning NLP Interactive Lab & Saved Benchmark Inspection Endpoints.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from fastapi import APIRouter, Query

from backend.app.config import settings
from backend.app.nlp.clinical_ner import extract_clinical_entities
from backend.app.nlp.generation_lab import generation_lab_service
from backend.app.nlp.preprocessing import inspect_preprocessing
from backend.app.nlp.sequence_models import intent_classifier_service
from backend.app.nlp.summarization import summarization_service
from backend.app.nlp.transformer_internals import transformer_inspector
from backend.app.schemas.nlp import (
    AttentionInspectRequest,
    ClassifyRequest,
    DecodingCompareRequest,
    SummarizeRequest,
    TextInputRequest,
)

router = APIRouter()


@router.post("/preprocess")
async def preprocess_text(req: TextInputRequest) -> Dict[str, Any]:
    return inspect_preprocessing(req.text)


@router.post("/classify")
async def classify_intent(req: ClassifyRequest) -> Dict[str, Any]:
    return intent_classifier_service.classify(req.text, model_type=req.model_type)


@router.post("/ner")
async def extract_ner(req: TextInputRequest) -> Dict[str, Any]:
    entities = extract_clinical_entities(req.text)
    return {"text": req.text, "count": len(entities), "entities": entities}


@router.post("/summarize")
async def summarize_text(req: SummarizeRequest) -> Dict[str, Any]:
    return summarization_service.summarize_and_compare(
        text=req.text,
        reference_summary=req.reference_summary,
        max_new_tokens=req.max_new_tokens,
    )


@router.post("/attention-inspect")
async def attention_inspect(req: AttentionInspectRequest) -> Dict[str, Any]:
    return transformer_inspector.inspect(text=req.text, layer=req.layer, head=req.head)


@router.post("/generate-compare")
async def generate_compare(req: DecodingCompareRequest) -> Dict[str, Any]:
    return generation_lab_service.compare_decoding_strategies(
        prompt=req.prompt,
        max_new_tokens=req.max_new_tokens,
        reference_context=req.reference_context,
    )


@router.get("/embeddings-projection")
async def get_embeddings_projection(method: str = Query(default="pca", pattern="^(pca|tsne)$")) -> Dict[str, Any]:
    proj_file = settings.eval_results_dir / "embeddings_projection.json"
    if not proj_file.exists():
        return {"available": False, "reason": "Run scripts/train_and_evaluate_nlp.py to generate projections."}
    data = json.loads(proj_file.read_text(encoding="utf-8"))
    return {"available": True, **data.get(method, data.get("pca", {}))}


@router.get("/benchmarks")
async def get_saved_benchmarks() -> Dict[str, Any]:
    nlp_file = settings.eval_results_dir / "nlp_benchmarks.json"
    rag_file = settings.eval_results_dir / "rag_evaluation.json"
    return {
        "nlp_benchmarks": json.loads(nlp_file.read_text(encoding="utf-8")) if nlp_file.exists() else None,
        "rag_evaluation": json.loads(rag_file.read_text(encoding="utf-8")) if rag_file.exists() else None,
    }
