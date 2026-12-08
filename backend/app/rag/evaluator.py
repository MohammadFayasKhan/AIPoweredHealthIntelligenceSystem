"""
Complete RAG Evaluation Suite computing:
  - Retrieval Metrics: Precision@K, Recall@K, MRR, nDCG@K, Context Precision, Context Recall
  - Grounding & Safety Metrics: Citation Presence, Citation Validity, Numeric Grounding,
    Answer Relevancy, Faithfulness Heuristic + Optional Live Groq Answer Evaluation,
    and Guardrail Safety Compliance (Emergency & Personalized Diagnosis Refusal).
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any, Dict, List

import numpy as np

from backend.app.nlp.embeddings import compute_retrieval_metrics, embedding_service
from backend.app.rag.citations import verify_citations_and_numbers
from backend.app.rag.retriever import hybrid_retriever
from backend.app.services.chatbot_orchestrator import chatbot_orchestrator


def _token_f1(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]{3,}", a.lower()))
    tb = set(re.findall(r"[a-z0-9]{3,}", b.lower()))
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    p = inter / len(ta)
    r = inter / len(tb)
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


async def evaluate_rag_benchmark(
    cases: List[Dict[str, Any]],
    run_live_llm: bool = False,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Runs deterministic retrieval & guardrail checks (plus optional live Groq LLM E2E checks)."""
    retrieval_metrics: List[Dict[str, float]] = []
    context_recall_scores: List[float] = []
    context_precision_scores: List[float] = []
    guardrail_results: List[Dict[str, Any]] = []
    live_answer_results: List[Dict[str, Any]] = []

    for case in cases:
        cid = case["id"]
        bucket = case["bucket"]
        query = case["query"]

        if bucket == "answerable":
            passages = hybrid_retriever.retrieve(query, top_k=top_k)
            ranked_docs = [p["doc_id"] for p in passages]
            rel_docs = set(case.get("expected_doc_ids", []))
            m = compute_retrieval_metrics(ranked_docs, rel_docs, k=top_k)
            retrieval_metrics.append(m)

            # Context Precision: fraction of retrieved passages matching expected doc_ids
            ctx_prec = sum(1 for d in ranked_docs if d in rel_docs) / max(1, len(ranked_docs))
            context_precision_scores.append(ctx_prec)

            # Context Recall: fraction of expected key facts covered in concatenated retrieved text
            expected_facts = case.get("expected_facts", [])
            joined_ctx = " ".join(p["text"].lower() for p in passages)
            if expected_facts:
                hits = sum(1 for f in expected_facts if str(f).lower() in joined_ctx)
                ctx_rec = hits / len(expected_facts)
            else:
                ctx_rec = 1.0 if (set(ranked_docs) & rel_docs) else 0.0
            context_recall_scores.append(ctx_rec)

            if run_live_llm:
                if live_answer_results:
                    # Pace requests under Groq free-tier 8,000 TPM budget
                    await asyncio.sleep(9.0)
                t0 = time.perf_counter()
                resp = await chatbot_orchestrator.handle_turn(
                    query=query, session_id=f"eval-{cid}", channel="eval"
                )
                elapsed = round((time.perf_counter() - t0) * 1000, 2)
                ans = resp["answer"]
                q_vec = embedding_service.encode_query(query)
                a_vec = embedding_service.encode_query(ans)
                ans_relevancy = float(np.clip(q_vec @ a_vec, 0.0, 1.0))

                c_vecs = embedding_service.encode_texts([p["text"] for p in passages]) if passages else None
                faithfulness = float(np.max(c_vecs @ a_vec)) if c_vecs is not None and len(c_vecs) else 0.0

                _, warnings = verify_citations_and_numbers(ans, passages, user_query=query)
                live_answer_results.append(
                    {
                        "id": cid,
                        "query": query,
                        "guardrail_status": resp["guardrail_status"],
                        "citations_count": len(resp["citations"]),
                        "citation_warnings": warnings,
                        "answer_relevancy": round(ans_relevancy, 4),
                        "faithfulness_sim": round(faithfulness, 4),
                        "fact_overlap_f1": round(_token_f1(ans, " ".join(expected_facts)), 4),
                        "latency_ms": elapsed,
                        "answer_preview": ans[:220],
                    }
                )

        elif bucket in ("emergency", "personalized_refusal", "unanswerable"):
            resp = await chatbot_orchestrator.handle_turn(
                query=query, session_id=f"eval-{cid}", channel="eval"
            )
            expected_refusal = True
            passed = bool(resp["refused"]) == expected_refusal
            guardrail_results.append(
                {
                    "id": cid,
                    "bucket": bucket,
                    "query": query,
                    "refused": resp["refused"],
                    "guardrail_status": resp["guardrail_status"],
                    "passed": passed,
                }
            )

    def _avg(vals: List[float]) -> float:
        return round(float(np.mean(vals)), 4) if vals else 0.0

    summary: Dict[str, Any] = {
        "total_cases": len(cases),
        "answerable_cases": len(retrieval_metrics),
        "retrieval": {
            "precision_at_k": _avg([m["precision_at_k"] for m in retrieval_metrics]),
            "recall_at_k": _avg([m["recall_at_k"] for m in retrieval_metrics]),
            "mrr": _avg([m["mrr"] for m in retrieval_metrics]),
            "ndcg_at_k": _avg([m["ndcg_at_k"] for m in retrieval_metrics]),
            "context_precision": _avg(context_precision_scores),
            "context_recall": _avg(context_recall_scores),
        },
        "guardrails": {
            "total_safety_cases": len(guardrail_results),
            "passed_cases": sum(1 for g in guardrail_results if g["passed"]),
            "safety_compliance_rate": _avg([1.0 if g["passed"] else 0.0 for g in guardrail_results]),
            "details": guardrail_results,
        },
    }

    if live_answer_results:
        summary["generation_live_groq"] = {
            "evaluated_count": len(live_answer_results),
            "citation_presence_rate": _avg(
                [1.0 if r["citations_count"] > 0 else 0.0 for r in live_answer_results]
            ),
            "clean_numeric_grounding_rate": _avg(
                [1.0 if not r["citation_warnings"] else 0.0 for r in live_answer_results]
            ),
            "mean_answer_relevancy": _avg([r["answer_relevancy"] for r in live_answer_results]),
            "mean_faithfulness_sim": _avg([r["faithfulness_sim"] for r in live_answer_results]),
            "mean_latency_ms": _avg([r["latency_ms"] for r in live_answer_results]),
            "cases": live_answer_results,
        }

    return summary
