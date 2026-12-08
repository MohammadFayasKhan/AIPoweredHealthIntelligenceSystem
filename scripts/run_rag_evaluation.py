"""
Executes the 30-case RAG & Guardrail Benchmark (`data/datasets/rag_eval_benchmark.yaml`)
against the live FAISS + BM25 hybrid index and Groq LLM (`qwen/qwen3.8-27b`),
saving verified metrics to `data/eval_results/rag_evaluation.json`.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db.engine import get_engine
from backend.app.db.migrations import run_migrations
from backend.app.nlp.sequence_models import intent_classifier_service
from backend.app.rag.evaluator import evaluate_rag_benchmark


async def main() -> None:
    run_migrations(get_engine())
    intent_classifier_service.load_checkpoints()

    bench_path = PROJECT_ROOT / "data" / "datasets" / "rag_eval_benchmark.yaml"
    cases = yaml.safe_load(bench_path.read_text(encoding="utf-8"))["cases"]

    # Evaluate deterministic retrieval + safety gates + live Groq LLM answers on answerable subset
    results = await evaluate_rag_benchmark(cases=cases, run_live_llm=True, top_k=5)
    out_path = PROJECT_ROOT / "data" / "eval_results" / "rag_evaluation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({
        "retrieval": results["retrieval"],
        "guardrails": {k: v for k, v in results["guardrails"].items() if k != "details"},
        "generation_live_groq": {
            k: v for k, v in results.get("generation_live_groq", {}).items() if k != "cases"
        },
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
