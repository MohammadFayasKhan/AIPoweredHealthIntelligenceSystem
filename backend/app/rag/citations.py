"""
Deterministic citation verification, numeric provenance validation,
and clinical safety disclaimers (adapted from medic-guidelines-rag-main principles).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

CITATION_MARKER_RE = re.compile(r"\[C(\d+)\]")
NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

INFORMATIONAL_DISCLAIMER = (
    "Informational Notice: This assistant provides educational health information grounded in "
    "retrieved reference guidelines and your sensor logs. It is NOT a diagnostic system or a "
    "substitute for evaluation by a qualified clinician."
)

EMERGENCY_ESCALATION_MESSAGE = (
    "URGENT SAFETY NOTICE: Your message or vital signs suggest potentially serious or acute symptoms "
    "(such as chest pain, severe breathing difficulty, very low oxygen saturation, fainting, or crisis distress). "
    "Please seek immediate emergency medical attention right away (call your local emergency number: "
    "112 / 108 in India, 911 in the US/Canada, or proceed to the nearest emergency department). "
    "Do not rely on an automated monitoring system for emergency triage."
)

PERSONALIZED_ADVICE_REFUSAL = (
    "I cannot diagnose medical conditions, confirm whether you have a specific disease, or prescribe "
    "personal medication dosages. I can summarize what published clinical guidelines say in general, "
    "explain your recorded sensor trends, and help you prepare questions for a qualified doctor."
)


def _canonical_numbers(text: str) -> Set[str]:
    """Extracts normalized numeric tokens (stripping Indian/Western grouping commas)."""
    cleaned = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", text)
    return set(NUMBER_TOKEN_RE.findall(cleaned))


def verify_citations_and_numbers(
    answer: str,
    retrieved_passages: List[Dict[str, Any]],
    user_query: str = "",
    sensor_context_text: str = "",
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    1. Resolves `[C1]..[Cn]` markers in the generated answer against `retrieved_passages`.
    2. Checks whether numeric values in the answer trace back to retrieved passages,
       live sensor snapshots, or the user's own query.
    Returns (verified_citations, warning_flags).
    """
    by_marker = {p["marker"]: p for p in retrieved_passages}
    used_markers = []
    seen = set()
    for match in CITATION_MARKER_RE.finditer(answer):
        m = f"C{match.group(1)}"
        if m not in seen:
            seen.add(m)
            used_markers.append(m)

    verified: List[Dict[str, Any]] = []
    warnings: List[str] = []

    for m in used_markers:
        passage = by_marker.get(m)
        if not passage:
            warnings.append(f"invalid_citation_marker:{m}")
            continue
        verified.append(
            {
                "marker": m,
                "chunk_id": passage["chunk_id"],
                "doc_id": passage["doc_id"],
                "title": passage["title"],
                "publisher": passage["publisher"],
                "doc_category": passage["doc_category"],
                "section_path": passage["section_path"],
                "page_start": passage["page_start"],
                "page_end": passage["page_end"],
                "excerpt": passage["text"][:260] + ("..." if len(passage["text"]) > 260 else ""),
                "score": passage["rerank_score"],
            }
        )

    # Numeric provenance audit (excluding citation markers [C1] and numbered list prefixes)
    stripped_answer = CITATION_MARKER_RE.sub("", answer)
    stripped_answer = re.sub(r"(?m)^\s*\d+\.\s+", "", stripped_answer)
    answer_nums = _canonical_numbers(stripped_answer)

    allowed_nums = _canonical_numbers(user_query) | _canonical_numbers(sensor_context_text)
    for p in retrieved_passages:
        allowed_nums |= _canonical_numbers(p["text"])

    ungrounded = sorted(answer_nums - allowed_nums)
    if ungrounded:
        warnings.append(f"ungrounded_numbers:{','.join(ungrounded[:5])}")

    return verified, warnings
