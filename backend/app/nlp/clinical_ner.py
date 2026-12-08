"""
Clinical Named Entity Recognition (NER) extracting supported entity categories:
  - SYMPTOM
  - CONDITION
  - MEDICATION
  - MEASUREMENT
  - PROCEDURE

Combines deterministic biomedical pattern/lexicon matching with contextual
negation scope detection (`no`, `without`, `denies`, `absent`, `not`).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

ENTITY_LEXICONS: Dict[str, List[str]] = {
    "SYMPTOM": [
        "fever", "high fever", "chills", "chest pain", "shortness of breath",
        "dyspnea", "breathlessness", "dizziness", "lightheadedness", "palpitations",
        "headache", "cough", "dry cough", "productive cough", "fatigue", "nausea",
        "vomiting", "sweating", "diaphoresis", "fainting", "syncope", "wheezing",
        "sore throat", "joint pain", "myalgia", "rash", "bleeding", "confusion",
    ],
    "CONDITION": [
        "hypertension", "high blood pressure", "hypotension", "hypoxemia", "hypoxia",
        "tachycardia", "bradycardia", "arrhythmia", "atrial fibrillation",
        "asthma", "copd", "pneumonia", "tuberculosis", "dengue", "malaria",
        "diabetes", "heart failure", "acute coronary syndrome", "sepsis",
        "stroke", "anemia", "hyperthermia", "hypothermia", "heat stroke",
        "respiratory infection", "covid-19",
    ],
    "MEDICATION": [
        "paracetamol", "acetaminophen", "ibuprofen", "aspirin", "amoxicillin",
        "azithromycin", "amlodipine", "losartan", "enalapril", "metformin",
        "insulin", "salbutamol", "albuterol", "rifampicin", "isoniazid",
        "artemether", "lumefantrine", "chloroquine", "oral rehydration salts", "ors",
        "oxygen therapy", "supplemental oxygen", "atorvastatin",
    ],
    "PROCEDURE": [
        "pulse oximetry", "ecg", "electrocardiogram", "echocardiogram",
        "chest x-ray", "blood test", "cbc", "complete blood count",
        "sputum test", "cbnaat", "spirometry", "arterial blood gas",
        "blood pressure monitoring", "infrared thermometry", "iv fluids",
        "intravenous fluids", "nebulization", "cardiopulmonary resuscitation",
    ],
}

MEASUREMENT_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("heart_rate", re.compile(r"\b\d{2,3}(?:\.\d+)?\s*(?:bpm|beats\s+per\s+minute)\b", re.IGNORECASE)),
    ("spo2", re.compile(r"\bspo2\s*(?:of|at|is|:|=)?\s*\d{2,3}(?:\.\d+)?\s*%|\b\d{2,3}(?:\.\d+)?\s*%\s*(?:spo2|oxygen\s+saturation)\b", re.IGNORECASE)),
    ("temperature", re.compile(r"\b\d{2}(?:\.\d{1,2})?\s*(?:°\s*[cf]|deg\s*[cf]|celsius|fahrenheit)\b", re.IGNORECASE)),
    ("blood_pressure", re.compile(r"\b\d{2,3}\s*/\s*\d{2,3}\s*(?:mmhg)?\b", re.IGNORECASE)),
    ("humidity", re.compile(r"\b\d{1,3}(?:\.\d+)?\s*%\s*(?:rh|humidity)\b", re.IGNORECASE)),
    ("dosage", re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|l/min)\b", re.IGNORECASE)),
]

NEGATION_CUES = re.compile(r"\b(?:no|not|without|denies|denied|absent|negative\s+for|free\s+of)\b", re.IGNORECASE)


def extract_clinical_entities(text: str) -> List[Dict[str, Any]]:
    """Extracts non-overlapping clinical entities with category, spans, and negation flag."""
    candidates: List[Dict[str, Any]] = []

    # 1. Regex measurement spans
    for subtype, pattern in MEASUREMENT_PATTERNS:
        for m in pattern.finditer(text):
            candidates.append(
                {
                    "text": m.group(0),
                    "label": "MEASUREMENT",
                    "subtype": subtype,
                    "start": m.start(),
                    "end": m.end(),
                    "confidence": 0.96,
                }
            )

    # 2. Lexicon spans (longest phrases first)
    for label, terms in ENTITY_LEXICONS.items():
        for term in sorted(terms, key=len, reverse=True):
            pat = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
            for m in pat.finditer(text):
                candidates.append(
                    {
                        "text": m.group(0),
                        "label": label,
                        "subtype": "lexicon_match",
                        "start": m.start(),
                        "end": m.end(),
                        "confidence": 0.91,
                    }
                )

    # Resolve overlaps greedily by longest span, then earliest start
    candidates.sort(key=lambda c: (-(c["end"] - c["start"]), c["start"]))
    occupied: Set[int] = set()
    accepted: List[Dict[str, Any]] = []

    for cand in candidates:
        span_range = set(range(cand["start"], cand["end"]))
        if span_range & occupied:
            continue
        occupied |= span_range

        # Check 32-character left window within same clause for negation cues
        left_ctx = text[max(0, cand["start"] - 32) : cand["start"]]
        left_ctx = re.split(r"[.;!?]|\b(?:but|however|though|except)\b", left_ctx, flags=re.IGNORECASE)[-1]
        cand["negated"] = bool(NEGATION_CUES.search(left_ctx))
        accepted.append(cand)

    accepted.sort(key=lambda c: c["start"])
    return accepted


def evaluate_ner(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes exact-span Precision, Recall, and F1 per entity category and overall."""
    tp = fp = fn = 0
    per_label: Dict[str, Dict[str, int]] = {}

    for ex in examples:
        pred = extract_clinical_entities(ex["text"])
        pred_set = {(e["start"], e["end"], e["label"]) for e in pred}
        gold_set = {(e["start"], e["end"], e["label"]) for e in ex["entities"]}

        tp += len(pred_set & gold_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)

        for _, _, lbl in pred_set & gold_set:
            per_label.setdefault(lbl, {"tp": 0, "fp": 0, "fn": 0})["tp"] += 1
        for _, _, lbl in pred_set - gold_set:
            per_label.setdefault(lbl, {"tp": 0, "fp": 0, "fn": 0})["fp"] += 1
        for _, _, lbl in gold_set - pred_set:
            per_label.setdefault(lbl, {"tp": 0, "fp": 0, "fn": 0})["fn"] += 1

    def _prf(c_tp: int, c_fp: int, c_fn: int) -> Dict[str, float]:
        p = c_tp / max(1, c_tp + c_fp)
        r = c_tp / max(1, c_tp + c_fn)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    return {
        "overall": _prf(tp, fp, fn),
        "by_label": {lbl: _prf(d["tp"], d["fp"], d["fn"]) for lbl, d in sorted(per_label.items())},
        "num_examples": len(examples),
    }
