"""
Text Preprocessing, Lexical Representations (BoW, TF-IDF, N-Grams),
Stemming vs Lemmatization, and Negation-Preserving Clinical Stop-Word Handling.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Dict

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Medical safety: NEVER strip clinical negation or temporal/severity modifiers
CLINICAL_NEGATIONS = {"no", "not", "nor", "never", "none", "without", "absent", "denies", "cannot", "cant"}

STANDARD_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "with", "from", "as",
    "and", "or", "but", "if", "then", "so", "than", "this", "that",
    "these", "those", "it", "its", "i", "me", "my", "we", "our", "you", "your",
    "he", "she", "they", "them", "their", "what", "which", "who", "whom",
    "do", "does", "did", "have", "has", "had", "can", "could", "will", "would",
    "should", "may", "might", "please", "tell", "about",
}

MEDICAL_STOPWORDS = STANDARD_STOPWORDS - CLINICAL_NEGATIONS

IRREGULAR_LEMMAS: Dict[str, str] = {
    "readings": "reading",
    "measurements": "measurement",
    "symptoms": "symptom",
    "medications": "medication",
    "antibiotics": "antibiotic",
    "breaths": "breath",
    "breathing": "breathe",
    "elevated": "elevate",
    "dropped": "drop",
    "dropping": "drop",
    "beating": "beat",
    "beats": "beat",
    "fevers": "fever",
    "febrile": "fever",
    "hypertensive": "hypertension",
    "hypoxic": "hypoxia",
    "tachycardic": "tachycardia",
    "bradycardic": "bradycardia",
    "aches": "ache",
    "aching": "ache",
    "dizzy": "dizziness",
    "running": "run",
    "took": "take",
    "taken": "take",
    "felt": "feel",
    "feeling": "feel",
}

_stemmer = PorterStemmer()
_WORD_PUNCT_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*|[.,!?;:%°/]+")
_WORD_ONLY_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def normalize_clinical_text(text: str) -> str:
    """NFKC normalization, whitespace collapse, preserving units/decimals."""
    norm = unicodedata.normalize("NFKC", text)
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def simple_lemmatize(token: str) -> str:
    low = token.lower()
    if low in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[low]
    if len(low) > 5 and low.endswith("ies"):
        return low[:-3] + "y"
    if len(low) > 5 and low.endswith("ing"):
        base = low[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            return base[:-1]
        return base
    if len(low) > 4 and low.endswith("ed"):
        return low[:-2]
    if len(low) > 4 and low.endswith("s") and not low.endswith("ss"):
        return low[:-1]
    return low


def inspect_preprocessing(text: str) -> Dict[str, Any]:
    """
    Produces a full step-by-step NLP preprocessing inspection payload:
    normalization, word+punctuation tokenization, stemming vs lemmatization,
    negation-aware stop-word filtering, unigrams/bigrams/trigrams, BoW, and TF-IDF top terms.
    """
    normalized = normalize_clinical_text(text)
    lowered = normalized.lower()
    tokens_with_punct = _WORD_PUNCT_RE.findall(lowered)
    word_tokens = _WORD_ONLY_RE.findall(lowered)

    filtered_tokens = [t for t in word_tokens if t not in MEDICAL_STOPWORDS]
    stems = [_stemmer.stem(t) for t in filtered_tokens]
    lemmas = [simple_lemmatize(t) for t in filtered_tokens]

    unigrams = filtered_tokens
    bigrams = [f"{filtered_tokens[i]}_{filtered_tokens[i+1]}" for i in range(len(filtered_tokens) - 1)]
    trigrams = [
        f"{filtered_tokens[i]}_{filtered_tokens[i+1]}_{filtered_tokens[i+2]}"
        for i in range(len(filtered_tokens) - 2)
    ]

    bow_counts = dict(Counter(filtered_tokens).most_common(20))

    # Build quick BoW & TF-IDF matrix across sentences in input (or single doc fallback)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", normalized) if s.strip()]
    if len(sentences) < 2:
        sentences = [normalized, "normal resting heart rate spo2 ambient temperature clinical guideline"]

    bow_vec = CountVectorizer(ngram_range=(1, 2), stop_words=list(MEDICAL_STOPWORDS))
    bow_mat = bow_vec.fit_transform(sentences)

    tfidf_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words=list(MEDICAL_STOPWORDS))
    tfidf_mat = tfidf_vec.fit_transform(sentences)
    feature_names = tfidf_vec.get_feature_names_out()
    row0 = tfidf_mat[0].toarray().ravel()
    top_idx = sorted(range(len(row0)), key=lambda i: row0[i], reverse=True)[:12]
    tfidf_top = [
        {"term": str(feature_names[i]), "score": round(float(row0[i]), 4)}
        for i in top_idx
        if row0[i] > 0
    ]

    return {
        "original": text,
        "normalized": normalized,
        "tokens_with_punctuation": tokens_with_punct,
        "word_tokens": word_tokens,
        "filtered_tokens": filtered_tokens,
        "preserved_negations": [t for t in word_tokens if t in CLINICAL_NEGATIONS],
        "porter_stems": stems,
        "lemmas": lemmas,
        "ngrams": {
            "unigrams": unigrams[:25],
            "bigrams": bigrams[:20],
            "trigrams": trigrams[:15],
        },
        "bow_frequencies": bow_counts,
        "bow_vocab_size": int(bow_mat.shape[1]),
        "tfidf_top_terms": tfidf_top,
    }
