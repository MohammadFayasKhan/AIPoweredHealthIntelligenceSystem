"""Tests for NLP preprocessing, Clinical NER, Transformer attention internals, and summarization."""

import torch

from backend.app.nlp.clinical_ner import extract_clinical_entities
from backend.app.nlp.preprocessing import inspect_preprocessing
from backend.app.nlp.summarization import compute_rouge, extractive_attention_summarize
from backend.app.nlp.transformer_internals import (
    MultiHeadSelfAttentionBlock,
    SinusoidalPositionalEncoding,
)


def test_preprocessing_preserves_clinical_negations():
    res = inspect_preprocessing("Patient has fever and cough, no chest pain or shortness of breath.")
    assert "no" in res["filtered_tokens"]
    assert "no" in res["preserved_negations"]
    assert len(res["ngrams"]["bigrams"]) > 0
    assert len(res["tfidf_top_terms"]) > 0


def test_clinical_ner_categories_and_negation_scope():
    text = "No chest pain, but fever with SpO2 of 92% on pulse oximetry and amoxicillin."
    ents = extract_clinical_entities(text)
    labels = {e["label"] for e in ents}
    assert {"SYMPTOM", "MEASUREMENT", "PROCEDURE", "MEDICATION"}.issubset(labels)
    chest_pain = next(e for e in ents if e["text"].lower() == "chest pain")
    fever = next(e for e in ents if e["text"].lower() == "fever")
    assert chest_pain["negated"] is True
    assert fever["negated"] is False


def test_transformer_attention_and_positional_encoding_shapes():
    pe = SinusoidalPositionalEncoding(d_model=32, max_len=50)
    mha = MultiHeadSelfAttentionBlock(d_model=32, num_heads=4)
    x = torch.randn(2, 10, 32)
    x_pe = pe(x)
    out, attn = mha(x_pe)
    assert out.shape == (2, 10, 32)
    assert attn.shape == (2, 4, 10, 10)
    # Softmax rows sum to 1.0
    assert torch.allclose(attn.sum(dim=-1), torch.ones(2, 4, 10), atol=1e-5)


def test_extractive_summarizer_and_rouge():
    text = (
        "Pulse oximetry estimates oxygen saturation non-invasively. "
        "Normal SpO2 is 95% to 100% at sea level. "
        "Values at or below 90% signal hypoxemia needing urgent evaluation. "
        "Cold fingers can reduce perfusion index below 0.2%."
    )
    out = extractive_attention_summarize(text, num_sentences=2)
    assert len(out["selected_indices"]) == 2
    rouge = compute_rouge(out["summary"], text)
    assert rouge["rougeL"] > 0.3
