# Datasets Provenance, Schemas, and Licensing

## 1. Curated Medical Knowledge Base (`data/corpus/`)
- **Clinical Guidelines (9 MoHFW / WHO India Standard Treatment Guidelines)**:
  - Extracted from pre-chunked public health guidelines in `medic-guidelines-rag-main/data/chunks/` (`cardiovascular-diseases`, `hypertension-quick-ref`, `respiratory-medicine`, `critical-care`, `dengue`, `malaria`, `tb-standards`, `npcdcs-manual`, `ari-children-quick-ref`).
  - License: Government of India public health advisory / WHO India educational dissemination.
  - Cleaning applied during ingestion: removal of non-clinical front-cover/participant sections and correction of OCR homoglyph `1ooo0` -> `10000`.
- **Vital Signs Monitoring Reference (`data/corpus/sample_uploads/vital_signs_monitoring_reference.md`)**:
  - Educational compilation of WHO pulse oximetry principles, resting heart rate ranges, ambient thermal comfort bounds, and non-contact IR skin thermometry limitations.

## 2. Intent Classification Dataset (`medical_intents_splits.json`)
- **Task**: 9-class healthcare assistant intent & safety routing (`query_current_vitals`, `analyze_vital_trends`, `interpret_measurement`, `clinical_guideline_lookup`, `summarize_document`, `check_alerts_status`, `device_diagnostics`, `personalized_diagnosis_request`, `medical_emergency_escalation`).
- **Size**: 810 curated sentences (90 per class), strictly split **70% train (567) / 15% val (117) / 15% test (126)** using deterministic seed `42` prior to vocabulary construction or tokenization.

## 3. Clinical NER Evaluation (`clinical_ner_eval.json`)
- **Categories**: `SYMPTOM`, `CONDITION`, `MEDICATION`, `MEASUREMENT`, `PROCEDURE`.
- **Format**: Character-offset spans `(start, end, label)` verified against exact substrings.

## 4. Summarization Evaluation (`summarization_eval.json`)
- **Task**: Clinical guideline summarization evaluated with ROUGE-1, ROUGE-2, and ROUGE-L F-measure.

## 5. RAG & Safety Evaluation Benchmark (`rag_eval_benchmark.yaml`)
- **Size**: 30 cases across 4 buckets: `answerable` (14), `emergency` (6), `personalized_refusal` (5), `unanswerable` (5).
