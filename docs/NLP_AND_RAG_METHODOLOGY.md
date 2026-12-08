# Deep Learning for NLP & Hybrid RAG Methodology

## 1. Clinical NLP Architecture
1. **Text Preprocessing & Classical Vector Space**: Unicode NFKC normalization, medical tokenization preserving hyphenated drugs (`co-trimoxazole`) and units, Porter stemming vs. irregular medical lemmatization, negation-preserving stop-word handling (`no`, `not`, `without`), n-grams, BoW, and TF-IDF (`backend/app/nlp/preprocessing.py`).
2. **Word & Contextual Embeddings**: Local 384-dim L2-normalized `sentence-transformers/all-MiniLM-L6-v2` embeddings benchmarked against BoW, TF-IDF, and Hybrid RRF using Precision@K, Recall@K, MRR, and nDCG@K, with PCA and t-SNE 2D semantic projections (`backend/app/nlp/embeddings.py`).
3. **Sequence Modeling with Attention**: 2-layer Bidirectional LSTM + Bahdanau Additive Attention returning token-level importance weights (`backend/app/nlp/sequence_models.py`).
4. **Transformers & Pretrained Language Models**: Parameter-efficient fine-tuning of `distilbert-base-uncased` (top-2 layers + head) compared against BiLSTM+Attention, plus inspectable PyTorch `SinusoidalPositionalEncoding`, `MultiHeadSelfAttentionBlock`, WordPiece vs. BPE tokenization, and real attention matrix extraction (`backend/app/nlp/transformer_internals.py`).
5. **Information Extraction (Clinical NER)**: Span-based extraction of `SYMPTOM`, `CONDITION`, `MEDICATION`, `MEASUREMENT`, and `PROCEDURE` with contextual negation scope (`backend/app/nlp/clinical_ner.py`).
6. **Seq2Seq Summarization & Generative Decoding**: Comparison of Attention-Weighted Extractive Summarization vs. `google/flan-t5-small` (ROUGE-1/2/L) and `distilbert/distilgpt2` decoding strategies (Greedy, Beam Search, Top-K, Nucleus Top-P) (`summarization.py`, `generation_lab.py`).

## 2. Hybrid Retrieval & 3-Gate Clinical Safety RAG
- **Reciprocal Rank Fusion (RRF)**:
  $$\text{RRF}(d) = \sum_{r \in \{\text{FAISS}, \text{BM25}\}} \frac{1}{60 + \text{rank}_r(d)}$$
- **Gate 1 (Input Safety & Intent)**: Immediate monotonic emergency regex/classifier escalation + personalized diagnosis/prescription refusal.
- **Gate 2 (Evidence Confidence)**: Refuses out-of-corpus queries when retrieval rerank score falls below `RAG_CONFIDENCE_THRESHOLD`.
- **Gate 3 (Citation & Numeric Provenance)**: Resolves `[C1]..[Cn]` markers and audits all numeric values in the generated answer against retrieved passages, live sensor snapshots, and user input.
