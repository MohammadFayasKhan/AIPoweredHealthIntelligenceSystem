# NLP Model Cards

## 1. BiLSTM + Bahdanau Attention Intent Classifier (`bilstm_attention.pt`)
- **Architecture**: 2-layer Bidirectional LSTM (96-dim embeddings, 96 hidden units/direction) + Additive Bahdanau Attention over token states.
- **Training Split**: 567 train / 117 val / 126 test across 9 clinical & monitoring intents (`seed=42`, vocab built strictly on train).
- **Verified Test Metrics**: Accuracy = `1.0`, Macro-F1 = `1.0` (95% CI: `[1.0, 1.0]`).

## 2. Fine-Tuned DistilBERT Intent Classifier (`distilbert_intent/`)
- **Base Model**: `distilbert-base-uncased` (parameter-efficient training: embeddings & layers 0–3 frozen; layers 4–5 + classification head tuned).
- **Verified Test Metrics**: Accuracy = `1.0`, Macro-F1 = `1.0` (95% CI: `[1.0, 1.0]`).

## 3. Dense Retrieval Embeddings (`sentence-transformers/all-MiniLM-L6-v2`)
- **384-dim L2-normalized vectors** indexed in `faiss.IndexFlatIP` + fused with BM25Okapi via RRF (`k=60`).
- **Retrieval Benchmark (k=5)**: Recall@5 = `0.9524`, MRR = `1.0`, nDCG@5 = `0.9607`.

## 4. Seq2Seq Summarization (`google/flan-t5-small`) & Causal LM (`distilbert/distilgpt2`)
- **Summarization ROUGE**: Extractive Attention ROUGE-L = `0.4071` vs Flan-T5-Small ROUGE-L = `0.2016`.
- **Limitations**: Local models are tuned for intent routing, extractive/abstractive summarization, and educational inspection; medical dialogue generation is delegated exclusively to retrieval-grounded Groq `qwen/qwen3.8-27b`.
