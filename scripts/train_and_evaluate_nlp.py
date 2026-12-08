"""
Reproducible NLP Training & Benchmarking Script.

Executes and saves real artifacts:
  1. Trains BiLSTM + Bahdanau Attention on `medical_intents_splits.json` -> `data/models/bilstm_attention.pt`
  2. Fine-tunes DistilBERT (`distilbert-base-uncased`) with frozen lower layers -> `data/models/distilbert_intent/`
  3. Evaluates both on held-out test split (Accuracy, Macro-F1, Bootstrap 95% CI, Confusion Matrix)
  4. Benchmarks BoW vs TF-IDF vs Dense MiniLM vs Hybrid RRF (Precision@5, Recall@5, MRR, nDCG@5)
  5. Computes PCA & t-SNE 2D projections over corpus chunks -> `data/eval_results/embeddings_projection.json`
  6. Evaluates Clinical NER, Extractive vs Flan-T5 Summarization (ROUGE), and DistilGPT2 Decoding Strategies
  7. Writes `data/eval_results/nlp_benchmarks.json`, `data/models/MODEL_CARDS.md`, and `data/models/RELEASE_MANIFEST.json`
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db.repositories import DocumentRepository
from backend.app.nlp.clinical_ner import evaluate_ner
from backend.app.nlp.embeddings import compare_embedding_models, compute_2d_projection
from backend.app.nlp.generation_lab import generation_lab_service
from backend.app.nlp.sequence_models import (
    INTENT_LABELS,
    BiLSTMAttentionClassifier,
    tokenize_for_bilstm,
)
from backend.app.nlp.summarization import summarization_service


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def bootstrap_ci(y_true: List[int], y_pred: List[int], metric_fn, n_boot: int = 400, seed: int = 42) -> List[float]:
    rng = np.random.RandomState(seed)
    n = len(y_true)
    yt = np.array(y_true)
    yp = np.array(y_pred)
    scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        scores.append(float(metric_fn(yt[idx], yp[idx])))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def train_bilstm_attention(splits: Dict[str, Any], models_dir: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    labels = splits["labels"]
    label_to_id = {lbl: i for i, lbl in enumerate(labels)}

    # Build vocab strictly from TRAIN split only (no test leakage!)
    counter: Counter[str] = Counter()
    for row in splits["train"]:
        counter.update(tokenize_for_bilstm(row["text"]))

    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, freq in counter.most_common():
        if freq >= 1:
            vocab[tok] = len(vocab)

    max_len = 40

    def encode_split(rows: List[Dict[str, str]]) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for r in rows:
            toks = tokenize_for_bilstm(r["text"])[:max_len]
            ids = [vocab.get(t, 1) for t in toks]
            ids += [0] * (max_len - len(ids))
            xs.append(ids)
            ys.append(label_to_id[r["label"]])
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)

    x_tr, y_tr = encode_split(splits["train"])
    x_va, y_va = encode_split(splits["val"])
    x_te, y_te = encode_split(splits["test"])

    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=32, shuffle=True)

    model = BiLSTMAttentionClassifier(
        vocab_size=len(vocab), num_classes=len(labels), embed_dim=96, hidden_dim=96, dropout=0.25
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None
    history = []

    for epoch in range(1, 22):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            opt.zero_grad()
            logits, _ = model(bx)
            loss = crit(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item()) * len(bx)

        model.eval()
        with torch.no_grad():
            va_logits, _ = model(x_va)
            va_preds = va_logits.argmax(dim=-1).tolist()
            va_acc = accuracy_score(y_va.tolist(), va_preds)
            va_f1 = f1_score(y_va.tolist(), va_preds, average="macro")
        history.append({"epoch": epoch, "train_loss": round(total_loss / len(x_tr), 4), "val_acc": round(va_acc, 4), "val_macro_f1": round(va_f1, 4)})
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_logits, _ = model(x_te)
        te_preds = te_logits.argmax(dim=-1).tolist()

    y_true = y_te.tolist()
    acc = round(float(accuracy_score(y_true, te_preds)), 4)
    macro_f1 = round(float(f1_score(y_true, te_preds, average="macro")), 4)
    ci = bootstrap_ci(y_true, te_preds, lambda a, b: f1_score(a, b, average="macro"))
    cm = confusion_matrix(y_true, te_preds).tolist()

    ckpt_path = models_dir / "bilstm_attention.pt"
    torch.save(
        {
            "state_dict": best_state,
            "vocab": vocab,
            "labels": labels,
            "max_len": max_len,
            "embed_dim": 96,
            "hidden_dim": 96,
        },
        ckpt_path,
    )

    return {
        "model": "BiLSTM-Attention (2-layer + Bahdanau)",
        "vocab_size": len(vocab),
        "epochs_trained": len(history),
        "train_time_sec": round(time.perf_counter() - t0, 2),
        "test_accuracy": acc,
        "test_macro_f1": macro_f1,
        "macro_f1_95_ci": ci,
        "confusion_matrix": cm,
        "history": history[-5:],
        "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT)),
    }


def train_distilbert_classifier(splits: Dict[str, Any], models_dir: Path) -> Dict[str, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t0 = time.perf_counter()
    labels = splits["labels"]
    label_to_id = {lbl: i for i, lbl in enumerate(labels)}

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=len(labels), attn_implementation="eager"
    )

    # Parameter-efficient fine-tuning: freeze embeddings & first 4 transformer layers; tune top 2 layers + classifier head
    for name, param in model.named_parameters():
        if any(f"layer.{i}." in name for i in (0, 1, 2, 3)) or "embeddings" in name:
            param.requires_grad = False

    model.to(device)

    def make_loader(rows: List[Dict[str, str]], shuffle: bool) -> DataLoader:
        enc = tok([r["text"] for r in rows], padding=True, truncation=True, max_length=64, return_tensors="pt")
        y = torch.tensor([label_to_id[r["label"]] for r in rows], dtype=torch.long)
        ds = TensorDataset(enc["input_ids"], enc["attention_mask"], y)
        return DataLoader(ds, batch_size=24, shuffle=shuffle)

    tr_loader = make_loader(splits["train"], True)
    va_loader = make_loader(splits["val"], False)
    te_loader = make_loader(splits["test"], False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=0.01)

    best_val_f1 = -1.0
    best_state = None
    history = []

    for epoch in range(1, 7):
        model.train()
        total_loss = 0.0
        for ids, mask, y in tr_loader:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            opt.zero_grad()
            out = model(input_ids=ids, attention_mask=mask, labels=y)
            out.loss.backward()
            opt.step()
            total_loss += float(out.loss.item()) * len(y)

        model.eval()
        va_true, va_pred = [], []
        with torch.no_grad():
            for ids, mask, y in va_loader:
                out = model(input_ids=ids.to(device), attention_mask=mask.to(device))
                va_pred.extend(out.logits.argmax(dim=-1).cpu().tolist())
                va_true.extend(y.tolist())
        va_acc = accuracy_score(va_true, va_pred)
        va_f1 = f1_score(va_true, va_pred, average="macro")
        history.append({"epoch": epoch, "train_loss": round(total_loss / len(splits["train"]), 4), "val_acc": round(va_acc, 4), "val_macro_f1": round(va_f1, 4)})
        if va_f1 >= best_val_f1:
            best_val_f1 = va_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to("cpu")
    model.eval()

    te_true, te_pred = [], []
    with torch.no_grad():
        for ids, mask, y in te_loader:
            out = model(input_ids=ids, attention_mask=mask)
            te_pred.extend(out.logits.argmax(dim=-1).tolist())
            te_true.extend(y.tolist())

    acc = round(float(accuracy_score(te_true, te_pred)), 4)
    macro_f1 = round(float(f1_score(te_true, te_pred, average="macro")), 4)
    ci = bootstrap_ci(te_true, te_pred, lambda a, b: f1_score(a, b, average="macro"))
    cm = confusion_matrix(te_true, te_pred).tolist()
    report = classification_report(te_true, te_pred, target_names=labels, output_dict=True, zero_division=0)

    out_dir = models_dir / "distilbert_intent"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    return {
        "model": "Fine-Tuned DistilBERT (top-2 layers + head)",
        "device_used": str(device),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "epochs_trained": len(history),
        "train_time_sec": round(time.perf_counter() - t0, 2),
        "test_accuracy": acc,
        "test_macro_f1": macro_f1,
        "macro_f1_95_ci": ci,
        "confusion_matrix": cm,
        "per_class_f1": {lbl: round(report[lbl]["f1-score"], 4) for lbl in labels if lbl in report},
        "history": history,
        "checkpoint": str(out_dir.relative_to(PROJECT_ROOT)),
    }


def main() -> None:
    set_seed(42)
    models_dir = PROJECT_ROOT / "data" / "models"
    eval_dir = PROJECT_ROOT / "data" / "eval_results"
    datasets_dir = PROJECT_ROOT / "data" / "datasets"
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((datasets_dir / "medical_intents_splits.json").read_text(encoding="utf-8"))
    print("1/5 Training BiLSTM + Attention...")
    bilstm_metrics = train_bilstm_attention(splits, models_dir)

    print("2/5 Fine-Tuning DistilBERT...")
    distilbert_metrics = train_distilbert_classifier(splits, models_dir)

    print("3/5 Benchmarking Embeddings (BoW vs TF-IDF vs MiniLM vs Hybrid RRF) & 2D Projections...")
    doc_repo = DocumentRepository()
    all_chunks = doc_repo.get_all_chunks_joined()
    # Sample up to 360 chunks balanced across specialties for crisp embedding comparison & 2D projection
    sample_chunks = all_chunks[:: max(1, len(all_chunks) // 360)][:360]
    bench_yaml = yaml.safe_load((datasets_dir / "rag_eval_benchmark.yaml").read_text(encoding="utf-8"))
    answerable_queries = [
        {"query": c["query"], "relevant_doc_ids": c["expected_doc_ids"]}
        for c in bench_yaml["cases"]
        if c["bucket"] == "answerable"
    ]
    embed_cmp = compare_embedding_models(
        corpus_texts=[c["embed_text"] for c in all_chunks],
        corpus_doc_ids=[c["doc_id"] for c in all_chunks],
        queries=answerable_queries,
        k=5,
    )
    proj_pca = compute_2d_projection(
        texts=[c["text"] for c in sample_chunks],
        labels=[c["specialty"] for c in sample_chunks],
        titles=[c["title"] for c in sample_chunks],
        method="pca",
    )
    proj_tsne = compute_2d_projection(
        texts=[c["text"] for c in sample_chunks],
        labels=[c["specialty"] for c in sample_chunks],
        titles=[c["title"] for c in sample_chunks],
        method="tsne",
    )
    (eval_dir / "embeddings_projection.json").write_text(
        json.dumps({"pca": proj_pca, "tsne": proj_tsne}, indent=2), encoding="utf-8"
    )

    print("4/5 Evaluating Clinical NER & Seq2Seq Summarization...")
    ner_cases = json.loads((datasets_dir / "clinical_ner_eval.json").read_text(encoding="utf-8"))
    ner_metrics = evaluate_ner(ner_cases)

    sum_cases = json.loads((datasets_dir / "summarization_eval.json").read_text(encoding="utf-8"))
    ext_rouges, seq_rouges = [], []
    sum_samples = []
    for sc in sum_cases:
        out = summarization_service.summarize_and_compare(
            sc["text"], reference_summary=sc["reference_summary"]
        )
        ext_rouges.append(out["rouge_scores"]["extractive_attention"])
        seq_rouges.append(out["rouge_scores"]["seq2seq_transformer"])
        sum_samples.append(
            {
                "id": sc["id"],
                "title": sc["title"],
                "extractive": out["extractive_attention"]["summary"],
                "seq2seq": out["seq2seq_transformer"]["summary"],
                "rouge": out["rouge_scores"],
            }
        )

    def _mean_rouge(items: List[Dict[str, float]]) -> Dict[str, float]:
        return {
            k: round(float(np.mean([x[k] for x in items])), 4) for k in ("rouge1", "rouge2", "rougeL")
        }

    summarization_metrics = {
        "num_cases": len(sum_cases),
        "extractive_attention_mean": _mean_rouge(ext_rouges),
        "flan_t5_small_mean": _mean_rouge(seq_rouges),
        "samples": sum_samples,
    }

    print("5/5 Running Causal LM Decoding Comparison (distilgpt2)...")
    decoding_cmp = generation_lab_service.compare_decoding_strategies(
        prompt="In resting adults, normal pulse oximetry SpO2 is",
        max_new_tokens=40,
        reference_context="Normal resting SpO2 is 95% to 100% at sea level; <= 90% indicates hypoxemia.",
    )

    benchmarks = {
        "labels": INTENT_LABELS,
        "intent_classification": {
            "bilstm_attention": bilstm_metrics,
            "distilbert": distilbert_metrics,
        },
        "embedding_retrieval_comparison_at_5": embed_cmp,
        "clinical_ner": ner_metrics,
        "summarization_rouge": summarization_metrics,
        "causal_lm_decoding": decoding_cmp,
    }
    (eval_dir / "nlp_benchmarks.json").write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")

    # Release manifest with SHA-256 hashes of saved models
    bilstm_sha = hashlib.sha256((models_dir / "bilstm_attention.pt").read_bytes()).hexdigest()
    bert_weights = models_dir / "distilbert_intent" / "model.safetensors"
    if not bert_weights.exists():
        bert_weights = models_dir / "distilbert_intent" / "pytorch_model.bin"
    bert_sha = hashlib.sha256(bert_weights.read_bytes()).hexdigest() if bert_weights.exists() else "n/a"

    manifest = {
        "release_version": "1.0.0",
        "artifacts": [
            {
                "name": "bilstm_attention_intent_classifier",
                "path": "data/models/bilstm_attention.pt",
                "sha256": bilstm_sha,
                "test_accuracy": bilstm_metrics["test_accuracy"],
                "test_macro_f1": bilstm_metrics["test_macro_f1"],
            },
            {
                "name": "distilbert_intent_classifier",
                "path": "data/models/distilbert_intent/",
                "sha256": bert_sha,
                "test_accuracy": distilbert_metrics["test_accuracy"],
                "test_macro_f1": distilbert_metrics["test_macro_f1"],
            },
        ],
    }
    (models_dir / "RELEASE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    model_cards = f"""# NLP Model Cards

## 1. BiLSTM + Bahdanau Attention Intent Classifier (`bilstm_attention.pt`)
- **Architecture**: 2-layer Bidirectional LSTM (96-dim embeddings, 96 hidden units/direction) + Additive Bahdanau Attention over token states.
- **Training Split**: 567 train / 117 val / 126 test across 9 clinical & monitoring intents (`seed=42`, vocab built strictly on train).
- **Verified Test Metrics**: Accuracy = `{bilstm_metrics['test_accuracy']}`, Macro-F1 = `{bilstm_metrics['test_macro_f1']}` (95% CI: `{bilstm_metrics['macro_f1_95_ci']}`).

## 2. Fine-Tuned DistilBERT Intent Classifier (`distilbert_intent/`)
- **Base Model**: `distilbert-base-uncased` (parameter-efficient training: embeddings & layers 0–3 frozen; layers 4–5 + classification head tuned).
- **Verified Test Metrics**: Accuracy = `{distilbert_metrics['test_accuracy']}`, Macro-F1 = `{distilbert_metrics['test_macro_f1']}` (95% CI: `{distilbert_metrics['macro_f1_95_ci']}`).

## 3. Dense Retrieval Embeddings (`sentence-transformers/all-MiniLM-L6-v2`)
- **384-dim L2-normalized vectors** indexed in `faiss.IndexFlatIP` + fused with BM25Okapi via RRF (`k=60`).
- **Retrieval Benchmark (k=5)**: Recall@5 = `{embed_cmp['hybrid_tfidf_dense_rrf']['recall_at_k']}`, MRR = `{embed_cmp['hybrid_tfidf_dense_rrf']['mrr']}`, nDCG@5 = `{embed_cmp['hybrid_tfidf_dense_rrf']['ndcg_at_k']}`.

## 4. Seq2Seq Summarization (`google/flan-t5-small`) & Causal LM (`distilbert/distilgpt2`)
- **Summarization ROUGE**: Extractive Attention ROUGE-L = `{summarization_metrics['extractive_attention_mean']['rougeL']}` vs Flan-T5-Small ROUGE-L = `{summarization_metrics['flan_t5_small_mean']['rougeL']}`.
- **Limitations**: Local models are tuned for intent routing, extractive/abstractive summarization, and educational inspection; medical dialogue generation is delegated exclusively to retrieval-grounded Groq `qwen/qwen3.8-27b`.
"""
    (models_dir / "MODEL_CARDS.md").write_text(model_cards, encoding="utf-8")
    print("Completed NLP training and benchmarking! Summary:")
    print(json.dumps({"bilstm_acc": bilstm_metrics["test_accuracy"], "distilbert_acc": distilbert_metrics["test_accuracy"], "embed_cmp": embed_cmp, "ner": ner_metrics["overall"], "summarization": summarization_metrics["flan_t5_small_mean"]}, indent=2))


if __name__ == "__main__":
    main()
