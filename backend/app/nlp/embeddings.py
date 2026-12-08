"""
Contextual Transformer Embeddings (`sentence-transformers/all-MiniLM-L6-v2`),
retrieval representation comparison (BoW vs TF-IDF vs BM25 vs Dense vs Hybrid RRF),
and PCA / t-SNE 2D semantic space projection for visualization.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity

from backend.app.config import settings

logger = logging.getLogger("health_monitor.nlp.embeddings")


class EmbeddingService:
    """Lazy-loaded thread-safe SentenceTransformer encoder producing L2-normalized float32 vectors."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME
        self._lock = threading.RLock()
        self._model = None
        self._dim = 384

    def _load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model %s ...", self.model_name)
        self._model = SentenceTransformer(self.model_name, device="cpu")
        dim_fn = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension", None
        )
        self._dim = int((dim_fn() if dim_fn else None) or 384)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def dimension(self) -> int:
        if self._model is not None:
            return self._dim
        return 384

    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        with self._lock:
            self._load()
            assert self._model is not None
            vecs = self._model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype="float32")

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_texts([query], batch_size=1)[0]


embedding_service = EmbeddingService()


def compute_retrieval_metrics(
    ranked_doc_ids: List[str], relevant_doc_ids: set[str], k: int = 5
) -> Dict[str, float]:
    """Computes document-level Precision@K, Recall@K, MRR, and nDCG@K (bounded in [0, 1])."""
    unique_ranked: List[str] = []
    seen: set[str] = set()
    for d in ranked_doc_ids:
        if d not in seen:
            seen.add(d)
            unique_ranked.append(d)

    top_k = unique_ranked[:k]
    hits = [1 if d in relevant_doc_ids else 0 for d in top_k]
    precision = sum(hits) / max(1, len(top_k))
    recall = sum(hits) / max(1, len(relevant_doc_ids))

    mrr = 0.0
    for idx, d in enumerate(unique_ranked, start=1):
        if d in relevant_doc_ids:
            mrr = 1.0 / idx
            break

    dcg = sum(h / math.log2(idx + 1) for idx, h in enumerate(hits, start=1))
    ideal_hits = [1] * min(len(relevant_doc_ids), k)
    idcg = sum(h / math.log2(idx + 1) for idx, h in enumerate(ideal_hits, start=1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "mrr": mrr,
        "ndcg_at_k": ndcg,
    }


def compare_embedding_models(
    corpus_texts: List[str],
    corpus_doc_ids: List[str],
    queries: List[Dict[str, Any]],
    k: int = 5,
) -> Dict[str, Dict[str, float]]:
    """
    Compares BoW Cosine, TF-IDF Cosine, Dense MiniLM Embeddings, and Hybrid RRF
    across `queries` (each having `query` and `relevant_doc_ids`).
    """
    bow_vec = CountVectorizer(stop_words="english")
    bow_mat = bow_vec.fit_transform(corpus_texts)

    tfidf_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_mat = tfidf_vec.fit_transform(corpus_texts)

    dense_mat = embedding_service.encode_texts(corpus_texts, batch_size=32)

    totals: Dict[str, Dict[str, List[float]]] = {
        method: {"precision_at_k": [], "recall_at_k": [], "mrr": [], "ndcg_at_k": []}
        for method in ("bow_cosine", "tfidf_cosine", "dense_minilm", "hybrid_tfidf_dense_rrf")
    }

    for q in queries:
        q_text = q["query"]
        rel = set(q["relevant_doc_ids"])

        # BoW
        q_bow = bow_vec.transform([q_text])
        bow_sim = cosine_similarity(q_bow, bow_mat).ravel()
        bow_rank = [corpus_doc_ids[i] for i in np.argsort(-bow_sim)]

        # TF-IDF
        q_tfidf = tfidf_vec.transform([q_text])
        tf_sim = cosine_similarity(q_tfidf, tfidf_mat).ravel()
        tf_rank = [corpus_doc_ids[i] for i in np.argsort(-tf_sim)]

        # Dense MiniLM
        q_dense = embedding_service.encode_query(q_text).reshape(1, -1)
        d_sim = (q_dense @ dense_mat.T).ravel()
        dense_rank = [corpus_doc_ids[i] for i in np.argsort(-d_sim)]

        # Hybrid RRF (TF-IDF + Dense)
        rrf_scores: Dict[int, float] = {}
        for r, idx in enumerate(np.argsort(-tf_sim)[:25], start=1):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (60 + r)
        for r, idx in enumerate(np.argsort(-d_sim)[:25], start=1):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (60 + r)
        hyb_idx = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)
        hyb_rank = [corpus_doc_ids[i] for i in hyb_idx]

        for name, ranking in (
            ("bow_cosine", bow_rank),
            ("tfidf_cosine", tf_rank),
            ("dense_minilm", dense_rank),
            ("hybrid_tfidf_dense_rrf", hyb_rank),
        ):
            m = compute_retrieval_metrics(ranking, rel, k=k)
            for mk, mv in m.items():
                totals[name][mk].append(mv)

    summary: Dict[str, Dict[str, float]] = {}
    for method, metric_lists in totals.items():
        summary[method] = {
            mk: round(float(np.mean(vals)), 4) if vals else 0.0
            for mk, vals in metric_lists.items()
        }
    return summary


def compute_2d_projection(
    texts: List[str],
    labels: List[str],
    titles: Optional[List[str]] = None,
    method: str = "pca",
    seed: int = 42,
) -> Dict[str, Any]:
    """Projects dense MiniLM embeddings into 2D using PCA or t-SNE for visualization."""
    if len(texts) < 3:
        return {"method": method, "points": [], "explained_variance": []}

    vecs = embedding_service.encode_texts(texts, batch_size=32)
    pca = PCA(n_components=2, random_state=seed)
    pca_coords = pca.fit_transform(vecs)

    if method == "tsne" and len(texts) >= 6:
        perp = min(15, max(2, len(texts) // 3))
        tsne = TSNE(n_components=2, perplexity=perp, random_state=seed, init="pca", learning_rate="auto")
        coords = tsne.fit_transform(vecs)
        explained = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    else:
        coords = pca_coords
        explained = [round(float(v), 4) for v in pca.explained_variance_ratio_]

    points = []
    for i, (x, y) in enumerate(coords):
        points.append(
            {
                "x": round(float(x), 4),
                "y": round(float(y), 4),
                "label": labels[i],
                "title": titles[i] if titles and i < len(titles) else labels[i],
                "snippet": texts[i][:110],
            }
        )
    return {
        "method": method,
        "count": len(points),
        "explained_variance_pca": explained,
        "points": points,
    }
