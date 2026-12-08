"""
Hybrid Lexical (BM25Okapi) + Dense Semantic (FAISS) Retriever with Reciprocal Rank Fusion (RRF),
metadata filtering, medical abbreviation expansion, and lexical-semantic reranking.
"""

from __future__ import annotations

import re
import threading
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi

from backend.app.config import settings
from backend.app.db.repositories import DocumentRepository
from backend.app.nlp.embeddings import embedding_service
from backend.app.rag.vector_store import FaissVectorStore, faiss_store

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

# Conservative additive medical abbreviation glossary (avoids ambiguous 2-letter acronyms)
MEDICAL_EXPANSIONS: Dict[str, str] = {
    "spo2": "oxygen saturation pulse oximetry hypoxemia",
    "hr": "heart rate pulse tachycardia bradycardia",
    "bpm": "beats per minute heart rate",
    "bp": "blood pressure hypertension",
    "htn": "hypertension high blood pressure",
    "tb": "tuberculosis",
    "copd": "chronic obstructive pulmonary disease",
    "ari": "acute respiratory infection",
    "ors": "oral rehydration salts",
    "cvd": "cardiovascular disease",
    "acs": "acute coronary syndrome",
    "mi": "myocardial infarction",
    "temp": "temperature fever hypothermia",
    "ir": "infrared thermometry skin surface temperature",
}


def tokenize_medical(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def expand_medical_query(query: str) -> str:
    tokens = tokenize_medical(query)
    additions: List[str] = []
    for tok in tokens:
        if tok in MEDICAL_EXPANSIONS:
            additions.append(MEDICAL_EXPANSIONS[tok])
    if not additions:
        return query
    return f"{query} {' '.join(additions)}"


class HybridRetriever:
    """Combines FAISS dense cosine similarity and BM25Okapi via Reciprocal Rank Fusion."""

    def __init__(
        self,
        vector_store: FaissVectorStore | None = None,
        doc_repo: DocumentRepository | None = None,
    ) -> None:
        self.vector_store = vector_store or faiss_store
        self.doc_repo = doc_repo or DocumentRepository()
        self._lock = threading.RLock()
        self._bm25: Optional[BM25Okapi] = None
        self._chunks_by_id: Dict[str, Dict[str, Any]] = {}
        self._bm25_chunk_ids: List[str] = []

    def refresh_bm25(self) -> int:
        chunks = self.doc_repo.get_all_chunks_joined()
        with self._lock:
            self._chunks_by_id = {c["chunk_id"]: c for c in chunks}
            self._bm25_chunk_ids = [c["chunk_id"] for c in chunks]
            if chunks:
                tokenized = [tokenize_medical(c["embed_text"]) for c in chunks]
                self._bm25 = BM25Okapi(tokenized)
            else:
                self._bm25 = None
            return len(chunks)

    def _ensure_loaded(self) -> None:
        with self._lock:
            if not self.vector_store.is_loaded:
                loaded = self.vector_store.load_from_disk()
                if not loaded:
                    self.vector_store.rebuild_from_sqlite()
            if self._bm25 is None:
                self.refresh_bm25()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        specialty: Optional[str] = None,
        doc_category: Optional[str] = None,
        doc_id: Optional[str] = None,
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        self._ensure_loaded()
        expanded_query = expand_medical_query(query)
        q_tokens = tokenize_medical(expanded_query)

        with self._lock:
            if not self._chunks_by_id:
                return []

            dense_k = max(settings.RAG_TOP_K_DENSE, top_k * 3)
            bm25_k = max(settings.RAG_TOP_K_BM25, top_k * 3)

            q_vec = embedding_service.encode_query(query)
            dense_hits = self.vector_store.search(q_vec, top_k=dense_k)

            bm25_hits: List[tuple[str, float]] = []
            if self._bm25 is not None and q_tokens:
                raw_scores = self._bm25.get_scores(q_tokens)
                ranked_idx = sorted(range(len(raw_scores)), key=lambda i: raw_scores[i], reverse=True)[:bm25_k]
                bm25_hits = [(self._bm25_chunk_ids[i], float(raw_scores[i])) for i in ranked_idx if raw_scores[i] > 0]

            dense_map = {cid: score for cid, score in dense_hits}
            bm25_map = {cid: score for cid, score in bm25_hits}

            rrf_scores: Dict[str, float] = {}
            for rank, (cid, _) in enumerate(dense_hits, start=1):
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            for rank, (cid, _) in enumerate(bm25_hits, start=1):
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

            # Apply metadata filters & compute combined rerank score
            query_terms = set(tokenize_medical(query))
            candidates: List[Dict[str, Any]] = []
            max_bm25 = max((s for _, s in bm25_hits), default=1.0) or 1.0

            for cid, rrf_val in rrf_scores.items():
                chunk = self._chunks_by_id.get(cid)
                if not chunk:
                    continue
                if specialty and chunk["specialty"].lower() != specialty.lower():
                    continue
                if doc_category and chunk["doc_category"].lower() != doc_category.lower():
                    continue
                if doc_id and chunk["doc_id"] != doc_id:
                    continue

                d_score = max(0.0, dense_map.get(cid, 0.0))
                b_norm = max(0.0, bm25_map.get(cid, 0.0)) / max_bm25
                chunk_terms = set(tokenize_medical(chunk["text"] + " " + chunk["section_path"]))
                exact_overlap = len(query_terms & chunk_terms) / max(1, len(query_terms))
                # Rerank score blends semantic cosine (60%), normalized BM25 (25%), exact token overlap (15%)
                rerank = round(0.60 * d_score + 0.25 * b_norm + 0.15 * exact_overlap, 4)

                candidates.append(
                    {
                        "chunk_id": cid,
                        "doc_id": chunk["doc_id"],
                        "title": chunk["title"],
                        "publisher": chunk["publisher"],
                        "specialty": chunk["specialty"],
                        "doc_category": chunk["doc_category"],
                        "version": chunk["version"],
                        "license": chunk["license"],
                        "section_path": chunk["section_path"],
                        "page_start": chunk["page_start"],
                        "page_end": chunk["page_end"],
                        "dense_score": round(d_score, 4),
                        "bm25_score": round(bm25_map.get(cid, 0.0), 4),
                        "rrf_score": round(rrf_val, 5),
                        "rerank_score": rerank,
                        "text": chunk["text"],
                    }
                )

            candidates.sort(key=lambda x: (x["rerank_score"], x["rrf_score"]), reverse=True)
            top = candidates[:top_k]
            for idx, item in enumerate(top, start=1):
                item["marker"] = f"C{idx}"
            return top


hybrid_retriever = HybridRetriever()
