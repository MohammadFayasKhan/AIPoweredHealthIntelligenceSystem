"""
Local FAISS vector index (`IndexFlatIP` over L2-normalized dense embeddings)
persisted alongside JSON ID metadata and synchronized with SQLite `document_chunks`.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import faiss
import numpy as np

from backend.app.config import settings
from backend.app.db.repositories import DocumentRepository
from backend.app.nlp.embeddings import embedding_service

logger = logging.getLogger("health_monitor.rag.vector_store")


class FaissVectorStore:
    """Thread-safe local FAISS dense index backed by SQLite chunk metadata."""

    def __init__(
        self,
        index_path: Path | None = None,
        meta_path: Path | None = None,
        doc_repo: DocumentRepository | None = None,
    ) -> None:
        self.index_path = index_path or settings.faiss_index_file
        self.meta_path = meta_path or settings.faiss_meta_file
        self.doc_repo = doc_repo or DocumentRepository()
        self._lock = threading.RLock()
        self._index: Optional[faiss.IndexFlatIP] = None
        self._chunk_ids: List[str] = []

    @property
    def is_loaded(self) -> bool:
        return self._index is not None

    @property
    def total_vectors(self) -> int:
        with self._lock:
            return int(self._index.ntotal) if self._index is not None else 0

    def load_from_disk(self) -> bool:
        with self._lock:
            if self.index_path.exists() and self.meta_path.exists():
                self._index = faiss.read_index(str(self.index_path))
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self._chunk_ids = list(meta.get("chunk_ids", []))
                logger.info(
                    "Loaded FAISS index (%d vectors) from %s",
                    self._index.ntotal,
                    self.index_path,
                )
                return True
            return False

    def rebuild_from_sqlite(
        self,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> int:
        """Embeds all chunks stored in SQLite and persists a fresh FAISS IndexFlatIP."""
        chunks = self.doc_repo.get_all_chunks_joined()
        with self._lock:
            dim = embedding_service.dimension
            index = faiss.IndexFlatIP(dim)
            if not chunks:
                self._index = index
                self._chunk_ids = []
                self._persist()
                if progress_cb:
                    progress_cb(0, 0)
                return 0

            texts = [c["embed_text"] for c in chunks]
            total = len(texts)
            if progress_cb:
                parts = []
                batch_sz = 64
                for start in range(0, total, batch_sz):
                    batch = texts[start : start + batch_sz]
                    parts.append(embedding_service.encode_texts(batch, batch_size=batch_sz))
                    progress_cb(min(start + len(batch), total), total)
                vecs = np.vstack(parts) if parts else np.empty((0, dim), dtype="float32")
            else:
                vecs = embedding_service.encode_texts(texts, batch_size=64)
            vecs = np.ascontiguousarray(vecs, dtype="float32")
            index.add(vecs)

            self._index = index
            self._chunk_ids = [c["chunk_id"] for c in chunks]
            self.doc_repo.update_faiss_ids([(i, cid) for i, cid in enumerate(self._chunk_ids)])
            self._persist()
            logger.info("Rebuilt FAISS IndexFlatIP with %d vectors (dim=%d)", len(self._chunk_ids), dim)
            return len(self._chunk_ids)

    def add_document_chunks(
        self,
        chunks: List[Dict[str, Any]],
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> int:
        """Incrementally embeds and appends newly uploaded chunks onto an existing FAISS index."""
        if not chunks:
            return self.total_vectors
        with self._lock:
            if self._index is None or len(self._chunk_ids) != int(self._index.ntotal):
                return self.rebuild_from_sqlite(progress_cb=progress_cb)
            new_cids = {c["chunk_id"] for c in chunks}
            if any(cid in new_cids for cid in self._chunk_ids):
                return self.rebuild_from_sqlite(progress_cb=progress_cb)

            texts = [c["embed_text"] for c in chunks]
            total = len(texts)
            parts = []
            batch_sz = 32
            for start in range(0, total, batch_sz):
                batch = texts[start : start + batch_sz]
                parts.append(embedding_service.encode_texts(batch, batch_size=batch_sz))
                if progress_cb:
                    progress_cb(min(start + len(batch), total), total)
            vecs = np.vstack(parts) if parts else np.empty((0, self._index.d), dtype="float32")
            vecs = np.ascontiguousarray(vecs, dtype="float32")

            start_id = int(self._index.ntotal)
            self._index.add(vecs)
            mappings: List[Tuple[int, str]] = []
            for offset, c in enumerate(chunks):
                cid = c["chunk_id"]
                self._chunk_ids.append(cid)
                mappings.append((start_id + offset, cid))
            self.doc_repo.update_faiss_ids(mappings)
            self._persist()
            logger.info("Appended %d new vectors to FAISS IndexFlatIP (total=%d)", len(chunks), self._index.ntotal)
            return int(self._index.ntotal)

    def _persist(self) -> None:
        if self._index is None:
            return
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.index_path))
        self.meta_path.write_text(
            json.dumps(
                {
                    "embedding_model": settings.EMBEDDING_MODEL_NAME,
                    "dimension": self._index.d,
                    "total_vectors": int(self._index.ntotal),
                    "chunk_ids": self._chunk_ids,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def search(self, query_vec: np.ndarray, top_k: int = 12) -> List[Tuple[str, float]]:
        """Returns [(chunk_id, cosine_similarity)] sorted descending."""
        with self._lock:
            if self._index is None or self._index.ntotal == 0:
                return []
            q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype="float32")
            k = min(top_k, int(self._index.ntotal))
            scores, indices = self._index.search(q, k)
            results: List[Tuple[str, float]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._chunk_ids):
                    continue
                results.append((self._chunk_ids[idx], float(score)))
            return results


faiss_store = FaissVectorStore()
