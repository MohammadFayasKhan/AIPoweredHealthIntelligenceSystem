"""
Document library management, PDF/MD/TXT ingestion with real-time stage progress,
chunk inspection, background FAISS/BM25 reindexing, and hybrid RAG search endpoints.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from backend.app.config import settings
from backend.app.db.repositories import AuditAndSettingsRepository, DocumentRepository
from backend.app.nlp.embeddings import embedding_service
from backend.app.rag.chunker import chunk_sections
from backend.app.rag.parser import parse_document_file
from backend.app.rag.retriever import hybrid_retriever
from backend.app.rag.vector_store import faiss_store
from backend.app.schemas.rag import DocumentSearchRequest

router = APIRouter()
MAX_DOC_BYTES = 25 * 1024 * 1024  # 25 MB


class _DocumentJobsStore:
    """Thread-safe in-memory progress store for active/recent document ingestion and reindex jobs."""

    def __init__(self, max_items: int = 50) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._max_items = max_items

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def start(self, job_id: str, kind: str, title: str, stage: str, detail: str, pct: int = 5) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "job_id": job_id,
            "kind": kind,
            "title": title,
            "status": "running",
            "stage": stage,
            "detail": detail,
            "progress_pct": max(0, min(100, int(pct))),
            "error": None,
            "result": None,
            "updated_at": self._now(),
        }
        with self._lock:
            self._jobs[job_id] = entry
            if job_id in self._order:
                self._order.remove(job_id)
            self._order.append(job_id)
            while len(self._order) > self._max_items:
                old = self._order.pop(0)
                self._jobs.pop(old, None)
            return dict(entry)

    def update(self, job_id: str, *, stage: str, detail: str, pct: int) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job["stage"] = stage
            job["detail"] = detail
            job["progress_pct"] = max(0, min(100, int(pct)))
            job["updated_at"] = self._now()

    def complete(self, job_id: str, detail: str, result: Dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job["status"] = "completed"
            job["stage"] = "completed"
            job["detail"] = detail
            job["progress_pct"] = 100
            job["result"] = result
            job["updated_at"] = self._now()

    def fail(self, job_id: str, error_msg: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job["status"] = "failed"
            job["stage"] = "failed"
            job["detail"] = error_msg
            job["error"] = error_msg
            job["updated_at"] = self._now()

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j else None

    def list_recent(self, limit: int = 15) -> List[Dict[str, Any]]:
        with self._lock:
            ids = list(reversed(self._order[-limit:]))
            return [dict(self._jobs[jid]) for jid in ids if jid in self._jobs]


_jobs_store = _DocumentJobsStore()


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:64] or "uploaded-doc"


@router.get("")
async def list_documents() -> Dict[str, Any]:
    docs = DocumentRepository().list_documents()
    return {"count": len(docs), "faiss_vectors": faiss_store.total_vectors, "documents": docs}


@router.get("/jobs")
async def list_document_jobs(limit: int = Query(default=15, ge=1, le=50)) -> Dict[str, Any]:
    jobs = _jobs_store.list_recent(limit=limit)
    return {"count": len(jobs), "jobs": jobs}


@router.get("/jobs/{job_id}")
async def get_document_job(job_id: str) -> Dict[str, Any]:
    job = _jobs_store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@router.post("/upload")
async def upload_and_ingest_document(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
    publisher: str = Form(default="User Uploaded Reference"),
    specialty: str = Form(default="General Medicine"),
    doc_category: str = Form(default="educational_reference"),
    version: str = Form(default="1.0"),
    license_name: str = Form(default="User Provided"),
    job_id: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    jid = (job_id or f"job-{uuid.uuid4().hex[:10]}").strip()
    display_name = title or file.filename or "Uploaded Reference"
    _jobs_store.start(jid, "upload", display_name, "receiving", "Reading uploaded file...", pct=8)

    raw_bytes = await file.read()
    if not raw_bytes:
        _jobs_store.fail(jid, "Uploaded file is empty.")
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_DOC_BYTES:
        _jobs_store.fail(jid, "Document exceeds 25 MB size limit.")
        raise HTTPException(status_code=400, detail="Document exceeds 25 MB size limit.")

    def _run_sync_pipeline() -> Dict[str, Any]:
        sha = hashlib.sha256(raw_bytes).hexdigest()
        doc_repo = DocumentRepository()
        dup = doc_repo.get_by_sha256(sha)
        if dup:
            res = {
                "status": "deduplicated",
                "job_id": jid,
                "message": f"Document with identical SHA-256 already exists as '{dup['doc_id']}'.",
                "document": dup,
            }
            _jobs_store.complete(jid, res["message"], res)
            return res

        _jobs_store.update(jid, stage="parsing", detail="Extracting text & headings from document...", pct=20)
        parsed_title, sections, fmt = parse_document_file(
            raw_bytes, file.filename or "document.txt", explicit_title=title
        )
        if not sections:
            raise ValueError(
                "No extractable text sections found in uploaded document (if scanned PDF, OCR first)."
            )

        doc_id = _slugify(title or parsed_title)
        if doc_repo.get_document(doc_id):
            doc_id = f"{doc_id}-{sha[:6]}"

        _jobs_store.update(
            jid,
            stage="chunking",
            detail=f"Chunking {len(sections)} section(s) into RAG passages...",
            pct=34,
        )
        chunks = chunk_sections(
            doc_id=doc_id,
            title=parsed_title,
            sections=sections,
            target_tokens=settings.RAG_CHUNK_TARGET_TOKENS,
            overlap_tokens=settings.RAG_CHUNK_OVERLAP_TOKENS,
        )
        if not chunks:
            raise ValueError("Document produced zero valid text chunks.")

        _jobs_store.update(
            jid,
            stage="storing",
            detail=f"Saving {len(chunks)} chunks to SQLite...",
            pct=42,
        )
        doc_record = {
            "doc_id": doc_id,
            "title": parsed_title,
            "publisher": publisher,
            "specialty": specialty,
            "doc_category": doc_category,
            "version": version,
            "license": license_name,
            "source_url": "",
            "file_format": fmt,
            "sha256": sha,
        }
        doc_repo.upsert_document_and_chunks(doc_record, chunks)

        def _on_embed_progress(done: int, total: int) -> None:
            ratio = (done / total) if total > 0 else 1.0
            pct = 48 + int(ratio * 44)  # 48% -> 92%
            _jobs_store.update(
                jid,
                stage="embedding",
                detail=f"Embedding new document ({done} / {total} chunks)...",
                pct=pct,
            )

        if not embedding_service.is_loaded:
            _jobs_store.update(
                jid,
                stage="loading_model",
                detail="Loading embedding model into memory (one-time per session)...",
                pct=44,
            )
        total_vecs = faiss_store.add_document_chunks(chunks, progress_cb=_on_embed_progress)
        _jobs_store.update(jid, stage="bm25", detail="Refreshing BM25 lexical search index...", pct=96)
        hybrid_retriever.refresh_bm25()

        AuditAndSettingsRepository().log_event(
            "DOCUMENT_INGESTED",
            "INFO",
            "rag",
            f"Ingested {doc_id} ({len(chunks)} chunks)",
            {"sha256": sha, "total_faiss_vectors": total_vecs},
        )
        res = {
            "status": "ingested",
            "job_id": jid,
            "document": doc_repo.get_document(doc_id),
            "chunks_created": len(chunks),
            "faiss_vectors": total_vecs,
        }
        _jobs_store.complete(
            jid,
            f"Indexed '{parsed_title}' ({len(chunks)} chunks, {total_vecs} total vectors).",
            res,
        )
        return res

    try:
        return await asyncio.to_thread(_run_sync_pipeline)
    except ValueError as exc:
        msg = str(exc)
        _jobs_store.fail(jid, msg)
        status = 422 if ("No extractable text" in msg or "zero valid text" in msg) else 400
        raise HTTPException(status_code=status, detail=msg) from exc
    except Exception as exc:
        _jobs_store.fail(jid, str(exc))
        raise


@router.get("/{doc_id}/chunks")
async def get_document_chunks(doc_id: str) -> Dict[str, Any]:
    doc_repo = DocumentRepository()
    doc = doc_repo.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    chunks = doc_repo.get_chunks_for_doc(doc_id)
    return {"document": doc, "count": len(chunks), "chunks": chunks}


@router.delete("/{doc_id}")
async def delete_document(doc_id: str) -> Dict[str, Any]:
    ok = DocumentRepository().delete_document(doc_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    def _rebuild_sync() -> int:
        vecs = faiss_store.rebuild_from_sqlite()
        hybrid_retriever.refresh_bm25()
        return vecs

    total_vecs = await asyncio.to_thread(_rebuild_sync)
    return {"status": "deleted", "doc_id": doc_id, "faiss_vectors": total_vecs}


@router.post("/reindex")
async def reindex_knowledge_base(job_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    jid = (job_id or f"reindex-{uuid.uuid4().hex[:8]}").strip()
    _jobs_store.start(jid, "reindex", "Knowledge Base Index", "embedding", "Rebuilding FAISS index...", pct=10)

    def _run_reindex() -> Dict[str, Any]:
        def _on_progress(done: int, total: int) -> None:
            ratio = (done / total) if total > 0 else 1.0
            pct = 12 + int(ratio * 80)
            _jobs_store.update(
                jid,
                stage="embedding",
                detail=f"Re-embedding knowledge base ({done} / {total} chunks)...",
                pct=pct,
            )

        total_vecs = faiss_store.rebuild_from_sqlite(progress_cb=_on_progress)
        _jobs_store.update(jid, stage="bm25", detail="Refreshing BM25 index...", pct=96)
        bm25_count = hybrid_retriever.refresh_bm25()
        res = {"status": "reindexed", "job_id": jid, "faiss_vectors": total_vecs, "bm25_chunks": bm25_count}
        _jobs_store.complete(jid, f"Reindexed {total_vecs} vectors cleanly.", res)
        return res

    try:
        return await asyncio.to_thread(_run_reindex)
    except Exception as exc:
        _jobs_store.fail(jid, str(exc))
        raise


@router.post("/search")
async def search_knowledge_base(req: DocumentSearchRequest) -> Dict[str, Any]:
    passages = await asyncio.to_thread(
        hybrid_retriever.retrieve,
        query=req.query,
        top_k=req.top_k,
        specialty=req.specialty,
        doc_category=req.doc_category,
        doc_id=req.doc_id,
    )
    return {"query": req.query, "count": len(passages), "passages": passages}
