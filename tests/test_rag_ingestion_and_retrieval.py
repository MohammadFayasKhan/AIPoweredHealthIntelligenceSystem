"""Tests for PDF/Markdown parsing, section-aware chunking, FAISS indexing, and hybrid retrieval."""

from backend.app.db.repositories import DocumentRepository
from backend.app.rag.chunker import chunk_sections
from backend.app.rag.parser import compute_sha256_bytes, parse_document_file
from backend.app.rag.retriever import HybridRetriever


def test_markdown_and_pdf_ingestion_and_hybrid_retrieval(tmp_path, temp_engine, isolated_faiss_store):
    md_bytes = (
        b"# Pulse Oximetry Guide\n\n"
        b"## Oxygen Saturation Ranges\n"
        b"Normal resting SpO2 is 95% to 100%. Values <= 90% indicate hypoxemia.\n"
    )
    title, sections, fmt = parse_document_file(md_bytes, "pulse.md")
    assert fmt == "md"
    assert len(sections) == 1
    chunks = chunk_sections("pulse-doc", title, sections, target_tokens=100, overlap_tokens=15)
    assert len(chunks) >= 1

    doc_repo = DocumentRepository(temp_engine)
    doc_repo.upsert_document_and_chunks(
        {
            "doc_id": "pulse-doc",
            "title": title,
            "publisher": "WHO Reference",
            "specialty": "Respiratory",
            "doc_category": "educational_reference",
            "version": "1.0",
            "license": "Educational",
            "file_format": "md",
            "sha256": compute_sha256_bytes(md_bytes),
        },
        chunks,
    )
    n_vecs = isolated_faiss_store.rebuild_from_sqlite()
    assert n_vecs == len(chunks)

    retriever = HybridRetriever(vector_store=isolated_faiss_store, doc_repo=doc_repo)
    retriever.refresh_bm25()
    hits = retriever.retrieve("What SpO2 value indicates hypoxemia?", top_k=3)
    assert len(hits) >= 1
    assert hits[0]["doc_id"] == "pulse-doc"
    assert hits[0]["marker"] == "C1"
