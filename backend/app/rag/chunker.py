"""
Section-aware sentence-packing chunker with configurable token window and overlap.

Guarantees chunks never straddle section boundaries, merges short runt tails,
and creates contextual `embed_text` prefixes (`Title: Section > Path\n\nBody`)
while keeping display `text` clean for citation verification.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from backend.app.rag.parser import ParsedSection

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")


def count_tokens_approx(text: str) -> int:
    """Word/punctuation-based token estimator closely matching subword counts."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def chunk_sections(
    doc_id: str,
    title: str,
    sections: List[ParsedSection],
    target_tokens: int = 280,
    overlap_tokens: int = 40,
    min_tokens: int = 25,
) -> List[Dict[str, Any]]:
    """Chunks parsed document sections into retrieval-ready records."""
    chunks: List[Dict[str, Any]] = []
    seq = 0

    for sec in sections:
        paragraphs = [p.strip() for p in sec.text.split("\n\n") if p.strip()]
        sentences: List[str] = []
        for p in paragraphs:
            parts = _SENT_SPLIT_RE.split(p)
            sentences.extend([s.strip() for s in parts if s.strip()])

        if not sentences:
            continue

        sec_chunks: List[str] = []
        cur: List[str] = []
        cur_toks = 0

        for sent in sentences:
            stok = max(1, count_tokens_approx(sent))
            if cur and (cur_toks + stok > target_tokens):
                sec_chunks.append(" ".join(cur))
                # Build trailing sentence overlap
                ov: List[str] = []
                ov_toks = 0
                for prev_sent in reversed(cur):
                    ptok = max(1, count_tokens_approx(prev_sent))
                    if ov_toks + ptok > overlap_tokens and ov:
                        break
                    ov.insert(0, prev_sent)
                    ov_toks += ptok
                cur = ov + [sent]
                cur_toks = ov_toks + stok
            else:
                cur.append(sent)
                cur_toks += stok

        if cur:
            tail_text = " ".join(cur)
            if sec_chunks and count_tokens_approx(tail_text) < min_tokens:
                sec_chunks[-1] = sec_chunks[-1] + " " + tail_text
            else:
                sec_chunks.append(tail_text)

        for body in sec_chunks:
            n_tok = count_tokens_approx(body)
            if n_tok < 8:
                continue
            chunk_id = f"{doc_id}::{seq:04d}"
            embed_text = f"{title}: {sec.section_path}\n\n{body}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "seq_index": seq,
                    "section_path": sec.section_path,
                    "page_start": sec.page_start,
                    "page_end": sec.page_end,
                    "n_tokens": n_tok,
                    "text": body,
                    "embed_text": embed_text,
                }
            )
            seq += 1

    return chunks
