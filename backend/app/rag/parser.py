"""
Reproducible document parser supporting PDF (via PyMuPDF), Markdown, and plain text.

Incorporates typography-based heading detection, cross-page running header/footer
removal, front-matter filtering, OCR artifact normalization, and SHA-256 hashing.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

FRONT_MATTER_RE = re.compile(
    r"^(front\s*cover|table\s*of\s*contents|contents|preface|foreword|acknowledg(e)?ments|"
    r"abbreviations|contributors|workshop\s*participants|list\s*of\s*tables|bibliography|references)$",
    re.IGNORECASE,
)

STANDALONE_PAGE_NUM_RE = re.compile(r"^(page\s*)?\d{1,4}$", re.IGNORECASE)


@dataclass
class ParsedSection:
    section_path: str
    page_start: int
    page_end: int
    text: str


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def clean_medical_text(text: str) -> str:
    """Normalizes whitespace and repairs common PDF OCR numeric glitches."""
    text = text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Repair known MoHFW dengue OCR homoglyph '1ooo0' -> '10000'
    text = re.sub(r"\b1ooo0\b", "10000", text, flags=re.IGNORECASE)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_markdown_or_text(raw_text: str, default_title: str = "Document") -> Tuple[str, List[ParsedSection]]:
    """Parses Markdown or structured plain text into hierarchical sections."""
    cleaned = clean_medical_text(raw_text)
    lines = cleaned.split("\n")
    heading_stack: List[Tuple[int, str]] = []
    sections: List[ParsedSection] = []
    buf: List[str] = []
    doc_title = default_title
    current_page = 1

    def flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        path = " > ".join(h for _, h in heading_stack[-4:]) or "Overview"
        if FRONT_MATTER_RE.match(path.split(" > ")[-1].strip()):
            return
        sections.append(
            ParsedSection(
                section_path=path,
                page_start=current_page,
                page_end=current_page,
                text=body,
            )
        )

    for line in lines:
        stripped = line.strip()
        if "\f" in line:
            current_page += line.count("\f")
            stripped = stripped.replace("\f", "").strip()
        if not stripped:
            buf.append("")
            continue
        if STANDALONE_PAGE_NUM_RE.match(stripped):
            continue

        md_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if md_match:
            flush()
            level = len(md_match.group(1))
            heading = md_match.group(2).strip()
            if level == 1 and doc_title == default_title:
                doc_title = heading
            heading_stack = [(lvl, txt) for lvl, txt in heading_stack if lvl < level]
            heading_stack.append((level, heading))
        else:
            buf.append(stripped)

    flush()
    return doc_title, sections


def parse_pdf_bytes(pdf_bytes: bytes, fallback_title: str = "Clinical Guideline") -> Tuple[str, List[ParsedSection]]:
    """
    Parses a PDF byte stream using PyMuPDF (`pymupdf`):
    - Estimates modal body font size across the document
    - Strips repeating headers/footers (>= 40% page frequency)
    - Detects hierarchical headings via font size & bold styling
    - Filters non-clinical front/back matter
    """
    import pymupdf

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    if doc.page_count == 0:
        return fallback_title, []

    page_lines: List[List[Tuple[str, float, bool]]] = []
    font_size_weights: Counter[float] = Counter()
    line_page_freq: Counter[str] = Counter()

    for page_idx in range(doc.page_count):
        page = doc[page_idx]
        pdict = page.get_text("dict")
        extracted: List[Tuple[str, float, bool]] = []
        seen_on_page = set()
        for block in pdict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                txt = "".join(s.get("text", "") for s in spans).strip()
                if not txt:
                    continue
                # Character-weighted dominant font size & boldness
                max_sz = max(float(s.get("size", 10.0)) for s in spans)
                is_bold = any("bold" in str(s.get("font", "")).lower() or (int(s.get("flags", 0)) & 16) for s in spans)
                norm_key = re.sub(r"\s+", " ", txt.lower())
                if len(norm_key) <= 100:
                    seen_on_page.add(norm_key)
                font_size_weights[round(max_sz, 1)] += len(txt)
                extracted.append((txt, max_sz, is_bold))
        for k in seen_on_page:
            line_page_freq[k] += 1
        page_lines.append(extracted)

    body_size = font_size_weights.most_common(1)[0][0] if font_size_weights else 10.5
    furniture_thresh = max(3, int(0.4 * doc.page_count))
    furniture = {k for k, cnt in line_page_freq.items() if cnt >= furniture_thresh}

    doc_title = (doc.metadata or {}).get("title") or ""
    if not doc_title or "microsoft word" in doc_title.lower() or doc_title.lower().endswith(".pdf"):
        doc_title = fallback_title
        if page_lines and page_lines[0]:
            largest = max(page_lines[0], key=lambda item: item[1])
            if len(largest[0]) >= 4:
                doc_title = largest[0]

    sections: List[ParsedSection] = []
    heading_stack: List[str] = []
    buf: List[str] = []
    sec_start_page = 1
    current_page = 1

    def flush(end_page: int) -> None:
        body = clean_medical_text("\n".join(buf))
        buf.clear()
        if not body:
            return
        path = " > ".join(heading_stack[-4:]) or "Clinical Overview"
        if FRONT_MATTER_RE.match(heading_stack[-1].strip() if heading_stack else ""):
            return
        sections.append(
            ParsedSection(
                section_path=path,
                page_start=sec_start_page,
                page_end=end_page,
                text=body,
            )
        )

    for pno, items in enumerate(page_lines, start=1):
        current_page = pno
        for txt, sz, is_bold in items:
            norm = re.sub(r"\s+", " ", txt.lower())
            if norm in furniture or STANDALONE_PAGE_NUM_RE.match(txt):
                continue
            is_heading = (sz >= body_size * 1.15 and len(txt) <= 120) or (
                is_bold and sz >= body_size * 0.98 and len(txt) <= 80 and not txt.endswith(".")
            )
            if is_heading:
                flush(pno)
                sec_start_page = pno
                if sz >= body_size * 1.3:
                    heading_stack = [txt]
                else:
                    heading_stack = heading_stack[:3] + [txt]
            else:
                buf.append(txt)

    flush(current_page)
    doc.close()
    return clean_medical_text(doc_title), sections


def parse_document_file(file_bytes: bytes, filename: str, explicit_title: Optional[str] = None) -> Tuple[str, List[ParsedSection], str]:
    """Dispatches file parsing by extension (`pdf`, `md`, `txt`)."""
    ext = Path(filename).suffix.lower().lstrip(".")
    stem_title = explicit_title or Path(filename).stem.replace("_", " ").replace("-", " ").title()
    if ext == "pdf":
        title, sections = parse_pdf_bytes(file_bytes, fallback_title=stem_title)
        return title, sections, "pdf"
    if ext in ("md", "markdown", "txt"):
        decoded = file_bytes.decode("utf-8", errors="replace")
        title, sections = parse_markdown_or_text(decoded, default_title=stem_title)
        return title, sections, ext
    raise ValueError(f"Unsupported document format '.{ext}'. Supported formats: .pdf, .md, .txt")
