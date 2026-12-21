from __future__ import annotations

import hashlib
import re
from typing import List, Optional, Tuple

from app.models import Chunk, DocumentInput

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def make_doc_id(title: str, source: str) -> str:
    raw = f"{source}::{title}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _split_sections(text: str) -> List[Tuple[Optional[str], int, str]]:
    """Split markdown text into (heading, start_offset, section_text) tuples."""
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [(None, 0, text)]

    sections: List[Tuple[Optional[str], int, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append((None, 0, preamble))

    for i, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()
        if section_text:
            sections.append((heading, start, section_text))
    return sections


def chunk_document(
    doc: DocumentInput,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> Tuple[str, List[Chunk]]:
    """
    Split a document into overlapping, heading-aware chunks.
    Prefers paragraph and sentence boundaries before falling back to hard splits.
    """
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    doc_id = make_doc_id(doc.title, doc.source)
    sections = _split_sections(doc.content)
    chunks: List[Chunk] = []
    chunk_idx = 0

    for heading, sec_start, sec_text in sections:
        n = len(sec_text)
        pos = 0
        while pos < n:
            end = min(pos + chunk_size, n)
            if end < n:
                # Prefer breaking at paragraph, newline, or sentence end
                window = sec_text[pos:end]
                break_at = max(
                    window.rfind("\n\n"),
                    window.rfind("\n"),
                    window.rfind(". "),
                    window.rfind("! "),
                    window.rfind("? "),
                )
                if break_at > chunk_size // 3:
                    end = pos + break_at + 1

            piece = sec_text[pos:end].strip()
            if piece:
                chunk_id = hashlib.sha256(
                    f"{doc_id}:{chunk_idx}:{piece[:64]}".encode("utf-8")
                ).hexdigest()[:16]
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        doc_title=doc.title,
                        source=doc.source,
                        index=chunk_idx,
                        text=piece,
                        heading=heading,
                        char_start=sec_start + pos,
                        char_end=sec_start + end,
                        metadata=doc.metadata,
                    )
                )
                chunk_idx += 1

            if end >= n:
                break
            next_pos = end - chunk_overlap
            pos = next_pos if next_pos > pos else end

    return doc_id, chunks
