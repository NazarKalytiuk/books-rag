"""Heading-aware markdown chunking for RAG.

Splits preprocessed markdown (with # / ## headings and <!-- Page N -->
markers) into semantically meaningful chunks:
  - Always starts a new chunk at heading boundaries
  - Targets ~1500 chars per chunk
  - Overlaps ~200 chars between consecutive chunks
  - Tracks page numbers and current section for metadata
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import CHUNK_OVERLAP_CHARS, CHUNK_TARGET_CHARS, MIN_CHUNK_CHARS, PAGE_MARKER_PATTERN
from .sections import normalize_section_name


@dataclass
class Chunk:
    text: str
    page_start: int
    page_end: int
    chunk_index: int
    source: str
    section: str
    heading_level: int = 0
    chapter_path: str = ""


def chunk_markdown(text: str, source: str) -> list[Chunk]:
    """Split preprocessed markdown into overlapping, heading-aware chunks."""
    pages = _split_pages(text)
    if not pages:
        return []

    # Flatten into (line_text, page_number) pairs.
    # OCR text uses single \n between lines, so we split by \n
    # (headings are already separated by \n\n in preprocessed text).
    para_page_pairs: list[tuple[str, int]] = []
    for page_num, page_text in pages:
        lines = [l.strip() for l in page_text.split("\n") if l.strip()]
        for line in lines:
            para_page_pairs.append((line, page_num))

    if not para_page_pairs:
        return []

    chunks: list[Chunk] = []
    chunk_index = 0
    current_section = ""

    buf: list[str] = []
    buf_chars = 0
    buf_page_start = para_page_pairs[0][1]
    buf_page_end = para_page_pairs[0][1]

    def _flush() -> None:
        nonlocal chunk_index
        if not buf:
            return
        chunk_text = "\n".join(buf)
        if len(chunk_text) < MIN_CHUNK_CHARS:
            return
        chunks.append(Chunk(
            text=chunk_text,
            page_start=buf_page_start,
            page_end=buf_page_end,
            chunk_index=chunk_index,
            source=source,
            section=current_section,
        ))
        chunk_index += 1

    for para_text, page_num in para_page_pairs:
        is_heading = para_text.startswith("# ") or para_text.startswith("## ")

        if is_heading:
            # Flush whatever we have before the heading
            _flush()

            # Update section from heading
            current_section = normalize_section_name(para_text.lstrip("#").strip())

            # Start fresh buffer with heading
            buf = [para_text]
            buf_chars = len(para_text)
            buf_page_start = page_num
            buf_page_end = page_num
            continue

        buf.append(para_text)
        buf_chars += len(para_text)
        buf_page_end = page_num

        if buf_chars >= CHUNK_TARGET_CHARS:
            _flush()

            # Overlap: carry last paragraphs totaling ~CHUNK_OVERLAP_CHARS
            overlap = _get_overlap(buf, CHUNK_OVERLAP_CHARS)
            buf = overlap
            buf_chars = sum(len(p) for p in overlap)
            buf_page_start = page_num
            buf_page_end = page_num

    # Flush remaining
    _flush()

    return chunks


def _get_overlap(paragraphs: list[str], target_chars: int) -> list[str]:
    """Take paragraphs from the end of the list totaling ~target_chars."""
    result: list[str] = []
    total = 0
    for para in reversed(paragraphs):
        # Don't carry headings into overlap
        if para.startswith("# ") or para.startswith("## "):
            break
        if total + len(para) > target_chars and result:
            break
        result.insert(0, para)
        total += len(para)
    return result


def _split_pages(text: str) -> list[tuple[int, str]]:
    """Split text into (page_number, page_content) pairs."""
    marker_re = re.compile(PAGE_MARKER_PATTERN)
    parts = marker_re.split(text)

    pages: list[tuple[int, str]] = []

    if len(parts) < 3:
        stripped = text.strip()
        if stripped:
            return [(1, stripped)]
        return []

    for i in range(1, len(parts), 2):
        page_num = int(parts[i])
        content = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if content:
            pages.append((page_num, content))

    return pages
