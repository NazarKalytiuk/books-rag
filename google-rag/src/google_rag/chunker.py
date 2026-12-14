"""Simple heading-aware character chunker."""

from __future__ import annotations

from dataclasses import dataclass

from .config import CHUNK_OVERLAP_CHARS, CHUNK_TARGET_CHARS, MIN_CHUNK_CHARS
from .sections import normalize_section_name


@dataclass
class Chunk:
    text: str
    chunk_index: int
    section: str
    heading_level: int = 0
    chapter_path: str = ""


def chunk_markdown(text: str) -> list[Chunk]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []

    chunks: list[Chunk] = []
    chunk_index = 0
    current_section = ""
    current_heading_level = 0
    heading_stack: list[str] = []

    buf: list[str] = []
    buf_chars = 0

    def flush() -> None:
        nonlocal chunk_index
        if not buf:
            return
        chunk_text = "\n".join(buf).strip()
        if len(chunk_text) < MIN_CHUNK_CHARS:
            return
        chunks.append(Chunk(
            text=chunk_text,
            chunk_index=chunk_index,
            section=current_section,
            heading_level=current_heading_level,
            chapter_path=" > ".join(part for part in heading_stack if part),
        ))
        chunk_index += 1

    for line in lines:
        heading_level = _heading_level(line)
        is_heading = heading_level is not None

        if is_heading:
            flush()
            current_section = normalize_section_name(line.lstrip("#").strip())
            current_heading_level = heading_level or 0
            heading_stack = _update_heading_stack(
                heading_stack,
                current_heading_level,
                current_section,
            )
            buf = [line]
            buf_chars = len(line)
            continue

        buf.append(line)
        buf_chars += len(line)
        if buf_chars >= CHUNK_TARGET_CHARS:
            flush()
            overlap = _get_overlap(buf, CHUNK_OVERLAP_CHARS)
            buf = overlap
            buf_chars = sum(len(item) for item in overlap)

    flush()
    return chunks


def _heading_level(line: str) -> int | None:
    if not line.startswith("#"):
        return None
    return len(line) - len(line.lstrip("#"))


def _get_overlap(paragraphs: list[str], target_chars: int) -> list[str]:
    result: list[str] = []
    total = 0
    for para in reversed(paragraphs):
        if para.startswith("#"):
            break
        if total + len(para) > target_chars and result:
            break
        result.insert(0, para)
        total += len(para)
    return result


def _update_heading_stack(
    heading_stack: list[str],
    heading_level: int,
    heading_text: str,
) -> list[str]:
    if not heading_text:
        return heading_stack

    keep = max(0, heading_level - 1)
    next_stack = heading_stack[:keep]
    next_stack.append(heading_text)
    return next_stack
