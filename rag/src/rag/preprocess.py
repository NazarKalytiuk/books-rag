"""Postprocess Apple Vision OCR output into clean markdown.

Apple Vision produces excellent OCR but outputs flat text.
This module adds markdown structure:
  - Removes running headers/footers (page numbers, repeated chapter titles)
  - Filters non-content pages (title, copyright, TOC, index)
  - Detects and inserts markdown headings (# for parts, ## for chapters)
  - Fixes common OCR artifacts
"""

from __future__ import annotations

import re

from .config import PAGE_MARKER_PATTERN

# ---------------------------------------------------------------------------
# Running header / footer patterns (appear at bottom of every printed page)
# ---------------------------------------------------------------------------
_PART_HEADER_RE = re.compile(
    r"^(ЧАСТЬ|ЧАсть|Часть)\s+[IVXІПіп\d]+[.\s]", re.IGNORECASE
)
_CHAPTER_HEADER_RE = re.compile(
    r"^(ГЛАВА|ГлАвА|Глава|Ілава)\s+\d+", re.IGNORECASE
)
_STANDALONE_NUMBER_RE = re.compile(r"^\d{1,3}$")
_CONTENT_LABEL_RE = re.compile(
    r"^(СОДЕРЖАНИЕ|ОГЛАВЛЕНИЕ|ПРЕДМЕТНЫЙ\s+УКАЗАТЕЛЬ)", re.IGNORECASE
)

# ---------------------------------------------------------------------------
# OCR fixes
# ---------------------------------------------------------------------------
_OCR_FIXES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"Ілава"), "Глава"),
    (re.compile(r"ЧАсть"), "ЧАСТЬ"),
    (re.compile(r"ВвЕдЕНИЕ"), "ВВЕДЕНИЕ"),
    (re.compile(r"ГлАвА"), "Глава"),
]

# ---------------------------------------------------------------------------
# Heading detection (for first lines of a page)
# ---------------------------------------------------------------------------
_PART_TITLE_RE = re.compile(
    r"^(ЧАСТЬ)\s+([IVX\d]+)\s*\.?\s*$", re.IGNORECASE
)
_PART_TITLE_FULL_RE = re.compile(
    r"^(ЧАСТЬ)\s+([IVX\d]+)[.\s]+(.+)", re.IGNORECASE
)
_CHAPTER_TITLE_RE = re.compile(
    r"^(Глава|ГЛАВА)\s+(\d+)[.\s]+(.+)", re.IGNORECASE
)
_SECTION_TITLE_RE = re.compile(
    r"^(ВВЕДЕНИЕ|ЗАКЛЮЧЕНИЕ|Предисловие)$", re.IGNORECASE
)


def preprocess_book(
    text: str,
    skip_pages: set[int] | None = None,
) -> str:
    """Convert flat OCR text into structured markdown.

    Steps:
      1. Split by <!-- Page N --> markers
      2. Filter non-content pages (title, copyright, TOC, index)
      3. Remove running headers/footers
      4. Apply OCR fixes
      5. Insert markdown headings at chapter/part boundaries
    """
    if skip_pages is None:
        skip_pages = set()

    marker_re = re.compile(PAGE_MARKER_PATTERN)
    parts = marker_re.split(text)

    if len(parts) < 3:
        return text.strip()

    cleaned_pages: list[str] = []

    for i in range(1, len(parts), 2):
        page_num = int(parts[i])
        content = parts[i + 1].strip() if i + 1 < len(parts) else ""

        if page_num in skip_pages:
            continue

        # Strip horizontal rules between pages
        content = re.sub(r"^---\s*", "", content).strip()
        content = re.sub(r"\s*---$", "", content).strip()

        if not content:
            continue

        # Skip TOC / index pages
        if _looks_like_toc(content) or _looks_like_index(content):
            continue

        # Clean the page
        content = _remove_running_headers(content)
        content = _apply_ocr_fixes(content)
        content = _detect_headings(content)

        if content.strip():
            cleaned_pages.append(f"<!-- Page {page_num} -->\n\n{content}")

    return "\n\n".join(cleaned_pages)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _looks_like_toc(content: str) -> bool:
    """Heuristic: page is a table of contents."""
    lines = [l.strip() for l in content.strip().split("\n") if l.strip()]
    if not lines:
        return False

    first = lines[0]
    if re.match(r"^(Оглавление|Содержание|СОДЕРЖАНИЕ)\s*$", first, re.IGNORECASE):
        return True

    if len(lines) < 5:
        return False

    # Standalone page numbers on separate lines + short title-like lines
    num_standalone = sum(1 for l in lines if re.match(r"^\d{1,3}$", l))
    avg_len = sum(len(l) for l in lines) / len(lines)
    if num_standalone / len(lines) > 0.12 and avg_len < 55:
        return True

    # Lines ending with page numbers on the same line
    num_entries = sum(
        1 for l in lines if re.search(r"\d{1,3}\s*$", l) and len(l) < 80
    )
    return num_entries / len(lines) > 0.5


def _looks_like_index(content: str) -> bool:
    """Heuristic: page is a subject index."""
    lines = [l.strip() for l in content.strip().split("\n") if l.strip()]
    if not lines:
        return False

    first = lines[0]
    if re.match(r"^ПРЕДМЕТНЫЙ\s+УКАЗАТЕЛЬ", first, re.IGNORECASE):
        return True

    # Index pages: many lines with semicolons and page numbers
    if len(lines) < 5:
        return False
    num_entries = sum(1 for l in lines if ";" in l and re.search(r"\d{1,3}", l))
    return num_entries / len(lines) > 0.4


def _remove_running_headers(content: str) -> str:
    """Strip running headers/footers from the bottom of a page."""
    lines = content.split("\n")

    # Check last 3 lines for headers/footers
    to_remove: set[int] = set()
    for idx in range(max(0, len(lines) - 3), len(lines)):
        line = lines[idx].strip()
        if not line:
            continue
        if _STANDALONE_NUMBER_RE.match(line):
            to_remove.add(idx)
        elif _PART_HEADER_RE.match(line):
            to_remove.add(idx)
        elif _CHAPTER_HEADER_RE.match(line):
            to_remove.add(idx)
        elif _CONTENT_LABEL_RE.match(line):
            to_remove.add(idx)

    if to_remove:
        lines = [l for i, l in enumerate(lines) if i not in to_remove]

    return "\n".join(lines).strip()


def _apply_ocr_fixes(content: str) -> str:
    """Fix common OCR character-recognition errors."""
    for pattern, replacement in _OCR_FIXES:
        content = pattern.sub(replacement, content)
    return content


def _detect_headings(content: str) -> str:
    """Convert chapter/part titles at the top of a page into markdown headings."""
    lines = content.split("\n")
    if not lines:
        return content

    result: list[str] = []
    i = 0
    checked_heading = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Skip leading blank lines before checking for heading
        if not stripped and not checked_heading:
            result.append(line)
            i += 1
            continue

        if not checked_heading:
            checked_heading = True

            # --- Part title (may span 2 lines) ---
            part_m = _PART_TITLE_RE.match(stripped)
            if part_m:
                title_parts = [stripped]
                # Check if next non-empty line is the subtitle
                if i + 1 < len(lines) and lines[i + 1].strip():
                    next_line = lines[i + 1].strip()
                    if not _STANDALONE_NUMBER_RE.match(next_line):
                        title_parts.append(next_line)
                        i += 1
                result.append(f"# {' '.join(title_parts)}")
                result.append("")  # blank line after heading
                i += 1
                continue

            # --- Part title on single line ---
            part_full_m = _PART_TITLE_FULL_RE.match(stripped)
            if part_full_m:
                result.append(f"# {stripped}")
                result.append("")  # blank line after heading
                i += 1
                continue

            # --- Chapter title ---
            ch_m = _CHAPTER_TITLE_RE.match(stripped)
            if ch_m:
                ch_num = ch_m.group(2)
                ch_title = ch_m.group(3).strip()
                result.append(f"## Глава {ch_num}. {ch_title}")
                result.append("")  # blank line after heading
                i += 1
                continue

            # --- Named sections (Введение, Заключение, etc.) ---
            sec_m = _SECTION_TITLE_RE.match(stripped)
            if sec_m:
                result.append(f"## {stripped}")
                result.append("")  # blank line after heading
                i += 1
                continue

        result.append(line)
        i += 1

    return "\n".join(result)
