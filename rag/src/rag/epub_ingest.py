"""EPUB → RAG ingest pipeline.

Reads EPUB chapters in spine order, extracts heading-aware markdown from each
document item, chunks each item independently, embeds the chunks, and stores
them with richer chapter metadata in ChromaDB.
"""

from __future__ import annotations

import logging
import posixpath
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET

import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub

from . import embeddings, store
from .chunker import Chunk
from .config import (
    EPUB_CHUNK_MAX_CHARS,
    EPUB_CHUNK_MAX_TOKENS,
    EPUB_CHUNK_OVERLAP_CHARS,
    EPUB_CHUNK_OVERLAP_TOKENS,
    EPUB_IMAGE_OCR,
    MIN_CHUNK_CHARS,
    OCR_CACHE_DIR,
)
from .image_ocr import ImageOcr
from .sections import normalize_section_name
from .tokenization import count_tokens

logger = logging.getLogger(__name__)

_OCR_MARKER = "*(text recognized from an image)*"
_image_ocr: ImageOcr | None = None


def _get_image_ocr() -> ImageOcr | None:
    """Return the shared OCR engine, or None when disabled/unavailable."""
    global _image_ocr
    if not EPUB_IMAGE_OCR:
        return None
    if _image_ocr is None:
        if not ImageOcr.is_available():
            logger.warning(
                "EPUB_IMAGE_OCR is on but Apple Vision is unavailable; "
                "text inside images will not be indexed"
            )
            return None
        _image_ocr = ImageOcr(OCR_CACHE_DIR)
    return _image_ocr


def _image_text_resolver(book: epub.EpubBook, item: epub.EpubHtml, ocr: ImageOcr):
    """Build src -> OCR text lookup for images referenced from one document."""
    base_dir = posixpath.dirname(item.file_name)

    def image_text(src: str) -> str:
        if not src or src.startswith("data:"):
            return ""
        href = posixpath.normpath(posixpath.join(base_dir, unquote(src.split("#", 1)[0])))
        image = book.get_item_with_href(href)
        if image is None:
            return ""
        return ocr.text_for(image.get_content())

    return image_text


def ingest_epub(
    path: str | Path,
    title: str | None = None,
) -> dict:
    """Ingest an EPUB book into the vector store."""
    source_stem, book_title, chunk_records = build_chunk_records(path, title)

    if not chunk_records:
        return {"source_stem": source_stem, "book_title": book_title, "chunks": 0}

    # Embed
    texts = [record["text"] for record in chunk_records]
    vecs = embeddings.embed_passages(texts)

    # Store
    ids = [record["id"] for record in chunk_records]
    metadatas = [record["metadata"] for record in chunk_records]

    store.add(ids=ids, embeddings=vecs, documents=texts, metadatas=metadatas)

    return {
        "source_stem": source_stem,
        "book_title": book_title,
        "chunks": len(chunk_records),
    }


def build_chunk_records(
    path: str | Path,
    title: str | None = None,
) -> tuple[str, str, list[dict]]:
    """Parse and chunk an EPUB without embedding or storing anything.

    Returns (source_stem, book_title, records) where each record has
    "id", "text" and "metadata".
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    source = path.name
    source_stem = path.stem
    book_title = title

    book = _read_epub_with_fallback(path)

    if not book_title:
        book_title = resolve_epub_title(_metadata_title(book), source_stem)

    toc_targets = _toc_targets_by_file(book)
    ocr = _get_image_ocr()

    chunk_records: list[dict] = []
    chunk_index = 0
    context = _HeadingContext()
    spine_ids = {item_id for item_id, _linear in book.spine}
    for item in _iter_spine_document_items(book):
        if item.get_id() not in spine_ids:
            # Documents outside the spine (e.g. footnote files) are not a
            # continuation of whatever precedes them in iteration order.
            context = _HeadingContext()
        html = item.get_content().decode("utf-8", errors="replace")
        md = _html_to_markdown(
            html,
            toc_targets.get(_normalize_href(item.file_name), []),
            image_text=_image_text_resolver(book, item, ocr) if ocr else None,
        )
        if not md.strip():
            continue

        document_meta = _extract_document_metadata(item, md, context)
        if _is_boilerplate_title(document_meta["heading_title"]):
            # Do not carry front/back matter forward: documents placed after it
            # in the spine (e.g. footnote files after the index) are content.
            context = _HeadingContext()
            continue
        if _should_skip_document(md, document_meta):
            continue

        compact_markdown = _split_long_paragraphs(md)
        item_chunks, context = _chunk_text(compact_markdown, source=source, context=context)
        for chunk in item_chunks:
            if _is_boilerplate_path(chunk.chapter_path):
                continue
            chunk_records.append({
                "id": f"{source_stem}__{chunk_index:04d}",
                "text": chunk.text,
                "metadata": {
                    "source": source,
                    "source_stem": source_stem,
                    "book_title": book_title,
                    "page_start": 0,
                    "page_end": 0,
                    "chunk_index": chunk_index,
                    "section": chunk.section,
                    "document_id": document_meta["document_id"],
                    "chapter_id": document_meta["chapter_id"],
                    "chapter_title": document_meta["chapter_title"],
                    "chapter_path": chunk.chapter_path,
                    "heading_level": chunk.heading_level,
                    "epub_item_href": document_meta["epub_item_href"],
                },
            })
            chunk_index += 1

    return source_stem, book_title, chunk_records


# Store-issued personalization watermark appended to dc:title,
# e.g. "Learning Domain-Driven Design (for Ana Barrios)".
_PERSONALIZATION_SUFFIX_RE = re.compile(r"\s*\(for\s+[^()]*\)\s*$", re.IGNORECASE)
# Distribution/format markers that are not part of the book's name,
# e.g. "API Security in Action epub", "... Patterns MEAP V03",
# "... Software Test Design @Team LiB" (scan release-group tag).
_DISTRIBUTION_SUFFIX_RE = re.compile(
    r"\s+(?:epub|MEAP\s+V\d+|@\s*Team\s+LiB)\s*$", re.IGNORECASE
)
_ISBN_RE = re.compile(r"^(?:97[89])?\d{9}[\dX]$", re.IGNORECASE)


def read_epub_title(path: str | Path) -> str:
    """Return the cleaned display title for an EPUB file."""
    path = Path(path)
    book = _read_epub_with_fallback(path)
    return resolve_epub_title(_metadata_title(book), path.stem)


def resolve_epub_title(metadata_title: str | None, source_stem: str) -> str:
    """Pick a human-readable book title.

    Prefers dc:title with store/distribution noise removed. Falls back to the
    filename when the metadata title is missing or is just an ISBN (calibre
    writes the ISBN there when it has no real title).
    """
    title = (metadata_title or "").strip()
    previous = None
    while title and title != previous:
        previous = title
        title = _PERSONALIZATION_SUFFIX_RE.sub("", title)
        title = _DISTRIBUTION_SUFFIX_RE.sub("", title).strip()

    if title and not _ISBN_RE.match(re.sub(r"[\s-]", "", title)):
        return title
    return _title_from_filename(source_stem)


def _metadata_title(book: epub.EpubBook) -> str | None:
    values = book.get_metadata("DC", "title")
    return values[0][0] if values else None


def _title_from_filename(source_stem: str) -> str:
    # Anna's Archive names files "Title -- Author -- ...", replaces ":" with
    # "_" and truncates long titles, which can cut a parenthetical in half.
    title = source_stem.split(" -- ", 1)[0]
    title = title.replace("_ ", ": ")
    title = re.sub(r"\s*\([^)]*$", "", title).strip()
    return title or source_stem


@dataclass(frozen=True)
class _HeadingContext:
    """Heading state carried across spine documents."""

    section: str = ""
    level: int = 0
    stack: tuple[str, ...] = ()


@dataclass(frozen=True)
class _TocTarget:
    anchor: str | None
    title: str
    depth: int


_HEADING_TAGS = ("h1", "h2", "h3", "h4")
_TEXT_BLOCK_TAGS = ("h1", "h2", "h3", "h4", "p", "li", "blockquote", "pre")
_BLOCK_TAGS = (*_TEXT_BLOCK_TAGS, "div", "section", "article", "table", "body")

# Front/back matter that only adds noise to retrieval. Matched against whole
# heading titles (casefolded), never substrings: "Index-Only Scan" is content.
_BOILERPLATE_TITLES = frozenset({
    "index",
    "contents",
    "table of contents",
    "brief contents",
    "оглавление",
    "содержание",
    "list of figures",
    "list of tables",
    "list of listings",
    "list of examples",
    "list of illustrations",
    "copyright",
    "copyright page",
    "colophon",
    "dedication",
    "acknowledgments",
    "acknowledgements",
    "about the author",
    "about the authors",
    "about the cover illustration",
    "about the cover",
    "other books you may enjoy",
    "inside front cover",
    "inside back cover",
    "title page",
    "half title",
    "cover",
})


def _is_boilerplate_title(title: str) -> bool:
    return " ".join(title.split()).casefold() in _BOILERPLATE_TITLES


def _is_boilerplate_path(chapter_path: str) -> bool:
    """True when any heading on the chunk's path is front/back matter.

    Checking the whole path also drops index letter groups ("Index > P").
    """
    return any(_is_boilerplate_title(part) for part in chapter_path.split(" > ") if part)


def _normalize_href(href: str) -> str:
    return unquote(href).split("#", 1)[0].lstrip("./")


def _toc_targets_by_file(book: epub.EpubBook) -> dict[str, list[_TocTarget]]:
    """Map each document file to the TOC entries (anchor, title, depth) inside it."""
    targets: dict[str, list[_TocTarget]] = {}

    def walk(entries, depth: int) -> None:
        for entry in entries:
            if isinstance(entry, tuple):
                section, children = entry
                add(section, depth)
                walk(children, depth + 1)
            else:
                add(entry, depth)

    def add(entry, depth: int) -> None:
        href = getattr(entry, "href", None) or ""
        title = " ".join((getattr(entry, "title", None) or "").split())
        if not href or not title:
            return
        anchor = unquote(href.split("#", 1)[1]) if "#" in href else None
        targets.setdefault(_normalize_href(href), []).append(
            _TocTarget(anchor=anchor or None, title=title, depth=depth)
        )

    walk(book.toc, 0)
    return targets


def _inject_toc_headings(soup: BeautifulSoup, targets: list[_TocTarget]) -> None:
    """Add headings from the EPUB TOC to a document that has no heading markup.

    Some EPUBs (calibre conversions, custom styling) mark headings as styled
    <p>/<div> elements, so heading-aware chunking sees one undivided blob. The
    navigation TOC still points at those places, which makes it the reliable
    structural source. Documents with real <h1>-<h4> headings are left as is.
    """
    if not targets or soup.find(_HEADING_TAGS):
        return

    body = soup.body or soup
    for position, target in enumerate(targets):
        anchor_el = _find_anchor(soup, target.anchor) if target.anchor else body
        if anchor_el is None:
            # Converters (calibre) sometimes emit TOC anchors that do not exist
            # in the HTML. For the file's first entry that still means "start
            # of this file"; later dangling entries have no known position.
            if position != 0:
                continue
            anchor_el = body

        block = anchor_el if anchor_el.name in _BLOCK_TAGS else anchor_el.find_parent(_BLOCK_TAGS)
        if block is None:
            continue

        heading = soup.new_tag(f"h{min(target.depth + 1, len(_HEADING_TAGS))}")
        heading.string = target.title

        first_text_block = _first_text_block(block)
        if first_text_block is not None and _same_heading_text(
            first_text_block.get_text(" ", strip=True), target.title
        ):
            # The styled element is the heading itself (e.g. <p class="h">).
            first_text_block.replace_with(heading)
        elif block is body:
            body.insert(0, heading)
        else:
            block.insert_before(heading)


def _find_anchor(soup: BeautifulSoup, anchor: str):
    return soup.find(id=anchor) or soup.find("a", attrs={"name": anchor})


def _first_text_block(block):
    if block.name in _TEXT_BLOCK_TAGS:
        return block if block.get_text(strip=True) else None
    for element in block.find_all(_TEXT_BLOCK_TAGS):
        if element.get_text(strip=True):
            return element
    return None


def _same_heading_text(text: str, title: str) -> bool:
    def norm(value: str) -> str:
        return re.sub(r"\W+", " ", value).strip().casefold()

    text_norm, title_norm = norm(text), norm(title)
    if not text_norm or not title_norm:
        return False
    # Allow a short label around the title, e.g. "Chapter 2" + title split
    # across spans, but not a paragraph that merely mentions it.
    return title_norm in text_norm and len(text_norm) <= len(title_norm) + 20


def _replace_images_with_text(soup: BeautifulSoup, image_text) -> None:
    """Swap images that contain text for a <pre> block with the OCR result."""
    for img in soup.find_all("img"):
        text = image_text(img.get("src") or "")
        if not text:
            continue
        pre = soup.new_tag("pre")
        pre.string = f"{_OCR_MARKER}\n{text}"

        block = img.find_parent(_TEXT_BLOCK_TAGS)
        if block is None:
            img.replace_with(pre)
        elif not block.get_text(strip=True) and block.find_all("img") == [img]:
            # <p><img/></p>: the paragraph exists only to hold the image.
            block.replace_with(pre)
        else:
            # Keep surrounding text; a <pre> nested in a <p> would be emitted twice.
            block.insert_after(pre)
            img.decompose()


def _html_to_markdown(
    html: str,
    toc_targets: list[_TocTarget] | None = None,
    image_text=None,
) -> str:
    """Convert EPUB HTML to simple markdown, preserving headings.

    ``image_text`` maps an <img> src to recognized text; images with text are
    emitted as code blocks so text that exists only as a picture is indexed.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Remove scripts, styles
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()

    _inject_toc_headings(soup, toc_targets or [])
    if image_text is not None:
        _replace_images_with_text(soup, image_text)

    lines: list[str] = []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "blockquote", "pre"]):
        text = el.get_text(separator=" ", strip=True)
        if not text:
            continue
        tag = el.name
        if tag == "h1":
            lines.append(f"# {text}")
        elif tag == "h2":
            lines.append(f"## {text}")
        elif tag == "h3":
            lines.append(f"### {text}")
        elif tag == "h4":
            lines.append(f"#### {text}")
        elif tag == "li":
            lines.append(f"- {text}")
        elif tag == "blockquote":
            lines.append(f"> {text}")
        elif tag == "pre":
            lines.append(f"```\n{text}\n```")
        else:
            lines.append(text)

    return "\n\n".join(lines)


def _iter_spine_document_items(book: epub.EpubBook) -> list[epub.EpubHtml]:
    items: list[epub.EpubHtml] = []
    seen_ids: set[str] = set()

    for item_id, _linear in book.spine:
        item = book.get_item_with_id(item_id)
        if item is None or not getattr(item, "is_chapter", lambda: False)():
            continue
        normalized_id = item.get_id()
        if normalized_id in seen_ids:
            continue
        seen_ids.add(normalized_id)
        items.append(item)

    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        if not getattr(item, "is_chapter", lambda: False)():
            continue
        normalized_id = item.get_id()
        if normalized_id in seen_ids:
            continue
        seen_ids.add(normalized_id)
        items.append(item)

    return items


def _read_epub_with_fallback(path: Path) -> epub.EpubBook:
    try:
        return epub.read_epub(str(path), options={"ignore_ncx": False})
    except KeyError as exc:
        repaired = _read_epub_after_manifest_fix(path, exc)
        if repaired is None:
            raise
        return repaired


def _read_epub_after_manifest_fix(path: Path, exc: KeyError) -> epub.EpubBook | None:
    match = re.search(r"There is no item named '([^']+)' in the archive", str(exc))
    if match is None:
        return None

    missing_path = match.group(1)
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        replacement_path = _alternate_archive_path(missing_path, names)
        if replacement_path is None:
            return None

        opf_path = _opf_path_from_container(archive)
        if opf_path is None:
            return None

        original_opf = archive.read(opf_path).decode("utf-8", errors="replace")
        missing_name = Path(missing_path).name
        replacement_name = Path(replacement_path).name
        if missing_name not in original_opf:
            return None

        patched_opf = original_opf.replace(missing_name, replacement_name)

        with tempfile.TemporaryDirectory() as temp_dir:
            repaired_path = Path(temp_dir) / path.name
            with zipfile.ZipFile(repaired_path, "w") as repaired_archive:
                for info in archive.infolist():
                    data = archive.read(info.filename)
                    if info.filename == opf_path:
                        data = patched_opf.encode("utf-8")
                    repaired_archive.writestr(info, data)
            return epub.read_epub(str(repaired_path), options={"ignore_ncx": False})


def _alternate_archive_path(missing_path: str, names: set[str]) -> str | None:
    path = Path(missing_path)
    if path.suffix == ".xhtml":
        candidate = str(path.with_suffix(".html"))
        if candidate in names:
            return candidate
    if path.suffix == ".html":
        candidate = str(path.with_suffix(".xhtml"))
        if candidate in names:
            return candidate
    return None


def _opf_path_from_container(archive: zipfile.ZipFile) -> str | None:
    try:
        container_xml = archive.read("META-INF/container.xml")
    except KeyError:
        return None

    root = ET.fromstring(container_xml)
    namespace = {"c": "urn:oasis:names:tc:opendocument:xmlns:container"}
    rootfile = root.find(".//c:rootfile", namespace)
    if rootfile is None:
        rootfile = root.find(".//rootfile")
    if rootfile is None:
        return None
    return rootfile.get("full-path")


def _extract_document_metadata(
    item: epub.EpubHtml,
    markdown: str,
    context: _HeadingContext,
) -> dict[str, str]:
    item_id = item.get_id() or ""
    item_href = getattr(item, "file_name", "") or item.get_name() or item_id
    heading_title = _first_heading_title(markdown)

    # A document without headings continues the previous chapter; only then
    # fall back to the file name.
    chapter_title = (
        heading_title
        or (context.stack[0] if context.stack else "")
        or Path(item_href).stem.replace("_", " ").replace("-", " ").strip()
    )

    document_id = item_id or item_href or chapter_title

    return {
        "document_id": document_id,
        "chapter_id": document_id,
        "chapter_title": chapter_title,
        "heading_title": heading_title,
        "epub_item_href": item_href,
    }


def _first_heading_title(markdown: str) -> str:
    for line in markdown.splitlines():
        if _heading_level(line) is None:
            continue
        heading_text = normalize_section_name(line.lstrip("#").strip())
        if heading_text:
            return heading_text
    return ""


def _should_skip_document(markdown: str, document_meta: dict[str, str]) -> bool:
    text = markdown.strip()
    if not text:
        return True

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) <= 2 and sum(len(line) for line in lines) < MIN_CHUNK_CHARS:
        return True

    item_href = document_meta.get("epub_item_href", "").casefold()
    return any(
        marker in item_href
        for marker in ("nav.", "toc", "contents", "cover", "title_page")
    )


def _chunk_text(
    text: str,
    source: str,
    context: _HeadingContext | None = None,
) -> tuple[list[Chunk], _HeadingContext]:
    """Chunk markdown text without page markers (EPUB has no pages).

    ``context`` is the heading state left by the previous spine document. It
    only labels text before this document's first heading (a continuation of
    the previous section); the document's own headings start a fresh stack,
    so a carried path never becomes the parent of a new chapter.
    Returns the chunks and the heading state at the end of this document.
    """
    context = context or _HeadingContext()
    raw_lines = [l.strip() for l in text.split("\n") if l.strip()]
    lines: list[str] = []
    for line in raw_lines:
        if line.startswith("#"):
            lines.append(line)
            continue
        lines.extend(_split_line_by_token_budget(line, EPUB_CHUNK_MAX_TOKENS))
    if not lines:
        return [], context

    chunks: list[Chunk] = []
    chunk_index = 0
    current_section = context.section
    current_heading_level = context.level
    heading_stack: list[str] = list(context.stack)
    using_inherited_context = True

    buf: list[str] = []
    buf_tokens = 0

    def _flush() -> None:
        nonlocal chunk_index
        if not buf:
            return
        chunk_text = "\n".join(buf)
        if len(chunk_text) < MIN_CHUNK_CHARS:
            return
        chunks.append(Chunk(
            text=chunk_text,
            page_start=0,
            page_end=0,
            chunk_index=chunk_index,
            source=source,
            section=current_section,
            heading_level=current_heading_level,
            chapter_path=" > ".join(part for part in heading_stack if part),
        ))
        chunk_index += 1

    for line in lines:
        heading_level = _heading_level(line)
        is_heading = heading_level is not None

        if is_heading:
            _flush()
            if using_inherited_context:
                heading_stack = []
                using_inherited_context = False
            current_section = normalize_section_name(line.lstrip("#").strip())
            current_heading_level = heading_level or 0
            heading_stack = _update_heading_stack(
                heading_stack,
                current_heading_level,
                current_section,
            )
            buf = [line]
            buf_tokens = count_tokens(line)
            continue

        buf.append(line)
        buf_tokens += count_tokens(line)

        if buf_tokens >= EPUB_CHUNK_MAX_TOKENS:
            _flush()
            overlap = _get_overlap_by_tokens(buf, EPUB_CHUNK_OVERLAP_TOKENS)
            buf = overlap
            buf_tokens = sum(count_tokens(part) for part in overlap)

    _flush()
    return chunks, _HeadingContext(
        section=current_section,
        level=current_heading_level,
        stack=tuple(heading_stack),
    )


def _split_line_by_token_budget(line: str, max_tokens: int) -> list[str]:
    if count_tokens(line) <= max_tokens:
        return [line]

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", line) if part.strip()]
    if len(sentences) <= 1:
        return _split_text_hard(line, max_tokens)

    parts: list[str] = []
    current: list[str] = []

    for sentence in sentences:
        candidate = " ".join([*current, sentence]).strip()
        if current and count_tokens(candidate) > max_tokens:
            parts.append(" ".join(current))
            current = [sentence]
        elif count_tokens(sentence) > max_tokens:
            if current:
                parts.append(" ".join(current))
                current = []
            parts.extend(_split_text_hard(sentence, max_tokens))
        else:
            current.append(sentence)

    if current:
        parts.append(" ".join(current))

    return parts


def _split_long_paragraphs(markdown: str) -> str:
    output: list[str] = []
    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or len(stripped) <= EPUB_CHUNK_MAX_CHARS:
            output.append(line)
            continue

        start = 0
        while start < len(stripped):
            end = min(len(stripped), start + EPUB_CHUNK_MAX_CHARS)
            if end < len(stripped):
                split_at = stripped.rfind(" ", start, end)
                if split_at > start:
                    end = split_at
            output.append(stripped[start:end].strip())
            if end >= len(stripped):
                break
            start = max(start + 1, end - EPUB_CHUNK_OVERLAP_CHARS)
    return "\n".join(output)


def _split_text_hard(text: str, max_tokens: int) -> list[str]:
    words = text.split()
    if not words:
        return []

    parts: list[str] = []
    current: list[str] = []

    for word in words:
        candidate = " ".join([*current, word]).strip()
        if current and count_tokens(candidate) > max_tokens:
            parts.append(" ".join(current))
            current = [word]
        else:
            current.append(word)

    if current:
        parts.append(" ".join(current))

    return parts


def _get_overlap_by_tokens(paragraphs: list[str], target_tokens: int) -> list[str]:
    result: list[str] = []
    total = 0
    for paragraph in reversed(paragraphs):
        if paragraph.startswith("#"):
            break
        token_count = count_tokens(paragraph)
        if total + token_count > target_tokens and result:
            break
        result.insert(0, paragraph)
        total += token_count
    return result


def _heading_level(line: str) -> int | None:
    match = re.match(r"^(#{1,4})\s+", line)
    if not match:
        return None
    return len(match.group(1))


def _update_heading_stack(
    heading_stack: list[str],
    heading_level: int,
    heading_text: str,
) -> list[str]:
    next_stack = list(heading_stack[: max(heading_level - 1, 0)])
    while len(next_stack) < heading_level - 1:
        next_stack.append("")
    next_stack.append(heading_text)
    return next_stack
