"""EPUB ingest pipeline for the Google RAG subproject."""

from __future__ import annotations

import re
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub

from . import embeddings, store
from .chunker import chunk_markdown
from .config import EPUB_CHUNK_MAX_CHARS, EPUB_CHUNK_OVERLAP_CHARS
from .sections import normalize_section_name


def ingest_epub(path: str | Path, title: str | None = None) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    source = path.name
    source_stem = path.stem
    book_title = title

    book = _read_epub_with_fallback(path)
    if not book_title:
        meta = book.get_metadata("DC", "title")
        book_title = meta[0][0] if meta else source_stem

    chunk_records: list[dict] = []
    chunk_index = 0

    for item in _iter_spine_document_items(book):
        html = item.get_content().decode("utf-8", errors="replace")
        markdown = _html_to_markdown(html)
        if not markdown.strip():
            continue

        document_meta = _extract_document_metadata(item, markdown)
        if _should_skip_document(markdown, document_meta):
            continue

        compact_markdown = _split_long_paragraphs(markdown)
        for chunk in chunk_markdown(compact_markdown):
            chunk_records.append({
                "id": f"{source_stem}__{chunk_index:04d}",
                "text": chunk.text,
                "title": _chunk_title(book_title, chunk.section),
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

    if not chunk_records:
        return {"source_stem": source_stem, "book_title": book_title, "chunks": 0}

    texts = [record["text"] for record in chunk_records]
    titles = [record["title"] for record in chunk_records]
    vectors = embeddings.embed_passages(texts, titles=titles)

    ids = [record["id"] for record in chunk_records]
    metadatas = [record["metadata"] for record in chunk_records]
    store.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metadatas)

    return {
        "source_stem": source_stem,
        "book_title": book_title,
        "chunks": len(chunk_records),
    }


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
        return epub.read_epub(str(path), options={"ignore_ncx": True})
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
            return epub.read_epub(str(repaired_path), options={"ignore_ncx": True})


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


def _html_to_markdown(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup.find_all(["script", "style"]):
        tag.decompose()

    lines: list[str] = []
    for element in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "blockquote", "pre"]):
        text = element.get_text(separator=" ", strip=True)
        if not text:
            continue

        tag = element.name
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


def _extract_document_metadata(item: epub.EpubHtml, markdown: str) -> dict[str, str]:
    item_id = item.get_id() or ""
    item_href = getattr(item, "file_name", "") or item.get_name() or item_id
    chapter_title = ""

    for line in markdown.splitlines():
        if not line.startswith("#"):
            continue
        heading_text = normalize_section_name(line.lstrip("#").strip())
        if heading_text:
            chapter_title = heading_text
            break

    if not chapter_title:
        chapter_title = Path(item_href).stem.replace("_", " ").replace("-", " ").strip()

    document_id = item_id or item_href or chapter_title
    return {
        "document_id": document_id,
        "chapter_id": document_id,
        "chapter_title": chapter_title,
        "epub_item_href": item_href,
    }


def _should_skip_document(markdown: str, document_meta: dict[str, str]) -> bool:
    text = markdown.strip()
    if not text:
        return True

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) <= 2 and sum(len(line) for line in lines) < 80:
        return True

    chapter_title = document_meta.get("chapter_title", "").casefold()
    if chapter_title in {"contents", "table of contents", "index"}:
        return True

    item_href = document_meta.get("epub_item_href", "").casefold()
    return any(marker in item_href for marker in ("nav.", "toc", "contents", "cover", "title_page"))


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


def _chunk_title(book_title: str, section: str) -> str:
    if section:
        return f"{book_title} - {section}"
    return book_title
