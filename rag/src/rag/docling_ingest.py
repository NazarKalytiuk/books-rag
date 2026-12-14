"""Direct PDF → RAG ingest pipeline using Docling + Apple Vision OCR.

Converts PDF to a structured DoclingDocument using OcrMac (Apple Vision),
then chunks with Docling's HybridChunker, filters out non-content pages
(title, TOC, index), embeds with the configured Ollama embedding model,
and stores in ChromaDB.
"""

from __future__ import annotations

from pathlib import Path

from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import OcrMacOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from . import embeddings, store
from .config import CHUNKER_TOKENIZER
from .sections import normalize_section_name


def ingest_pdf(
    path: str | Path,
    title: str | None = None,
    skip_pages: set[int] | None = None,
    max_tokens: int = 512,
    ocr_langs: list[str] | None = None,
) -> dict:
    """Ingest a PDF book directly into the vector store.

    Uses Docling + Apple Vision OCR for parsing, then:
      1. Chunks with HybridChunker (tokenizer-aware)
      2. Filters out non-content pages
      3. Embeds with the configured Ollama embedding model
      4. Stores in ChromaDB

    Returns a summary dict.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    source = path.name
    source_stem = path.stem
    book_title = title or source_stem

    if skip_pages is None:
        skip_pages = set()
    if ocr_langs is None:
        ocr_langs = ["ru-RU", "en-US"]

    # --- Convert PDF with Docling ---
    # OcrMac (Apple Vision) is used only for pages without embedded text.
    # Most published PDFs have embedded text, so OCR is rarely needed.
    ocr_options = OcrMacOptions(lang=ocr_langs)
    pipeline_options = PdfPipelineOptions(ocr_options=ocr_options)
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )

    result = converter.convert(str(path))
    doc = result.document

    # --- Chunk with Docling's HybridChunker ---
    chunker = HybridChunker(
        tokenizer=CHUNKER_TOKENIZER,
        max_tokens=max_tokens,
        merge_peers=True,
    )
    raw_chunks = list(chunker.chunk(doc))

    # --- Filter and extract ---
    filtered = []
    section = ""
    for chunk in raw_chunks:
        # Track the section in document order, including chunks dropped
        # below, so a chunk under an artifact label keeps the real section.
        section = _chunk_section(chunk, section)
        page_no = _get_page(chunk)
        if page_no in skip_pages:
            continue

        text = chunk.text.strip()
        if not text or len(text) < 50:
            continue

        # Skip chunks that look like index entries (many semicolons + page numbers)
        if _looks_like_index(text):
            continue

        filtered.append({
            "text": text,
            "page": page_no,
            "heading": section,
        })

    if not filtered:
        return {"source_stem": source_stem, "book_title": book_title, "chunks": 0}

    # --- Embed ---
    texts = [c["text"] for c in filtered]
    vecs = embeddings.embed_passages(texts)

    # --- Store ---
    ids = [f"{source_stem}__{i:04d}" for i in range(len(filtered))]
    metadatas = [
        {
            "source": source,
            "source_stem": source_stem,
            "book_title": book_title,
            "page_start": c["page"],
            "page_end": c["page"],
            "chunk_index": i,
            "section": c["heading"],
        }
        for i, c in enumerate(filtered)
    ]

    store.add(ids=ids, embeddings=vecs, documents=texts, metadatas=metadatas)

    return {
        "source_stem": source_stem,
        "book_title": book_title,
        "chunks": len(filtered),
    }


# Standalone link labels that ebook-to-PDF conversions keep in the body text
# and Docling's layout model classifies as section headers. They are not part
# of the book's structure: Pearson/InformIT titles put "Click here to view
# code image" before every code listing.
_ARTIFACT_HEADINGS = frozenset({
    "click here to view code image",
})


def _is_artifact_heading(heading: str) -> bool:
    return " ".join(heading.split()).casefold() in _ARTIFACT_HEADINGS


def _chunk_section(chunk, previous_section: str) -> str:
    """Return the innermost real heading of a chunk.

    Artifact labels are skipped in favour of the enclosing heading. Docling
    PDF headings are usually flat (one level), so when the only heading is an
    artifact the chunk stays in the previous chunk's section.
    """
    headings = chunk.meta.headings or []
    if not headings:
        return ""
    for heading in reversed(headings):
        if not _is_artifact_heading(heading):
            return normalize_section_name(heading)
    return previous_section


def _get_page(chunk) -> int:
    """Extract page number from a Docling chunk."""
    if chunk.meta.doc_items:
        item = chunk.meta.doc_items[0]
        if item.prov:
            return item.prov[0].page_no
    return 0


def _looks_like_index(text: str) -> bool:
    """Heuristic: chunk is index content (term; page; page)."""
    lines = text.strip().split("\n")
    if len(lines) < 3:
        return False
    semicolon_lines = sum(1 for l in lines if ";" in l)
    return semicolon_lines / len(lines) > 0.4
