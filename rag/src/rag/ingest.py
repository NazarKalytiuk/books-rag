"""Ingest pipeline: read → preprocess → chunk → embed → store."""

from __future__ import annotations

from pathlib import Path

from . import embeddings, store
from .chunker import chunk_markdown
from .preprocess import preprocess_book


def ingest_book(
    path: str | Path,
    title: str | None = None,
    skip_pages: set[int] | None = None,
) -> dict:
    """Ingest a markdown book into the vector store.

    Returns a summary dict with source_stem, title, and chunk count.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    source = path.name
    source_stem = path.stem
    book_title = title or source_stem

    # Preprocess: clean OCR artifacts, add headings, filter noise
    clean_text = preprocess_book(raw_text, skip_pages=skip_pages)

    # Chunk
    chunks = chunk_markdown(clean_text, source=source)
    if not chunks:
        return {"source_stem": source_stem, "book_title": book_title, "chunks": 0}

    # Embed
    texts = [c.text for c in chunks]
    vecs = embeddings.embed_passages(texts)

    # Prepare for store
    ids = [f"{source_stem}__{c.chunk_index:04d}" for c in chunks]
    metadatas = [
        {
            "source": source,
            "source_stem": source_stem,
            "book_title": book_title,
            "page_start": c.page_start,
            "page_end": c.page_end,
            "chunk_index": c.chunk_index,
            "section": c.section,
        }
        for c in chunks
    ]

    # Store
    store.add(ids=ids, embeddings=vecs, documents=texts, metadatas=metadatas)

    return {
        "source_stem": source_stem,
        "book_title": book_title,
        "chunks": len(chunks),
    }
