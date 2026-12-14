"""Structured library operations shared by HTTP and MCP surfaces."""

from __future__ import annotations

from .config import EMBEDDING_MODEL, RERANK_ENABLED
from .embeddings import embedding_status
from .search import search as do_search
from .store import (
    _get_collection,
    get_collection_name,
    get_document,
    get_neighbor_chunks,
    get_section_chunks,
    list_books as store_list_books,
)

_DEDUP_PREFIX_CHARS = 100
_DEFAULT_SNIPPET_CHARS = 500


def get_library_status() -> dict:
    """Return metadata about the current collection and runtime."""
    collection = _get_collection()
    books = store_list_books()
    embedding = embedding_status()
    return {
        "status": "ok" if embedding["available"] else "degraded",
        "collection_name": get_collection_name(),
        "embedding_model": EMBEDDING_MODEL,
        "embedding": embedding,
        "rerank_enabled": RERANK_ENABLED,
        "books_count": len(books),
        "chunks_count": collection.count(),
        "books": books,
    }


def list_books(query: str | None = None) -> dict:
    """List books, optionally filtered by title or source_stem."""
    books = store_list_books()
    if query:
        query_folded = query.casefold()
        books = [
            book for book in books
            if query_folded in book["source_stem"].casefold()
            or query_folded in book.get("book_title", "").casefold()
        ]
    books.sort(key=lambda book: book.get("book_title", "").casefold())
    return {
        "query": query,
        "total": len(books),
        "books": books,
    }


def search_passages(
    query: str,
    top_k: int = 5,
    book: str | None = None,
    include_text: bool = False,
    snippet_chars: int = _DEFAULT_SNIPPET_CHARS,
) -> dict:
    """Search the library and return structured passage results."""
    results = do_search(query, top_k=top_k, book=book, include_ids=True)
    passages = [
        _serialize_passage(result, include_text=include_text, snippet_chars=snippet_chars)
        for result in results
    ]
    return {
        "query": query,
        "book": book,
        "top_k": top_k,
        "count": len(passages),
        "results": passages,
    }


def get_passage_view(doc_id: str) -> dict | None:
    """Return a single passage with its full text."""
    chunk = get_document(doc_id)
    if chunk is None:
        return None
    return {
        "passage": _serialize_passage(chunk, include_text=True),
    }


def get_section_view(book: str, section: str) -> dict | None:
    """Return the full merged text of a section."""
    chunks = get_section_chunks(book, section)
    if not chunks:
        return None

    chunk_payloads = [
        _serialize_passage(
            {"id": chunk["id"], **chunk},
            include_text=True,
        )
        for chunk in chunks
    ]
    return {
        "book": book,
        "book_title": chunks[0].get("book_title", book),
        "section": section,
        "chunk_count": len(chunk_payloads),
        "chunk_ids": [chunk["doc_id"] for chunk in chunk_payloads],
        "text": merge_chunks_text(chunks),
        "chunks": chunk_payloads,
    }


def expand_passage_context(doc_id: str, before: int = 1, after: int = 1) -> dict | None:
    """Return neighboring chunks around a passage."""
    chunks = get_neighbor_chunks(doc_id, before=before, after=after)
    if not chunks:
        return None

    chunk_payloads = [
        _serialize_passage(
            {"id": chunk["id"], **chunk},
            include_text=True,
        )
        for chunk in chunks
    ]
    center = next(
        (chunk for chunk in chunk_payloads if chunk["doc_id"] == doc_id),
        chunk_payloads[0],
    )
    return {
        "doc_id": doc_id,
        "before": before,
        "after": after,
        "book": center["source_stem"],
        "book_title": center.get("book_title", ""),
        "section": center.get("section", ""),
        "chunk_count": len(chunk_payloads),
        "text": merge_chunks_text(chunks),
        "chunks": chunk_payloads,
    }


def merge_chunks_text(chunks: list[dict]) -> str:
    """Merge chunk text while skipping overlap duplicates."""
    seen: set[str] = set()
    parts: list[str] = []

    for chunk in sorted(chunks, key=lambda item: item.get("chunk_index", 0)):
        text = chunk.get("text", "")
        dedup_key = text[:_DEDUP_PREFIX_CHARS]
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        parts.append(text)

    return "\n\n".join(parts)


def _serialize_passage(
    result: dict,
    *,
    include_text: bool,
    snippet_chars: int = _DEFAULT_SNIPPET_CHARS,
) -> dict:
    text = result.get("text", "")
    payload = {
        "doc_id": result.get("id", ""),
        "source_stem": result.get("source_stem", ""),
        "book_title": result.get("book_title", ""),
        "edition": result.get("edition"),
        "year": result.get("year"),
        "status": result.get("status", "complete"),
        "section": result.get("section", ""),
        "page_start": result.get("page_start", 0),
        "page_end": result.get("page_end", 0),
        "chunk_index": result.get("chunk_index", 0),
        "document_id": result.get("document_id", ""),
        "chapter_id": result.get("chapter_id", ""),
        "chapter_title": result.get("chapter_title", ""),
        "chapter_path": result.get("chapter_path", ""),
        "heading_level": result.get("heading_level", 0),
        "epub_item_href": result.get("epub_item_href", ""),
        "score": float(result.get("score", 0.0)),
        "snippet": _build_snippet(text, snippet_chars),
    }
    if include_text:
        payload["text"] = text
    return payload


def _build_snippet(text: str, snippet_chars: int) -> str:
    compact = " ".join(text.split())
    if len(compact) <= snippet_chars:
        return compact
    return compact[:snippet_chars].rstrip() + " ..."
