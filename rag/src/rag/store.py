"""ChromaDB vector store wrapper."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import chromadb
from chromadb.config import Settings

from . import lexical
from .sections import normalize_section_name

from .config import (
    CHROMADB_DIR,
    CHUNK_OVERLAP_CHARS,
    CHUNK_TARGET_CHARS,
    COLLECTION_NAME,
    EMBEDDING_DIM,
    EMBEDDING_DOCUMENT_PREFIX,
    EMBEDDING_MODEL,
    EMBEDDING_QUERY_PREFIX,
    MANIFEST_PATH,
    RERANKER_MODEL,
)

_client: chromadb.ClientAPI | None = None
# Reads that span the whole collection go through iter_chunks() in pages:
# an unpaged col.get() binds one SQL variable per row and fails past SQLite's
# variable limit ("too many SQL variables") once the library grows.
_READ_PAGE_SIZE = 1000


def _get_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        CHROMADB_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(
            path=str(CHROMADB_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


def _get_collection() -> chromadb.Collection:
    client = _get_client()
    _ensure_manifest(COLLECTION_NAME)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def get_collection_name() -> str:
    """Return the active collection name (versioned by embedding model/dim)."""
    return COLLECTION_NAME


_MANIFEST_IDENTITY_KEYS = (
    "embedding_model",
    "embedding_dim",
    "distance",
    "query_prefix",
    "document_prefix",
)
# Entries written before prompts were recorded used no prefixes.
_MANIFEST_DEFAULTS = {"query_prefix": "", "document_prefix": ""}


def _expected_manifest_entry() -> dict:
    return {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "distance": "cosine",
        "query_prefix": EMBEDDING_QUERY_PREFIX,
        "document_prefix": EMBEDDING_DOCUMENT_PREFIX,
        "reranker_model": RERANKER_MODEL,
        "chunk_target_chars": CHUNK_TARGET_CHARS,
        "chunk_overlap_chars": CHUNK_OVERLAP_CHARS,
    }


def _load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {"default_collection": COLLECTION_NAME, "collections": {}}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _ensure_manifest(collection_name: str) -> None:
    manifest = _load_manifest()
    collections = manifest.setdefault("collections", {})
    manifest.setdefault("default_collection", collection_name)

    current = collections.get(collection_name)
    expected = _expected_manifest_entry()

    if current is not None:
        def recorded(key: str):
            return current.get(key, _MANIFEST_DEFAULTS.get(key))

        mismatch_keys = [
            key for key in _MANIFEST_IDENTITY_KEYS if recorded(key) != expected.get(key)
        ]
        if mismatch_keys:
            details = ", ".join(
                f"{key}: expected {expected[key]!r}, found {recorded(key)!r}"
                for key in mismatch_keys
            )
            raise RuntimeError(
                f"Collection manifest mismatch for '{collection_name}': {details}"
            )
        merged = {**current, **expected}
        if merged != current:
            collections[collection_name] = merged
    else:
        collections[collection_name] = expected

    if manifest.get("default_collection") != collection_name:
        manifest["default_collection"] = collection_name

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _validate_embedding_dim(embedding: list[float]) -> None:
    if EMBEDDING_DIM and len(embedding) != EMBEDDING_DIM:
        raise ValueError(
            f"Embedding dimension mismatch: expected {EMBEDDING_DIM}, got {len(embedding)}"
        )


def add(
    ids: list[str],
    embeddings: list[list[float]],
    documents: list[str],
    metadatas: list[dict],
) -> None:
    """Add chunks to the collection."""
    if embeddings:
        dims = {len(vec) for vec in embeddings}
        if len(dims) != 1:
            raise ValueError(f"Inconsistent embedding dimensions in batch: {sorted(dims)}")
        _validate_embedding_dim(embeddings[0])

    col = _get_collection()
    # ChromaDB has a batch limit; upsert in batches of 500
    batch_size = 500
    for i in range(0, len(ids), batch_size):
        col.upsert(
            ids=ids[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size],
            documents=documents[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )
    lexical.upsert(ids, documents, metadatas)


def count() -> int:
    """Number of chunks in the collection."""
    return _get_collection().count()


def get_chunks_by_ids(ids: list[str]) -> dict[str, tuple[str, dict]]:
    """Fetch (document, metadata) for the given chunk ids, keyed by id."""
    if not ids:
        return {}
    page = _get_collection().get(ids=ids, include=["documents", "metadatas"])
    return {
        doc_id: (document, metadata)
        for doc_id, document, metadata in zip(
            page["ids"], page["documents"], page["metadatas"]
        )
    }


def query(
    embedding: list[float],
    top_k: int = 5,
    where: dict | None = None,
) -> dict:
    """Query the collection. Returns ChromaDB result dict."""
    _validate_embedding_dim(embedding)
    col = _get_collection()
    kwargs: dict = dict(
        query_embeddings=[embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    if where:
        kwargs["where"] = where
    return col.query(**kwargs)


def delete_by_source(source_stem: str) -> int:
    """Delete all chunks for a given source_stem. Returns count deleted."""
    col = _get_collection()
    results = col.get(where={"source_stem": source_stem}, include=[])
    if not results["ids"]:
        return 0
    deleted = len(results["ids"])
    col.delete(ids=results["ids"])
    lexical.delete_source(source_stem)
    return deleted


def rename_source(source_stem: str, new_source: str) -> int:
    """Move a book's chunks to the source_stem of a renamed file, keeping embeddings.

    new_source is the new file name; chunk IDs and source/source_stem metadata
    follow it. Returns the number of chunks moved.
    """
    new_stem = Path(new_source).stem
    if new_stem == source_stem:
        return 0
    col = _get_collection()
    if col.get(where={"source_stem": new_stem}, limit=1, include=[])["ids"]:
        raise ValueError(f"'{new_stem}' is already in the index")

    prefix = f"{source_stem}__"
    moved = 0
    offset = 0
    while True:
        page = col.get(
            where={"source_stem": source_stem},
            include=["documents", "metadatas", "embeddings"],
            limit=_READ_PAGE_SIZE,
            offset=offset,
        )
        ids = page.get("ids") or []
        if not ids:
            break
        # Old chunks stay until every page is copied, so paging over them is stable.
        add(
            ids=[f"{new_stem}__{doc_id.removeprefix(prefix)}" for doc_id in ids],
            embeddings=[[float(x) for x in vec] for vec in page["embeddings"]],
            documents=list(page["documents"]),
            metadatas=[
                {**meta, "source": new_source, "source_stem": new_stem}
                for meta in page["metadatas"]
            ],
        )
        moved += len(ids)
        offset += len(ids)
    delete_by_source(source_stem)
    return moved


def update_book_title(source_stem: str, book_title: str) -> int:
    """Set book_title on every chunk of a book without touching embeddings.

    Returns the number of chunks whose title changed.
    """
    return update_book_metadata(source_stem, {"book_title": book_title})


def update_book_metadata(source_stem: str, updates: dict[str, str | int | None]) -> int:
    """Set metadata keys on every chunk of a book without touching embeddings.

    A value of None removes the key. Returns the number of chunks that changed.
    """
    col = _get_collection()
    results = col.get(where={"source_stem": source_stem}, include=["metadatas"])
    changed_ids: list[str] = []
    for doc_id, meta in zip(results["ids"], results["metadatas"]):
        if any(meta.get(key) != value for key, value in updates.items()):
            changed_ids.append(doc_id)

    # Chroma merges the given keys into the stored metadata; None deletes a key.
    batch_size = 500
    for i in range(0, len(changed_ids), batch_size):
        batch = changed_ids[i : i + batch_size]
        col.update(ids=batch, metadatas=[dict(updates) for _ in batch])
    if changed_ids and "book_title" in updates:
        lexical.set_book_title(changed_ids, updates["book_title"] or "")
    return len(changed_ids)


def chunk_result(doc_id: str, text: str, meta: dict) -> dict:
    """The search-result shape of a stored chunk, shared by dense and lexical retrieval."""
    return {
        "id": doc_id,
        "text": text,
        "source_stem": meta["source_stem"],
        "book_title": meta.get("book_title", ""),
        "edition": meta.get("edition"),
        "year": meta.get("year"),
        "status": meta.get("status", "complete"),
        "page_start": meta["page_start"],
        "page_end": meta["page_end"],
        "chunk_index": meta.get("chunk_index", 0),
        "section": normalize_section_name(meta.get("section", "")),
        "document_id": meta.get("document_id", ""),
        "chapter_id": meta.get("chapter_id", ""),
        "chapter_title": meta.get("chapter_title", ""),
        "chapter_path": meta.get("chapter_path", ""),
        "heading_level": meta.get("heading_level", 0),
        "epub_item_href": meta.get("epub_item_href", ""),
    }


def get_section_chunks(source_stem: str, section: str) -> list[dict]:
    """Get all chunks for a given (source_stem, section), ordered by chunk_index."""
    col = _get_collection()
    results = col.get(
        where={"$and": [{"source_stem": source_stem}, {"section": section}]},
        include=["documents", "metadatas"],
    )
    if not results["ids"]:
        return []
    chunks = []
    for doc_id, doc, meta in zip(results["ids"], results["documents"], results["metadatas"]):
        chunks.append({"id": doc_id, "text": doc, **meta})
    chunks.sort(key=lambda c: c.get("chunk_index", 0))
    return chunks


def get_document(doc_id: str) -> dict | None:
    """Return a single chunk by ID."""
    col = _get_collection()
    result = col.get(ids=[doc_id], include=["documents", "metadatas"])
    if not result["ids"]:
        return None
    return {
        "id": result["ids"][0],
        "text": result["documents"][0],
        **result["metadatas"][0],
    }


def get_neighbor_chunks(doc_id: str, before: int = 1, after: int = 1) -> list[dict]:
    """Return adjacent chunks around a chunk ID, ordered by chunk_index."""
    center = get_document(doc_id)
    if center is None:
        return []

    source_stem = center["source_stem"]
    center_index = int(center.get("chunk_index", 0))
    min_index = max(0, center_index - max(0, before))
    max_index = center_index + max(0, after)

    col = _get_collection()
    results = col.get(
        where={"source_stem": source_stem},
        include=["documents", "metadatas"],
    )
    if not results["ids"]:
        return []

    chunks: list[dict] = []
    for chunk_id, doc, meta in zip(
        results["ids"],
        results["documents"],
        results["metadatas"],
    ):
        chunk_index = int(meta.get("chunk_index", 0))
        if min_index <= chunk_index <= max_index:
            chunks.append({
                "id": chunk_id,
                "text": doc,
                **meta,
            })

    chunks.sort(key=lambda chunk: chunk.get("chunk_index", 0))
    return chunks


def iter_chunks(
    *,
    where: dict | None = None,
    include_documents: bool = False,
    page_size: int = _READ_PAGE_SIZE,
) -> Iterator[tuple[str, str | None, dict]]:
    """Yield (id, document, metadata) for every matching chunk, one page at a time.

    document is None unless include_documents is set.
    """
    col = _get_collection()
    include = ["documents", "metadatas"] if include_documents else ["metadatas"]
    offset = 0
    while True:
        kwargs: dict = {"include": include, "limit": page_size, "offset": offset}
        if where:
            kwargs["where"] = where
        page = col.get(**kwargs)
        ids = page.get("ids") or []
        if not ids:
            return
        metadatas = page.get("metadatas") or []
        documents = page.get("documents") if include_documents else None
        for i, doc_id in enumerate(ids):
            yield doc_id, documents[i] if documents else None, metadatas[i]
        offset += len(ids)


def list_books() -> list[dict]:
    """List unique books in the collection."""
    books: dict[str, dict] = {}
    for _, _, meta in iter_chunks():
        stem = meta["source_stem"]
        if stem not in books:
            books[stem] = {
                "source_stem": stem,
                "source": meta.get("source", ""),
                "book_title": meta.get("book_title", ""),
                "edition": meta.get("edition"),
                "year": meta.get("year"),
                "status": meta.get("status", "complete"),
                "chunks": 0,
            }
        books[stem]["chunks"] += 1
    return list(books.values())

