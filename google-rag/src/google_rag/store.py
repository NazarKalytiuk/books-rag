"""Vector store wrapper for the Google RAG subproject."""

from __future__ import annotations

import json

import chromadb
from chromadb.config import Settings

from . import doc_cache
from .config import (
    CHROMADB_DIR,
    COLLECTION_NAME,
    COLLECTION_NAMESPACE,
    GOOGLE_EMBEDDING_DIM,
    GOOGLE_EMBEDDING_MODEL,
    MANIFEST_PATH,
    VECTOR_BACKEND,
)
from .sections import normalize_section_name
from . import vertex_vector_search

_client: chromadb.ClientAPI | None = None
_LIST_BOOKS_PAGE_SIZE = 1000


def _ensure_backend() -> None:
    if VECTOR_BACKEND not in {"chroma", "vertex_vector_search"}:
        raise NotImplementedError(
            f"Unsupported VECTOR_BACKEND={VECTOR_BACKEND!r}. "
            "Supported backends: 'chroma', 'vertex_vector_search'."
        )


def _get_client() -> chromadb.ClientAPI:
    _ensure_backend()
    if VECTOR_BACKEND != "chroma":
        raise RuntimeError("_get_client is only available for the chroma backend")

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
    active_name = _resolve_collection_name(client)
    _ensure_manifest(active_name)
    return client.get_or_create_collection(
        name=active_name,
        metadata={"hnsw:space": "cosine"},
    )


def get_collection_name() -> str:
    if VECTOR_BACKEND == "vertex_vector_search":
        return COLLECTION_NAME
    return _resolve_collection_name(_get_client())


def _expected_manifest_entry() -> dict:
    return {
        "embedding_model": GOOGLE_EMBEDDING_MODEL,
        "embedding_dim": GOOGLE_EMBEDDING_DIM,
        "distance": _distance_name(),
        "vector_backend": VECTOR_BACKEND,
    }


def _distance_name() -> str:
    if VECTOR_BACKEND == "vertex_vector_search":
        return "dot_product_unit_l2_norm"
    return "cosine"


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
        mismatch_keys = [
            key
            for key in ("embedding_model", "embedding_dim", "distance", "vector_backend")
            if current.get(key) != expected.get(key)
        ]
        if mismatch_keys:
            details = ", ".join(
                f"{key}: expected {expected[key]!r}, found {current.get(key)!r}"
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

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _resolve_collection_name(client: chromadb.ClientAPI) -> str:
    target = COLLECTION_NAME
    if _collection_has_data(client, target):
        return target

    if COLLECTION_NAMESPACE != target and _collection_has_data(client, COLLECTION_NAMESPACE):
        return COLLECTION_NAMESPACE

    return target


def _collection_has_data(client: chromadb.ClientAPI, name: str) -> bool:
    try:
        collection = client.get_collection(name=name)
    except Exception:
        return False
    return collection.count() > 0


def _validate_embedding_dim(embedding: list[float]) -> None:
    if len(embedding) != GOOGLE_EMBEDDING_DIM:
        raise ValueError(
            f"Embedding dimension mismatch: expected {GOOGLE_EMBEDDING_DIM}, got {len(embedding)}"
        )


def add(
    ids: list[str],
    embeddings: list[list[float]],
    documents: list[str],
    metadatas: list[dict],
) -> None:
    if embeddings:
        dims = {len(vec) for vec in embeddings}
        if len(dims) != 1:
            raise ValueError(f"Inconsistent embedding dimensions in batch: {sorted(dims)}")
        _validate_embedding_dim(embeddings[0])

    _ensure_manifest(COLLECTION_NAME)

    if VECTOR_BACKEND == "chroma":
        doc_cache.upsert_documents([
            {"id": doc_id, "text": document, "metadata": metadata}
            for doc_id, document, metadata in zip(ids, documents, metadatas)
        ])
        col = _get_collection()
        batch_size = 500
        for start in range(0, len(ids), batch_size):
            col.upsert(
                ids=ids[start : start + batch_size],
                embeddings=embeddings[start : start + batch_size],
                documents=documents[start : start + batch_size],
                metadatas=metadatas[start : start + batch_size],
            )
    else:
        vertex_vector_search.upsert_datapoints([
            {"id": doc_id, "embedding": embedding}
            for doc_id, embedding in zip(ids, embeddings)
        ])
        doc_cache.upsert_documents([
            {"id": doc_id, "text": document, "metadata": metadata}
            for doc_id, document, metadata in zip(ids, documents, metadatas)
        ])

    _invalidate_search_caches()


def query(
    embedding: list[float],
    top_k: int = 5,
    where: dict | None = None,
) -> dict:
    _validate_embedding_dim(embedding)
    if VECTOR_BACKEND == "chroma":
        col = _get_collection()
        kwargs: dict = {
            "query_embeddings": [embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        return col.query(**kwargs)

    neighbors = vertex_vector_search.find_neighbors(embedding, top_k)
    docs_by_id = {
        item["id"]: item for item in doc_cache.get_documents_by_ids([n["id"] for n in neighbors])
    }

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []
    distances: list[float] = []

    for neighbor in neighbors:
        item = docs_by_id.get(neighbor["id"])
        if item is None:
            continue
        if where and item["metadata"].get("source_stem") != where.get("source_stem"):
            continue
        ids.append(item["id"])
        documents.append(item["text"])
        metadatas.append(item["metadata"])
        distances.append(-neighbor["distance"])

    return {
        "ids": [ids],
        "documents": [documents],
        "metadatas": [metadatas],
        "distances": [distances],
    }


def list_books() -> list[dict]:
    if VECTOR_BACKEND == "vertex_vector_search":
        return doc_cache.list_books()

    col = _get_collection()
    books: dict[str, dict] = {}
    offset = 0

    while True:
        page = col.get(
            include=["metadatas"],
            limit=_LIST_BOOKS_PAGE_SIZE,
            offset=offset,
        )
        metadatas = page.get("metadatas") or []
        if not metadatas:
            break

        for meta in metadatas:
            stem = meta["source_stem"]
            if stem not in books:
                books[stem] = {
                    "source_stem": stem,
                    "source": meta.get("source", ""),
                    "book_title": meta.get("book_title", ""),
                    "chunks": 0,
                }
            books[stem]["chunks"] += 1

        offset += len(metadatas)

    return list(books.values())


def delete_by_source(source_stem: str) -> int:
    if VECTOR_BACKEND == "vertex_vector_search":
        removed_ids = doc_cache.delete_by_source(source_stem)
        if removed_ids:
            vertex_vector_search.remove_datapoints(removed_ids)
        _invalidate_search_caches()
        return len(removed_ids)

    col = _get_collection()
    results = col.get(where={"source_stem": source_stem}, include=[])
    if not results["ids"]:
        return 0
    count = len(results["ids"])
    col.delete(ids=results["ids"])
    _invalidate_search_caches()
    return count


def get_corpus_documents(book: str | None = None) -> list[dict]:
    if VECTOR_BACKEND == "vertex_vector_search":
        return doc_cache.get_documents(book=book)

    col = _get_collection()
    kwargs: dict = {"include": ["documents", "metadatas"]}
    if book:
        kwargs["where"] = {"source_stem": book}
    raw = col.get(**kwargs)

    ids = raw.get("ids", [])
    docs = raw.get("documents", [])
    metas = raw.get("metadatas", [])
    return [
        {"id": doc_id, "text": text, "metadata": meta}
        for doc_id, text, meta in zip(ids, docs, metas)
    ]


def format_result(doc_id: str, text: str, meta: dict, distance: float) -> dict:
    return {
        "id": doc_id,
        "text": text,
        "source_stem": meta["source_stem"],
        "book_title": meta.get("book_title", ""),
        "page_start": meta.get("page_start", 0),
        "page_end": meta.get("page_end", 0),
        "chunk_index": meta.get("chunk_index", 0),
        "section": normalize_section_name(meta.get("section", "")),
        "document_id": meta.get("document_id", ""),
        "chapter_id": meta.get("chapter_id", ""),
        "chapter_title": meta.get("chapter_title", ""),
        "chapter_path": meta.get("chapter_path", ""),
        "heading_level": meta.get("heading_level", 0),
        "epub_item_href": meta.get("epub_item_href", ""),
        "score_dense": _distance_to_score(distance),
        "score": _distance_to_score(distance),
    }


def _distance_to_score(distance: float) -> float:
    if VECTOR_BACKEND == "vertex_vector_search":
        return -distance
    return 1 - distance


def _invalidate_search_caches() -> None:
    try:
        from . import lexical
        lexical.clear_cache()
    except Exception:
        pass
