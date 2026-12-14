"""In-memory stand-in for a ChromaDB collection, for tests of store and lexical."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rag import lexical, store
from rag.config import EMBEDDING_DIM

# Stands in for SQLite's bound-variable limit: an unpaged read of more rows
# than this fails the way ChromaDB does ("too many SQL variables").
ROW_LIMIT = 1500

ZERO_VECTOR = [0.0] * (EMBEDDING_DIM or 1)


def chunk_meta(source_stem: str, index: int, **extra) -> dict:
    meta = {
        "source_stem": source_stem,
        "book_title": source_stem.title(),
        "section": "Section",
        "chapter_path": "Section",
        "page_start": 0,
        "page_end": 0,
        "chunk_index": index,
    }
    meta.update(extra)
    return meta


class FakeCollection:
    def __init__(self) -> None:
        self.rows: dict[str, tuple[str, dict]] = {}
        self.embeddings: dict[str, list[float] | None] = {}
        self.calls: list[dict] = []

    def count(self) -> int:
        return len(self.rows)

    def upsert(self, ids, documents, metadatas, embeddings=None) -> None:
        for i, (doc_id, document, metadata) in enumerate(zip(ids, documents, metadatas)):
            self.rows[doc_id] = (document, dict(metadata))
            self.embeddings[doc_id] = list(embeddings[i]) if embeddings else None

    def update(self, ids, metadatas) -> None:
        # Like Chroma: given keys are merged into the stored metadata, None deletes one.
        for doc_id, updates in zip(ids, metadatas):
            merged = {**self.rows[doc_id][1], **updates}
            self.rows[doc_id] = (
                self.rows[doc_id][0],
                {key: value for key, value in merged.items() if value is not None},
            )

    def delete(self, ids) -> None:
        for doc_id in ids:
            self.rows.pop(doc_id, None)
            self.embeddings.pop(doc_id, None)

    def get(self, ids=None, where=None, include=None, limit=None, offset=0):
        self.calls.append({"ids": ids, "where": where, "limit": limit, "offset": offset})
        items = list(self.rows.items())
        if ids is not None:
            items = [(i, self.rows[i]) for i in ids if i in self.rows]
        if where:
            items = [
                item for item in items
                if all(item[1][1].get(key) == value for key, value in where.items())
            ]
        items = items[offset:] if limit is None else items[offset : offset + limit]
        if len(items) > ROW_LIMIT:
            raise RuntimeError("too many SQL variables")
        include = include or []
        return {
            "ids": [doc_id for doc_id, _ in items],
            "documents": [row[0] for _, row in items] if "documents" in include else None,
            "metadatas": [row[1] for _, row in items] if "metadatas" in include else None,
            "embeddings": (
                [self.embeddings[doc_id] for doc_id, _ in items] if "embeddings" in include else None
            ),
        }


class StoreTestCase(unittest.TestCase):
    """Points store at a FakeCollection and lexical at a temporary index file."""

    def setUp(self) -> None:
        self.col = FakeCollection()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for patcher in (
            mock.patch.object(store, "_get_collection", return_value=self.col),
            mock.patch.object(lexical, "CHROMADB_DIR", Path(tmp.name)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        lexical.clear_cache()
        self.addCleanup(lexical.clear_cache)

    def add(self, source_stem: str, texts: list[str], **meta_extra) -> list[str]:
        start = sum(1 for _, meta in self.col.rows.values() if meta["source_stem"] == source_stem)
        ids = [f"{source_stem}__{start + i:04d}" for i in range(len(texts))]
        metas = [chunk_meta(source_stem, start + i, **meta_extra) for i in range(len(texts))]
        store.add(ids, [ZERO_VECTOR] * len(ids), texts, metas)
        return ids
