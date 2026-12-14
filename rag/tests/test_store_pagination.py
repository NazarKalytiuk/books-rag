"""Whole-collection reads must be paged.

An unpaged ChromaDB get() binds one SQL variable per row and fails with
"too many SQL variables" once the collection outgrows SQLite's limit.
"""

from __future__ import annotations

import unittest
from unittest import mock

from rag import agent_search, lexical, store

from fakes import ROW_LIMIT, StoreTestCase, chunk_meta


class IterChunksTest(StoreTestCase):
    def setUp(self) -> None:
        super().setUp()
        # Bypass store.add so the setup itself does not touch the lexical index.
        for i in range(ROW_LIMIT * 2 + 100):
            self.col.rows[f"book{i % 3}__{i:04d}"] = (
                f"chunk {i} about bounded context and aggregates",
                chunk_meta(f"book{i % 3}", i),
            )
        self.total = len(self.col.rows)

    def test_yields_every_chunk_in_pages(self) -> None:
        chunks = list(store.iter_chunks(include_documents=True, page_size=300))
        self.assertEqual(len({doc_id for doc_id, _, _ in chunks}), self.total)
        self.assertTrue(all(call["limit"] == 300 for call in self.col.calls))

    def test_where_filter_is_applied_to_every_page(self) -> None:
        chunks = list(store.iter_chunks(where={"source_stem": "book1"}, page_size=300))
        self.assertEqual(len(chunks), sum(1 for i in range(self.total) if i % 3 == 1))
        self.assertTrue(all(meta["source_stem"] == "book1" for _, _, meta in chunks))
        self.assertIsNone(chunks[0][1])

    def test_list_books_counts_past_the_row_limit(self) -> None:
        books = {b["source_stem"]: b["chunks"] for b in store.list_books()}
        self.assertEqual(sum(books.values()), self.total)

    def test_lexical_rebuild_reads_past_the_row_limit(self) -> None:
        self.assertEqual(lexical.rebuild(), self.total)

    def test_agent_grep_scans_past_the_row_limit(self) -> None:
        last_id = list(self.col.rows)[-1]
        self.col.rows[last_id] = ("unique needle", self.col.rows[last_id][1])
        matches = agent_search._tool_grep_corpus({"pattern": "needle"}, book=None)
        self.assertEqual([m["id"] for m in matches], [last_id])


if __name__ == "__main__":
    unittest.main()
