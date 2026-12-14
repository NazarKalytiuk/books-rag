"""SQLite FTS5 lexical index: ranking and staying in step with store writes."""

from __future__ import annotations

import unittest

from rag import lexical, store

from fakes import ZERO_VECTOR, StoreTestCase


class LexicalSearchTest(StoreTestCase):
    def test_ranks_matching_chunk_first(self) -> None:
        self.add("ddd", ["aggregates guard invariants", "a bounded context owns its model"])
        results = lexical.search("bounded context", top_k=5)
        self.assertEqual(results[0]["id"], "ddd__0001")
        self.assertGreater(results[0]["score_lexical"], 0)

    def test_stemming_matches_inflected_forms(self) -> None:
        self.add("gof", ["the observer pattern decouples subjects"])
        self.assertEqual([r["id"] for r in lexical.search("observer patterns")], ["gof__0000"])

    def test_section_heading_outweighs_body(self) -> None:
        self.add("a", ["mentions caching once in passing among many other words here"])
        self.add("b", ["unrelated body text about something else entirely here"], section="Caching")
        self.assertEqual(lexical.search("caching", top_k=2)[0]["source_stem"], "b")

    def test_table_of_contents_is_demoted(self) -> None:
        self.add("toc", ["sagas"], section="Table of Contents")
        self.add("body", ["sagas"], section="Sagas in practice")
        self.assertEqual(lexical.search("sagas", top_k=2)[0]["source_stem"], "body")

    def test_book_filter(self) -> None:
        self.add("one", ["event sourcing snapshots"])
        self.add("two", ["event sourcing snapshots"])
        results = lexical.search("snapshots", top_k=5, book="two")
        self.assertEqual({r["source_stem"] for r in results}, {"two"})

    def test_fts_syntax_in_query_is_inert(self) -> None:
        self.add("q", ["near the column"])
        self.assertEqual(len(lexical.search('NEAR("column" AND) OR * -x:', top_k=5)), 1)

    def test_query_without_terms_returns_nothing(self) -> None:
        self.add("q", ["text"])
        self.assertEqual(lexical.search("? !"), [])


class LexicalSyncTest(StoreTestCase):
    def test_delete_by_source_removes_book_from_index(self) -> None:
        self.add("keep", ["outbox pattern"])
        self.add("drop", ["outbox pattern"])
        store.delete_by_source("drop")
        self.assertEqual({r["source_stem"] for r in lexical.search("outbox")}, {"keep"})

    def test_reingest_replaces_chunk_text(self) -> None:
        ids = self.add("book", ["leader election"])
        store.add(ids, [ZERO_VECTOR], ["write skew"], [self.col.rows[ids[0]][1]])
        self.assertEqual(lexical.search("leader"), [])
        self.assertEqual([r["id"] for r in lexical.search("skew")], ids)

    def test_title_change_is_searchable(self) -> None:
        self.add("ddia", ["replication logs"])
        store.update_book_title("ddia", "Designing Data-Intensive Applications")
        results = lexical.search("intensive")
        self.assertEqual(results[0]["book_title"], "Designing Data-Intensive Applications")

    def test_index_out_of_step_with_collection_is_rebuilt(self) -> None:
        self.add("book", ["consensus raft"])
        # A write that bypassed store.py: the index does not know this chunk.
        self.col.rows["book__0001"] = ("gossip protocol", self.col.rows["book__0000"][1])
        lexical.clear_cache()
        self.assertEqual([r["id"] for r in lexical.search("gossip")], ["book__0001"])

    def test_chunk_deleted_from_collection_is_skipped(self) -> None:
        self.add("book", ["quorum reads"])
        lexical.search("quorum")  # verify the index once
        del self.col.rows["book__0000"]
        self.assertEqual(lexical.search("quorum"), [])


if __name__ == "__main__":
    unittest.main()
