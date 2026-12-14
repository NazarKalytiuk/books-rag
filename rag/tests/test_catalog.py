"""library.toml (rag.catalog) and the operations that keep it in step (rag.bookshelf)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fakes import StoreTestCase

from rag import bookshelf, lexical, store
from rag.catalog import BookEntry, Catalog, edition_label


def _catalog(directory: Path, *entries: BookEntry) -> Catalog:
    catalog = Catalog({}, directory / "library.toml")
    for entry in entries:
        catalog.record(entry)
    return catalog


class CatalogFileTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir / "library.toml"

    def test_round_trip_keeps_every_field_and_omits_unknown_values(self) -> None:
        pdf = BookEntry(
            file="Book.pdf", title="Book", edition=2, year=2026,
            status="early-release", skip_pages="1-12,400-420", lang="en-US",
        )
        epub = BookEntry(file="other.epub")
        _catalog(self.dir, pdf, epub).save()

        loaded = Catalog.load(self.path)
        self.assertEqual(loaded.get("Book.pdf"), pdf)
        self.assertEqual(loaded.get("other.epub"), epub)
        self.assertNotIn("edition", self.path.read_text().split("other.epub")[1])

    def test_missing_file_is_an_empty_catalog(self) -> None:
        self.assertEqual(Catalog.load(self.path).entries(), [])

    def test_lookup_by_source_stem(self) -> None:
        catalog = _catalog(self.dir, BookEntry(file="A Book -- Author.epub"))
        self.assertEqual(catalog.by_stem("A Book -- Author").file, "A Book -- Author.epub")
        self.assertIsNone(catalog.by_stem("A Book"))

    def test_rejects_invalid_entries(self) -> None:
        with self.assertRaisesRegex(ValueError, "status"):
            BookEntry(file="a.epub", status="draft")
        with self.assertRaisesRegex(ValueError, "needs a title"):
            BookEntry(file="a.pdf")

    def test_rejects_unknown_fields_and_duplicates(self) -> None:
        self.path.write_text('[[book]]\nfile = "a.epub"\nauthor = "X"\n')
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            Catalog.load(self.path)
        self.path.write_text('[[book]]\nfile = "a.epub"\n[[book]]\nfile = "a.epub"\n')
        with self.assertRaisesRegex(ValueError, "twice"):
            Catalog.load(self.path)

    def test_chunk_metadata_leaves_out_unknown_values(self) -> None:
        self.assertEqual(
            BookEntry(file="a.epub", year=2020).chunk_metadata(),
            {"year": 2020, "status": "complete"},
        )

    def test_edition_label(self) -> None:
        self.assertEqual(
            edition_label({"edition": 2, "year": 2026, "status": "early-release"}),
            "2nd ed., 2026, early-release",
        )
        self.assertEqual(edition_label({"edition": 11, "status": "complete"}), "11th ed.")
        self.assertEqual(edition_label({"edition": 23}), "23rd ed.")
        self.assertEqual(edition_label({}), "")

    def test_parse_pages(self) -> None:
        self.assertEqual(bookshelf.parse_pages("1-3, 7,9-10"), {1, 2, 3, 7, 9, 10})
        self.assertEqual(bookshelf.parse_pages(None), set())


class BookMetadataTest(StoreTestCase):
    def test_update_merges_keys_and_none_removes_one(self) -> None:
        ids = self.add("book", ["alpha", "beta"], year=2019)
        changed = store.update_book_metadata("book", {"edition": 2, "year": None})
        self.assertEqual(changed, 2)
        meta = self.col.rows[ids[0]][1]
        self.assertEqual(meta["edition"], 2)
        self.assertNotIn("year", meta)
        self.assertEqual(meta["section"], "Section")  # untouched keys stay

    def test_update_skips_chunks_that_already_match(self) -> None:
        self.add("book", ["alpha", "beta"], edition=2)
        self.assertEqual(store.update_book_metadata("book", {"edition": 2}), 0)

    def test_title_change_reaches_lexical_index(self) -> None:
        self.add("book", ["consensus algorithms"])
        store.update_book_metadata("book", {"book_title": "Raft Explained"})
        self.assertEqual(lexical.search("raft explained", top_k=1)[0]["book_title"], "Raft Explained")

    def test_results_and_book_list_carry_edition_year_status(self) -> None:
        self.add("book", ["write-ahead logging"], edition=3, year=2025, status="early-release")
        self.add("plain", ["write-ahead logging"])
        hits = {hit["source_stem"]: hit for hit in lexical.search("write-ahead logging", top_k=2)}
        self.assertEqual(
            (hits["book"]["edition"], hits["book"]["year"], hits["book"]["status"]),
            (3, 2025, "early-release"),
        )
        self.assertEqual((hits["plain"]["edition"], hits["plain"]["status"]), (None, "complete"))
        books = {book["source_stem"]: book for book in store.list_books()}
        self.assertEqual(books["book"]["status"], "early-release")
        self.assertEqual(books["plain"]["status"], "complete")


class BookshelfTest(StoreTestCase):
    def setUp(self) -> None:
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.books = root / "books"
        self.books.mkdir()
        self.trash = root / "Trash"
        self.trash.mkdir()
        patcher = mock.patch.object(bookshelf, "TRASH_DIR", self.trash)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.catalog = _catalog(root)

    def _book_file(self, name: str) -> Path:
        path = self.books / name
        path.write_bytes(b"book")
        return path

    def _fake_ingest(self, path, title=None, **_):
        """Stands in for ingest_epub/ingest_pdf: stores one chunk for the file."""
        path = Path(path)
        book_title = title or path.stem
        self.add(path.stem, [f"text of {path.stem}"], source=path.name, book_title=book_title)
        return {"source_stem": path.stem, "book_title": book_title, "chunks": 1}

    def test_ingest_records_entry_and_writes_catalog_metadata_to_chunks(self) -> None:
        path = self._book_file("Rust.epub")
        with mock.patch("rag.epub_ingest.ingest_epub", side_effect=self._fake_ingest):
            bookshelf.ingest_file(path, self.catalog, edition=3, status="early-release")

        self.assertEqual(Catalog.load(self.catalog.path).get("Rust.epub").edition, 3)
        meta = next(iter(self.col.rows.values()))[1]
        self.assertEqual((meta["edition"], meta["status"]), (3, "early-release"))

    def test_pdf_ingest_uses_catalog_title_and_pages(self) -> None:
        path = self._book_file("scan.pdf")
        self.catalog.record(BookEntry(file="scan.pdf", title="Scan", skip_pages="1-2", lang="en-US"))
        with mock.patch("rag.docling_ingest.ingest_pdf", side_effect=self._fake_ingest) as ingest:
            bookshelf.ingest_file(path, self.catalog)
        ingest.assert_called_once_with(path, title="Scan", skip_pages={1, 2}, ocr_langs=["en-US"])

    def test_pdf_without_title_is_refused_before_ingest(self) -> None:
        path = self._book_file("scan.pdf")
        with mock.patch("rag.docling_ingest.ingest_pdf") as ingest:
            with self.assertRaisesRegex(ValueError, "needs a title"):
                bookshelf.ingest_file(path, self.catalog)
        ingest.assert_not_called()

    def test_sync_ingests_new_books_and_reports_pdfs_without_entry(self) -> None:
        self._book_file("indexed.epub")
        self.add("indexed", ["old"], source="indexed.epub")
        self._book_file("new.epub")
        self._book_file("listed.pdf")
        self._book_file("unlisted.pdf")
        self.catalog.record(BookEntry(file="listed.pdf", title="Listed"))

        with mock.patch("rag.epub_ingest.ingest_epub", side_effect=self._fake_ingest), \
             mock.patch("rag.docling_ingest.ingest_pdf", side_effect=self._fake_ingest):
            report = bookshelf.sync(self.books, self.catalog)

        self.assertEqual(sorted(r["source_stem"] for r in report.ingested), ["listed", "new"])
        self.assertEqual(report.needs_entry, ["unlisted.pdf"])
        self.assertEqual(report.failed, [])

    def test_remove_deletes_chunks_trashes_file_and_drops_entry(self) -> None:
        path = self._book_file("gone.epub")
        self.add("gone", ["text"], source="gone.epub")
        self.add("kept", ["text"], source="kept.epub")
        self.catalog.record(BookEntry(file="gone.epub"))

        result = bookshelf.remove("gone", self.books, self.catalog)

        self.assertEqual(result["chunks"], 1)
        self.assertFalse(path.exists())
        self.assertTrue((self.trash / "gone.epub").exists())
        self.assertIsNone(Catalog.load(self.catalog.path).get("gone.epub"))
        self.assertEqual([b["source_stem"] for b in store.list_books()], ["kept"])

    def test_remove_does_not_overwrite_a_file_already_in_trash(self) -> None:
        (self.trash / "gone.epub").write_bytes(b"older")
        self._book_file("gone.epub")
        trashed = bookshelf.remove("gone", self.books, self.catalog)["trashed"]
        self.assertNotEqual(trashed.name, "gone.epub")
        self.assertEqual((self.trash / "gone.epub").read_bytes(), b"older")

    def test_rename_moves_file_chunks_and_entry_without_reembedding(self) -> None:
        self._book_file("Old (for Someone).epub")
        old_ids = self.add("Old (for Someone)", ["kafka consumer groups"], source="Old (for Someone).epub")
        self.col.embeddings[old_ids[0]] = [0.5] * len(self.col.embeddings[old_ids[0]])
        self.catalog.record(BookEntry(file="Old (for Someone).epub", edition=2))

        result = bookshelf.rename("Old (for Someone)", "Old.epub", self.books, self.catalog)

        self.assertEqual(result["chunks"], 1)
        self.assertEqual(sorted(p.name for p in self.books.iterdir()), ["Old.epub"])
        self.assertEqual(list(self.col.rows), ["Old__0000"])
        self.assertEqual(self.col.embeddings["Old__0000"][0], 0.5)
        meta = self.col.rows["Old__0000"][1]
        self.assertEqual((meta["source"], meta["source_stem"]), ("Old.epub", "Old"))
        self.assertEqual(Catalog.load(self.catalog.path).get("Old.epub").edition, 2)
        self.assertEqual([hit["source_stem"] for hit in lexical.search("kafka consumer")], ["Old"])

    def test_rename_refuses_a_taken_name_or_other_extension(self) -> None:
        self._book_file("a.epub")
        self._book_file("b.epub")
        self.add("a", ["text"], source="a.epub")
        with self.assertRaises(FileExistsError):
            bookshelf.rename("a", "b.epub", self.books, self.catalog)
        with self.assertRaisesRegex(ValueError, "extension"):
            bookshelf.rename("a", "a.pdf", self.books, self.catalog)
        self.assertEqual(list(self.col.rows), ["a__0000"])

    def test_check_reports_every_mismatch(self) -> None:
        self._book_file("ok.epub")
        self.add("ok", ["text"], source="ok.epub")
        self.catalog.record(BookEntry(file="ok.epub", status="meap"))
        self._book_file("unindexed.epub")
        self.add("orphan", ["text"], source="orphan.epub")
        self.catalog.record(BookEntry(file="missing.epub"))

        result = bookshelf.check(self.books, self.catalog)

        self.assertEqual(result.not_indexed, ["unindexed.epub"])
        self.assertEqual(result.no_file, ["orphan.epub"])
        self.assertEqual(result.no_catalog_entry, ["unindexed.epub"])
        self.assertEqual(result.stale_entries, ["missing.epub"])
        self.assertEqual(result.unfinished, ["ok.epub (meap)"])
        self.assertFalse(result.ok)

    def test_refresh_metadata_applies_catalog_and_clears_dropped_values(self) -> None:
        self._book_file("book.pdf")
        ids = self.add("book", ["text"], source="book.pdf", year=2001)
        self.catalog.record(BookEntry(file="book.pdf", title="Better Title", edition=2))

        changed = bookshelf.refresh_metadata(self.books, self.catalog)

        self.assertEqual(changed, [("book", 1)])
        meta = self.col.rows[ids[0]][1]
        self.assertEqual((meta["book_title"], meta["edition"], meta["status"]), ("Better Title", 2, "complete"))
        self.assertNotIn("year", meta)
        self.assertEqual(bookshelf.refresh_metadata(self.books, self.catalog), [])


if __name__ == "__main__":
    unittest.main()
