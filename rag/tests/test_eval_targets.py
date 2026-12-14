"""Eval datasets must fail loudly when their targets leave the index."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rag import eval as rag_eval

_INDEX = [
    ("ddia2__0001", None, {
        "source_stem": "ddia2",
        "book_title": "Designing Data-Intensive Applications (2nd Edition)",
        "section": "Characterizing write skew",
        "chapter_path": "Transactions > Write Skew and Phantoms > Characterizing write skew",
    }),
]


def _dataset(relevant: dict) -> Path:
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
    json.dump({"cases": [{"name": "case", "query": "write skew", "relevant": relevant}]}, handle)
    handle.close()
    return Path(handle.name)


class MissingTargetsTest(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(rag_eval.store, "iter_chunks", side_effect=lambda **_: iter(_INDEX))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_present_title_and_any_path_heading_are_found(self) -> None:
        cases = [{"name": "ok", "relevant": {
            "book_titles": ["Designing Data-Intensive Applications (2nd Edition)"],
            "book_headings": [{
                "book_title": "Designing Data-Intensive Applications (2nd Edition)",
                "heading": "Write Skew and Phantoms",
            }],
            "source_stems": ["ddia2"],
            "ids": ["ddia2__0001"],
        }}]
        self.assertEqual(rag_eval.find_missing_targets(cases), [])

    def test_removed_edition_is_reported(self) -> None:
        cases = [{"name": "old", "relevant": {"book_headings": [{
            "book_title": "Designing Data-Intensive Applications: The Big Ideas",
            "heading": "Write Skew and Phantoms",
        }]}}]
        missing = rag_eval.find_missing_targets(cases)
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0]["case"], "old")

    def test_evaluate_file_refuses_stale_dataset(self) -> None:
        path = _dataset({"book_titles": ["Programming TypeScript"]})
        self.addCleanup(path.unlink)
        with self.assertRaises(rag_eval.StaleDatasetError) as ctx:
            rag_eval.evaluate_file(path)
        self.assertIn("Programming TypeScript".casefold(), str(ctx.exception))

    def test_evaluate_file_runs_stale_dataset_when_allowed(self) -> None:
        path = _dataset({"book_titles": ["Programming TypeScript"]})
        self.addCleanup(path.unlink)
        with mock.patch.object(rag_eval, "semantic_search", return_value=[]):
            report = rag_eval.evaluate_file(path, allow_missing_targets=True)
        self.assertEqual(len(report["missing_targets"]), 1)
        self.assertEqual(report["summary"]["hit_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
