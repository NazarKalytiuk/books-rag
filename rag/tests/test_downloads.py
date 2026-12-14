"""Tests for the resumable book download manager."""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rag.downloads import (
    DownloadSource,
    DownloadState,
    download_books,
    filename_from_url,
    format_bytes,
    parse_sources_file,
    sanitize_filename,
    short_book_name,
)

PDF_BYTES = b"%PDF-1.7\n" + b"0123456789abcdef" * 4096
SECOND_PDF = b"%PDF-1.4\n" + b"second book" * 2048


class _ServerState:
    def __init__(self) -> None:
        self.requests: list[dict[str, str]] = []
        self.fail_first = 0
        self.always_html = False
        self.expired = False
        self.payload = PDF_BYTES


class _RangeHandler(BaseHTTPRequestHandler):
    state: _ServerState

    def log_message(self, *args) -> None:  # silence test output
        pass

    def do_GET(self) -> None:  # noqa: N802
        self.state.requests.append(dict(self.headers))
        if self.state.expired:
            body = b"Link expired or invalid. Get a new link on Anna's Archive"
            self.send_response(403, "Forbidden")
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.state.always_html:
            body = b"<!DOCTYPE html><html><body>captcha</body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.state.fail_first > 0:
            self.state.fail_first -= 1
            self.send_response(500, "boom")
            self.send_header("Retry-After", "0")
            self.end_headers()
            return

        payload = self.state.payload
        header = self.headers.get("Range")
        start = 0
        if header and header.startswith("bytes="):
            start = int(header.split("=", 1)[1].split("-", 1)[0])
        if start >= len(payload):
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{len(payload)}")
            self.end_headers()
            return
        body = payload[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        if start:
            self.send_header(
                "Content-Range",
                f"bytes {start}-{len(payload) - 1}/{len(payload)}",
            )
        self.end_headers()
        self.wfile.write(body)


class _Server:
    def __init__(self) -> None:
        self.state = _ServerState()
        handler = type("Handler", (_RangeHandler,), {"state": self.state})
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_Server":
        self.thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    def url(self, name: str) -> str:
        return f"http://127.0.0.1:{self.httpd.server_port}/{name}"


class FilenameTests(unittest.TestCase):
    def test_url_name_is_decoded_and_sanitized(self) -> None:
        url = "http://host/a/Effective%20Typescript%20%3A%2083%20Ways.pdf"
        self.assertEqual(
            filename_from_url(url), "Effective Typescript _ 83 Ways.pdf"
        )

    def test_encoded_slash_stays_inside_the_filename(self) -> None:
        url = "http://host/a/Title%20--%20Pearson%20%2F%20Prentice%20Hall.pdf"
        self.assertEqual(
            filename_from_url(url), "Title -- Pearson - Prentice Hall.pdf"
        )

    def test_long_names_are_truncated_by_utf8_bytes(self) -> None:
        name = filename_from_url("http://host/" + "ж" * 400 + ".pdf")
        self.assertLessEqual(len(name.encode("utf-8")), 230)
        self.assertTrue(name.endswith(".pdf"))
        self.assertNotIn("\ufffd", name)

    def test_short_anna_name(self) -> None:
        raw = (
            "Effective Typescript _ 83 Specific Ways to Improve Your -- "
            "Dan Vanderkam; -- 2, US, 2024 -- O'Reilly Media -- "
            "isbn13 9781098155063 -- hash -- Anna’s Archive.pdf"
        )
        self.assertEqual(
            short_book_name(raw),
            "Effective Typescript: 83 Specific Ways to Improve Your -- "
            "Dan Vanderkam.pdf",
        )

    def test_non_anna_name_is_unchanged(self) -> None:
        self.assertEqual(short_book_name("Refactoring.pdf"), "Refactoring.pdf")

    def test_format_bytes(self) -> None:
        self.assertEqual(format_bytes(0), "0 B")
        self.assertEqual(format_bytes(1536), "1.5 KB")

    def test_sanitize_keeps_extension_when_truncating(self) -> None:
        name = sanitize_filename("a" * 300 + ".epub")
        self.assertTrue(name.endswith(".epub"))
        self.assertLessEqual(len(name.encode("utf-8")), 230)


class SourcesFileTests(unittest.TestCase):
    def test_parses_urls_names_and_comments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = Path(tmp) / "queue.txt"
            queue.write_text(
                "# comment\n"
                "https://example.com/a.pdf\n"
                "\n"
                "My Book.epub | https://example.com/b\n",
                "utf-8",
            )
            sources = parse_sources_file(queue)
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0].url, "https://example.com/a.pdf")
        self.assertIsNone(sources[0].name)
        self.assertEqual(sources[1].name, "My Book.epub")
        self.assertEqual(sources[1].url, "https://example.com/b")

    def test_rejects_bad_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = Path(tmp) / "queue.txt"
            queue.write_text("not a link\n", "utf-8")
            with self.assertRaises(ValueError):
                parse_sources_file(queue)


class StateTests(unittest.TestCase):
    def test_state_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            state = DownloadState(path)
            state.update(
                "https://example.com/a.pdf",
                status="failed",
                error="boom",
                target=Path(tmp) / "a.pdf",
                downloaded_bytes=10,
            )
            reloaded = DownloadState(path)
        entry = reloaded.entry("https://example.com/a.pdf")
        assert entry is not None
        self.assertEqual(entry["status"], "failed")
        self.assertEqual(entry["target"], str(Path(tmp) / "a.pdf"))
        self.assertEqual(entry["downloaded_bytes"], 10)

    def test_corrupt_state_is_backed_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            path.write_text("{not json", "utf-8")
            state = DownloadState(path)
            self.assertEqual(state.items, {})
            self.assertTrue(Path(str(path) + ".corrupt").exists())


class DownloadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.books = self.root / "books"
        self.state = self.root / "state.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _download(self, url: str, **kwargs):
        return download_books(
            [DownloadSource(url=url)],
            books_dir=self.books,
            state_path=self.state,
            jobs=1,
            retries=2,
            timeout=10,
            **kwargs,
        )

    def test_download_then_skip_on_rerun(self) -> None:
        with _Server() as server:
            url = server.url("book.pdf")
            first = self._download(url)
            second = self._download(url)
            request_count = len(server.state.requests)

        self.assertEqual([item.status for item in first], ["done"])
        self.assertEqual([item.status for item in second], ["skipped"])
        self.assertEqual(request_count, 1)
        self.assertEqual((self.books / "book.pdf").read_bytes(), PDF_BYTES)

    def test_resumes_from_part_file(self) -> None:
        self.books.mkdir(parents=True)
        part = self.books / "book.pdf.part"
        part.write_bytes(PDF_BYTES[:5000])

        with _Server() as server:
            results = self._download(server.url("book.pdf"))
            saw_range = any("Range" in headers for headers in server.state.requests)

        self.assertEqual(results[0].status, "done")
        self.assertTrue(saw_range)
        self.assertFalse(part.exists())
        self.assertEqual((self.books / "book.pdf").read_bytes(), PDF_BYTES)

    def test_retries_after_server_error(self) -> None:
        with _Server() as server:
            server.state.fail_first = 1
            results = self._download(server.url("book.pdf"))
            request_count = len(server.state.requests)

        self.assertEqual(results[0].status, "done")
        self.assertEqual(results[0].attempts, 2)
        self.assertEqual(request_count, 2)

    def test_html_response_fails_without_creating_target(self) -> None:
        with _Server() as server:
            server.state.always_html = True
            results = self._download(server.url("book.pdf"))

        self.assertEqual(results[0].status, "failed")
        self.assertIn("HTML", results[0].error or "")
        self.assertFalse((self.books / "book.pdf").exists())

    def test_expired_link_error_includes_server_text(self) -> None:
        with _Server() as server:
            server.state.expired = True
            results = self._download(server.url("book.pdf"))

        self.assertEqual(results[0].status, "failed")
        self.assertIn("403", results[0].error or "")
        self.assertIn("Link expired", results[0].error or "")

    def test_rejects_wrong_file_signature(self) -> None:
        with _Server() as server:
            server.state.payload = b"not a pdf at all" * 100
            results = self._download(server.url("book.pdf"))

        self.assertEqual(results[0].status, "failed")
        self.assertIn("not a valid PDF", results[0].error or "")
        self.assertFalse((self.books / "book.pdf").exists())

    def test_retry_failed_state_can_be_replayed(self) -> None:
        with _Server() as server:
            server.state.always_html = True
            self._download(server.url("book.pdf"))
            failed = DownloadState(self.state).urls_with_status("failed")
            self.assertEqual(len(failed), 1)

            server.state.always_html = False
            results = download_books(
                failed,
                books_dir=self.books,
                state_path=self.state,
                jobs=1,
                retries=1,
                timeout=10,
            )
        self.assertEqual(results[0].status, "done")


if __name__ == "__main__":
    unittest.main()
