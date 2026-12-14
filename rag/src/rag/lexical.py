"""Lexical retrieval over stored chunks with SQLite FTS5.

The index lives in a SQLite file next to the Chroma collection, one file per
collection. store.py keeps it in step with every write (add, delete, title
change), so a process never needs to reload a corpus into memory, and a server
running in another process sees writes as soon as they are committed.

Ranking is FTS5's BM25 with Porter stemming. The section heading counts twice
as much as the body, and each chunk carries a static quality multiplier that
demotes tables of contents, indexes and page-number listings.

If the index row count disagrees with the Chroma collection (first run, or a
write that bypassed store.py), the index is rebuilt from Chroma on first use.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path

from . import store
from .config import CHROMADB_DIR
from .sections import normalize_section_name

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\b[^\W_]{2,}\b", re.UNICODE)
_LOW_SIGNAL_SECTION_RE = re.compile(
    r"\b(table of contents|contents|оглавление|содержание|index)\b",
    re.IGNORECASE,
)
# bm25() column weights, in the column order of chunks_fts.
_BM25_WEIGHTS = (2.0, 1.0, 1.0)  # section, book_title, body
_SCHEMA_VERSION = "1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    rowid INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    source_stem TEXT NOT NULL,
    quality REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_source_stem ON chunks (source_stem);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    section, book_title, body,
    tokenize = 'porter unicode61 remove_diacritics 2'
);
"""

_lock = threading.RLock()
_verified: set[Path] = set()


def index_path(collection_name: str | None = None) -> Path:
    return CHROMADB_DIR / f"{collection_name or store.get_collection_name()}.fts.sqlite3"


def search(query: str, top_k: int = 5, book: str | None = None) -> list[dict]:
    """Return lexical matches ranked by BM25 times the chunk quality multiplier."""
    match = _match_expression(query)
    if not match:
        return []

    sql = (
        "SELECT c.id, -bm25(chunks_fts, ?, ?, ?) * c.quality AS score "
        "FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid "
        "WHERE chunks_fts MATCH ?"
    )
    params: list = [*_BM25_WEIGHTS, match]
    if book:
        sql += " AND c.source_stem = ?"
        params.append(book)
    sql += " ORDER BY score DESC LIMIT ?"
    params.append(top_k)

    with _connect(verify=True) as conn:
        ranked = [(row[0], float(row[1])) for row in conn.execute(sql, params) if row[1] > 0]
    if not ranked:
        return []

    chunks = store.get_chunks_by_ids([doc_id for doc_id, _ in ranked])
    results: list[dict] = []
    for doc_id, score in ranked:
        chunk = chunks.get(doc_id)
        if chunk is None:
            continue  # deleted from Chroma after the FTS query
        text, meta = chunk
        results.append({**store.chunk_result(doc_id, text, meta), "score_lexical": score})
    return results


def upsert(ids: list[str], documents: list[str], metadatas: list[dict]) -> None:
    """Index or re-index chunks. Called by store.add()."""
    with _connect(verify=False) as conn:
        _delete_ids(conn, ids)
        _insert(conn, zip(ids, documents, metadatas))


def delete_source(source_stem: str) -> None:
    """Drop every chunk of a book. Called by store.delete_by_source()."""
    with _connect(verify=False) as conn:
        conn.execute(
            "DELETE FROM chunks_fts WHERE rowid IN "
            "(SELECT rowid FROM chunks WHERE source_stem = ?)",
            (source_stem,),
        )
        conn.execute("DELETE FROM chunks WHERE source_stem = ?", (source_stem,))


def set_book_title(ids: list[str], book_title: str) -> None:
    """Update the indexed book title of chunks. Called by store.update_book_title()."""
    with _connect(verify=False) as conn:
        for doc_id in ids:
            conn.execute(
                "UPDATE chunks_fts SET book_title = ? WHERE rowid = "
                "(SELECT rowid FROM chunks WHERE id = ?)",
                (book_title, doc_id),
            )


def rebuild() -> int:
    """Rebuild the index from the Chroma collection. Returns the chunk count."""
    with _lock:
        path = index_path()
        with _open(path) as conn:
            conn.execute("DELETE FROM chunks_fts")
            conn.execute("DELETE FROM chunks")
            _insert(conn, store.iter_chunks(include_documents=True))
            count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        _verified.add(path)
    logger.info("Rebuilt lexical index %s with %d chunks", path.name, count)
    return count


def clear_cache() -> None:
    """Forget that the index was verified, so the next search re-checks it."""
    _verified.clear()


def _connect(verify: bool) -> sqlite3.Connection:
    path = index_path()
    if verify and path not in _verified:
        with _lock:
            if path not in _verified:
                _verify_or_rebuild(path)
    return _open(path)


def _verify_or_rebuild(path: Path) -> None:
    with _open(path) as conn:
        indexed = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    expected = store.count()
    if indexed != expected:
        logger.warning(
            "Lexical index has %d chunks but the collection has %d; rebuilding",
            indexed,
            expected,
        )
        rebuild()
    _verified.add(path)


class _Connection(sqlite3.Connection):
    """Commits on success and always closes when used as a context manager."""

    def __exit__(self, exc_type, exc, tb):
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            self.close()


def _open(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, factory=_Connection, timeout=30)
    conn.executescript(_SCHEMA)
    version = conn.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()
    if version is None:
        conn.execute("INSERT INTO meta (key, value) VALUES ('schema', ?)", (_SCHEMA_VERSION,))
        conn.commit()
    elif version[0] != _SCHEMA_VERSION:
        conn.close()
        raise RuntimeError(
            f"Lexical index {path} has schema {version[0]}, expected {_SCHEMA_VERSION}; "
            "delete the file and it will be rebuilt from the collection"
        )
    return conn


def _insert(conn: sqlite3.Connection, rows: Iterable[tuple[str, str | None, dict]]) -> None:
    for doc_id, text, meta in rows:
        text = text or ""
        cursor = conn.execute(
            "INSERT INTO chunks (id, source_stem, quality) VALUES (?, ?, ?)",
            (doc_id, meta["source_stem"], quality_multiplier(meta, text)),
        )
        conn.execute(
            "INSERT INTO chunks_fts (rowid, section, book_title, body) VALUES (?, ?, ?, ?)",
            (
                cursor.lastrowid,
                normalize_section_name(meta.get("section", "")),
                meta.get("book_title", ""),
                text,
            ),
        )


def _delete_ids(conn: sqlite3.Connection, ids: list[str]) -> None:
    for doc_id in ids:
        row = conn.execute("SELECT rowid FROM chunks WHERE id = ?", (doc_id,)).fetchone()
        if row is None:
            continue
        conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (row[0],))
        conn.execute("DELETE FROM chunks WHERE rowid = ?", (row[0],))


def _match_expression(query: str) -> str:
    """OR of the query's terms, each quoted so FTS5 syntax characters are inert."""
    terms = dict.fromkeys(match.group(0).casefold() for match in _TOKEN_RE.finditer(query))
    return " OR ".join(f'"{term}"' for term in terms)


def quality_multiplier(meta: dict, text: str) -> float:
    """Static per-chunk weight: demote tables of contents, indexes, page listings."""
    score = 1.0

    section = normalize_section_name(meta.get("section", ""))
    if section and _LOW_SIGNAL_SECTION_RE.search(section):
        score *= 0.2

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        numeric_tail_lines = sum(
            1
            for line in lines
            if re.search(r"\b\d{1,4}\b\s*$", line) and len(line) < 120
        )
        if numeric_tail_lines / len(lines) > 0.4:
            score *= 0.6

    return score
