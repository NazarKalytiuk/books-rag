"""The library catalog: library.toml, one entry per book file in books/.

The catalog is the versioned record of how each book is ingested and what it
is. Ingest commands write the parameters they used into it, so a full
re-ingest (after a model switch, or a parser change) reproduces the index
without anyone remembering titles or page ranges.

Per book:
  file        file name in books/ (its stem is the index's source_stem)
  title       display title; required for PDFs, optional override for EPUBs
              (an EPUB without one gets its title from its metadata)
  edition     edition number, when the book has more than one
  year        publication year of this edition
  status      "complete", "early-release" (O'Reilly) or "meap" (Manning):
              the last two are unfinished and may lack chapters
  skip_pages  PDF pages left out of the index, e.g. "1-12,633-673"
  lang        PDF OCR languages, e.g. "en-US"

edition, year and status are copied into every chunk's metadata, so search
results say how current and how complete their source is.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import tomli_w

from .config import CATALOG_PATH

STATUSES = ("complete", "early-release", "meap")

# Chunk metadata keys the catalog owns, besides book_title.
METADATA_KEYS = ("edition", "year", "status")

_HEADER = """\
# Library catalog: how each book in books/ is ingested and what it is.
# Ingest commands keep it up to date; see rag/src/rag/catalog.py for the fields.
# Edits by hand are fine, but comments are not preserved when a command rewrites it.

"""


@dataclass
class BookEntry:
    file: str
    title: str | None = None
    edition: int | None = None
    year: int | None = None
    status: str = "complete"
    skip_pages: str | None = None
    lang: str | None = None

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(
                f"{self.file}: status must be one of {', '.join(STATUSES)}, got {self.status!r}"
            )
        if self.is_pdf and not self.title:
            raise ValueError(f"{self.file}: a PDF entry needs a title")

    @property
    def source_stem(self) -> str:
        return Path(self.file).stem

    @property
    def is_pdf(self) -> bool:
        return self.file.lower().endswith(".pdf")

    def chunk_metadata(self) -> dict[str, str | int]:
        """Catalog-owned chunk metadata; unknown values are left out."""
        values = {"edition": self.edition, "year": self.year, "status": self.status}
        return {key: value for key, value in values.items() if value is not None}


def edition_label(item: dict) -> str:
    """'2nd ed., 2026, early-release' from a book's or result's edition/year/status."""
    parts = []
    edition = item.get("edition")
    if edition:
        suffix = "th" if 10 <= edition % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(edition % 10, "th")
        parts.append(f"{edition}{suffix} ed.")
    if item.get("year"):
        parts.append(str(item["year"]))
    if item.get("status", "complete") != "complete":
        parts.append(item["status"])
    return ", ".join(parts)


class Catalog:
    def __init__(self, entries: dict[str, BookEntry], path: Path) -> None:
        self._entries = entries
        self.path = path

    @classmethod
    def load(cls, path: Path | None = None) -> Catalog:
        path = path or CATALOG_PATH
        if not path.exists():
            return cls({}, path)
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        known = {field.name for field in fields(BookEntry)}
        entries: dict[str, BookEntry] = {}
        for raw in data.get("book", []):
            unknown = set(raw) - known
            if unknown:
                raise ValueError(f"{path}: unknown fields {sorted(unknown)} in {raw.get('file')}")
            entry = BookEntry(**raw)
            if entry.file in entries:
                raise ValueError(f"{path}: {entry.file} is listed twice")
            entries[entry.file] = entry
        return cls(entries, path)

    def save(self) -> None:
        books = []
        for entry in sorted(self._entries.values(), key=lambda e: e.file.casefold()):
            raw = {key: value for key, value in asdict(entry).items() if value is not None}
            books.append(raw)
        self.path.write_text(_HEADER + tomli_w.dumps({"book": books}), encoding="utf-8")

    def get(self, file: str) -> BookEntry | None:
        return self._entries.get(file)

    def by_stem(self, source_stem: str) -> BookEntry | None:
        return next(
            (entry for entry in self._entries.values() if entry.source_stem == source_stem),
            None,
        )

    def entries(self) -> list[BookEntry]:
        return sorted(self._entries.values(), key=lambda e: e.file.casefold())

    def record(self, entry: BookEntry) -> None:
        self._entries[entry.file] = entry

    def remove(self, file: str) -> BookEntry | None:
        return self._entries.pop(file, None)
