"""Library operations that keep books/, the index and library.toml in step.

Every ingest records the parameters it used in the catalog (rag.catalog), and
the catalog's edition, year and status are written into the book's chunks.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import store
from .catalog import METADATA_KEYS, BookEntry, Catalog

BOOK_SUFFIXES = (".epub", ".pdf")
DEFAULT_PDF_LANGS = "ru-RU,en-US"
TRASH_DIR = Path.home() / ".Trash"


def parse_pages(spec: str | None) -> set[int]:
    """Parse page ranges like '1-4,437-450' into a set of ints."""
    pages: set[int] = set()
    if spec:
        for part in spec.split(","):
            part = part.strip()
            if "-" in part:
                start, end = part.split("-", 1)
                pages.update(range(int(start), int(end) + 1))
            elif part:
                pages.add(int(part))
    return pages


def ingest_file(path: Path, catalog: Catalog, **overrides) -> dict:
    """Ingest one book file with its catalog entry, then record the entry.

    overrides (title, edition, year, status, skip_pages, lang) replace the
    entry's values; None means "keep the catalog's value".
    """
    entry = catalog.get(path.name) or BookEntry(file=path.name, title=overrides.get("title") or None)
    entry = replace(entry, **{key: value for key, value in overrides.items() if value is not None})

    if entry.is_pdf:
        from .docling_ingest import ingest_pdf

        result = ingest_pdf(
            path,
            title=entry.title,
            skip_pages=parse_pages(entry.skip_pages),
            ocr_langs=[lang.strip() for lang in (entry.lang or DEFAULT_PDF_LANGS).split(",")],
        )
    else:
        from .epub_ingest import ingest_epub

        result = ingest_epub(path, title=entry.title)

    catalog.record(entry)
    catalog.save()
    if result["chunks"]:
        store.update_book_metadata(entry.source_stem, _catalog_metadata(entry))
    return result


@dataclass
class SyncReport:
    ingested: list[dict] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    # PDFs cannot be ingested without a title and page ranges from the catalog.
    needs_entry: list[str] = field(default_factory=list)


def sync(books_dir: Path, catalog: Catalog) -> SyncReport:
    """Ingest every book file that is not in the index yet."""
    indexed = {book["source_stem"] for book in store.list_books()}
    report = SyncReport()
    for path in book_files(books_dir):
        if path.stem in indexed:
            continue
        if path.suffix.lower() == ".pdf" and catalog.get(path.name) is None:
            report.needs_entry.append(path.name)
            continue
        try:
            report.ingested.append(ingest_file(path, catalog))
        except Exception as exc:
            report.failed.append((path.name, str(exc)))
    return report


def reingest(path: Path, catalog: Catalog) -> tuple[int, dict]:
    """Delete a book's chunks and ingest it again from its catalog entry."""
    deleted = store.delete_by_source(path.stem)
    return deleted, ingest_file(path, catalog)


def refresh_metadata(books_dir: Path, catalog: Catalog) -> list[tuple[str, int]]:
    """Rewrite title, edition, year and status of indexed books; no re-embedding.

    The title comes from the catalog, else (EPUB) from the file's metadata.
    Returns (source_stem, chunks changed) for every book that changed.
    """
    from .epub_ingest import read_epub_title

    changed: list[tuple[str, int]] = []
    for book in store.list_books():
        stem = book["source_stem"]
        entry = catalog.by_stem(stem)
        path = books_dir / (entry.file if entry else book.get("source", ""))
        updates = _catalog_metadata(entry) if entry else {}
        if "book_title" not in updates and path.suffix.lower() == ".epub" and path.exists():
            updates["book_title"] = read_epub_title(path)
        if not updates:
            continue
        count = store.update_book_metadata(stem, updates)
        if count:
            changed.append((stem, count))
    return changed


def remove(source_stem: str, books_dir: Path, catalog: Catalog) -> dict:
    """Delete a book from the index, move its file to the Trash, drop its entry."""
    entry = catalog.by_stem(source_stem)
    path = _find_file(books_dir, source_stem, entry)
    deleted = store.delete_by_source(source_stem)
    trashed = move_to_trash(path) if path else None
    if entry:
        catalog.remove(entry.file)
        catalog.save()
    return {"chunks": deleted, "trashed": trashed, "catalog_entry": entry is not None}


def rename(source_stem: str, new_name: str, books_dir: Path, catalog: Catalog) -> dict:
    """Rename a book file and carry its chunks and catalog entry over; no re-embedding."""
    if Path(new_name).name != new_name:
        raise ValueError(f"{new_name!r} must be a plain file name inside {books_dir}")
    entry = catalog.by_stem(source_stem)
    path = _find_file(books_dir, source_stem, entry)
    if path is None:
        raise FileNotFoundError(f"No book file for '{source_stem}' in {books_dir}")
    if Path(new_name).suffix.lower() != path.suffix.lower():
        raise ValueError(f"{new_name!r} must keep the {path.suffix} extension")
    target = books_dir / new_name
    if target == path:
        raise ValueError(f"'{source_stem}' is already named {new_name!r}")
    if target.exists():
        raise FileExistsError(target)

    moved = store.rename_source(source_stem, new_name)
    path.rename(target)
    if entry:
        catalog.remove(entry.file)
        catalog.record(replace(entry, file=new_name))
        catalog.save()
    return {"chunks": moved, "file": target}


def move_to_trash(path: Path) -> Path:
    if not TRASH_DIR.is_dir():
        raise RuntimeError(f"No Trash folder at {TRASH_DIR}; remove {path} by hand")
    target = TRASH_DIR / path.name
    if target.exists():
        target = TRASH_DIR / f"{path.stem} {time.strftime('%Y-%m-%d %H.%M.%S')}{path.suffix}"
    shutil.move(str(path), target)
    return target


@dataclass
class LibraryCheck:
    not_indexed: list[str] = field(default_factory=list)       # file, no chunks
    no_file: list[str] = field(default_factory=list)           # chunks, no file
    no_catalog_entry: list[str] = field(default_factory=list)  # file, no entry
    stale_entries: list[str] = field(default_factory=list)     # entry, no file
    unfinished: list[str] = field(default_factory=list)        # early-release / MEAP

    @property
    def ok(self) -> bool:
        return not (self.not_indexed or self.no_file or self.no_catalog_entry or self.stale_entries)


def check(books_dir: Path, catalog: Catalog) -> LibraryCheck:
    files = {path.name: path for path in book_files(books_dir)}
    indexed = {book["source_stem"]: book for book in store.list_books()}
    result = LibraryCheck()
    for name, path in files.items():
        if path.stem not in indexed:
            result.not_indexed.append(name)
        if catalog.get(name) is None:
            result.no_catalog_entry.append(name)
    stems = {path.stem for path in files.values()}
    result.no_file = sorted(
        book.get("source") or stem for stem, book in indexed.items() if stem not in stems
    )
    for entry in catalog.entries():
        if entry.file not in files:
            result.stale_entries.append(entry.file)
        if entry.status != "complete":
            result.unfinished.append(f"{entry.file} ({entry.status})")
    return result


def book_files(books_dir: Path) -> list[Path]:
    return sorted(
        path for path in books_dir.iterdir()
        if path.is_file() and path.suffix.lower() in BOOK_SUFFIXES
    )


def _catalog_metadata(entry: BookEntry) -> dict[str, str | int | None]:
    """Catalog-owned keys for update_book_metadata; None clears a key the entry lacks."""
    updates: dict[str, str | int | None] = dict.fromkeys(METADATA_KEYS)
    updates.update(entry.chunk_metadata())
    if entry.title:
        updates["book_title"] = entry.title
    return updates


def _find_file(books_dir: Path, source_stem: str, entry: BookEntry | None) -> Path | None:
    if entry and (books_dir / entry.file).exists():
        return books_dir / entry.file
    for suffix in BOOK_SUFFIXES:
        candidate = books_dir / f"{source_stem}{suffix}"
        if candidate.exists():
            return candidate
    return None
