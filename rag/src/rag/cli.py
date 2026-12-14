"""Thin CLI shell — delegates to ingest/search pipelines."""

from __future__ import annotations

import json
import sys
import threading
from collections import Counter
from pathlib import Path

import click

from . import bookshelf
from .catalog import STATUSES, Catalog, edition_label
from .ingest import ingest_book
from .search import search as do_search
from .store import delete_by_source, list_books

_BOOKS_DIR_OPTION = click.option(
    "--books-dir",
    default="books",
    show_default=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Directory containing the book files.",
)


def _catalog_options(command):
    """--edition/--year/--status: recorded in library.toml and in chunk metadata."""
    command = click.option(
        "--status",
        type=click.Choice(STATUSES),
        default=None,
        help="Completeness: early-release and meap books may lack chapters.",
    )(command)
    command = click.option("--year", type=int, default=None, help="Publication year.")(command)
    command = click.option("--edition", type=int, default=None, help="Edition number.")(command)
    return command


@click.group()
def cli() -> None:
    """RAG — local semantic book search."""


@cli.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--title", default=None, help="Book title for metadata.")
@click.option(
    "--skip-pages",
    default=None,
    help="Pages to skip, e.g. '1-4,437-450'.",
)
def ingest(file: str, title: str | None, skip_pages: str | None) -> None:
    """Ingest a markdown book into the vector store."""
    pages = bookshelf.parse_pages(skip_pages)
    click.echo(f"Ingesting {file} ...")
    result = ingest_book(file, title=title, skip_pages=pages)
    click.echo(
        f"Done: {result['book_title']} — {result['chunks']} chunks stored "
        f"(stem: {result['source_stem']})"
    )


@cli.command()
@click.argument("query")
@click.option("--top-k", default=5, show_default=True, help="Number of results.")
@click.option("--book", default=None, help="Filter by source_stem.")
def search(query: str, top_k: int, book: str | None) -> None:
    """Semantic search across ingested books."""
    results = do_search(query, top_k=top_k, book=book)
    if not results:
        click.echo("No results found.")
        return
    for i, r in enumerate(results, 1):
        click.echo(f"\n{'='*60}")
        section = f"  [{r['section']}]" if r.get("section") else ""
        label = edition_label(r)
        edition = f" ({label})" if label else ""
        click.echo(
            f"[{i}] {r['book_title']}{edition}  pp. {r['page_start']}–{r['page_end']}"
            f"{section}  (score: {r['score']:.3f})"
        )
        click.echo(f"{'='*60}")
        text = r["text"]
        if len(text) > 800:
            text = text[:800] + " …"
        click.echo(text)


@cli.command("ingest-pdf")
@click.argument("file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--title", default=None, help="Book title (required unless library.toml has one).")
@click.option("--skip-pages", default=None, help="Pages to skip, e.g. '1-8,437-450'.")
@click.option("--lang", default=None, help=f"OCR languages, default {bookshelf.DEFAULT_PDF_LANGS}.")
@_catalog_options
def ingest_pdf_cmd(file: Path, title, skip_pages, lang, edition, year, status) -> None:
    """Ingest a PDF (Docling + Apple Vision OCR) and record it in library.toml."""
    click.echo(f"Ingesting PDF {file} (Docling + OcrMac) ...")
    result = bookshelf.ingest_file(
        file, Catalog.load(), title=title, skip_pages=skip_pages, lang=lang,
        edition=edition, year=year, status=status,
    )
    click.echo(
        f"Done: {result['book_title']} — {result['chunks']} chunks stored "
        f"(stem: {result['source_stem']})"
    )


@cli.command("ingest-epub")
@click.argument("file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--title", default=None, help="Title override; default comes from the EPUB.")
@_catalog_options
def ingest_epub_cmd(file: Path, title, edition, year, status) -> None:
    """Ingest an EPUB book and record it in library.toml."""
    click.echo(f"Ingesting EPUB {file} ...")
    result = bookshelf.ingest_file(
        file, Catalog.load(), title=title, edition=edition, year=year, status=status
    )
    click.echo(
        f"Done: {result['book_title']} — {result['chunks']} chunks stored "
        f"(stem: {result['source_stem']})"
    )


@cli.command("reingest-epubs")
@_BOOKS_DIR_OPTION
def reingest_epubs_cmd(books_dir: Path) -> None:
    """Delete and re-ingest every EPUB, with titles from library.toml."""
    _reingest(sorted(books_dir.glob("*.epub")), books_dir)


@cli.command("reingest-pdfs")
@_BOOKS_DIR_OPTION
def reingest_pdfs_cmd(books_dir: Path) -> None:
    """Delete and re-ingest every PDF listed in library.toml, with its page ranges."""
    catalog = Catalog.load()
    paths = [books_dir / e.file for e in catalog.entries() if e.is_pdf and (books_dir / e.file).exists()]
    _reingest(paths, books_dir, catalog)


def _reingest(paths: list[Path], books_dir: Path, catalog: Catalog | None = None) -> None:
    if not paths:
        click.echo(f"No books to re-ingest in {books_dir}")
        return
    catalog = catalog or Catalog.load()
    click.echo(f"Re-ingesting {len(paths)} books from {books_dir} ...")
    for path in paths:
        deleted, result = bookshelf.reingest(path, catalog)
        click.echo(
            f"  [{path.stem}] replaced {deleted} chunks with {result['chunks']} "
            f"for \"{result['book_title']}\""
        )
    click.echo("Re-ingest complete.")


@cli.command("sync-new-books")
@_BOOKS_DIR_OPTION
def sync_new_books_cmd(books_dir: Path) -> None:
    """Ingest the books in books/ that are not in the index yet.

    EPUBs need nothing else. A PDF needs a library.toml entry with its title
    and skip_pages first, or ingest it once with `rag ingest-pdf`.
    """
    _sync(books_dir)


def _sync(books_dir: Path) -> None:
    report = bookshelf.sync(books_dir, Catalog.load())
    for result in report.ingested:
        click.echo(
            f"  [{result['source_stem']}] stored {result['chunks']} chunks "
            f"for \"{result['book_title']}\""
        )
    for name, error in report.failed:
        click.echo(f"  [{name}] failed: {error}", err=True)
    for name in report.needs_entry:
        click.echo(
            f"  [{name}] skipped: PDF without a library.toml entry; "
            "run `rag ingest-pdf` with --title and --skip-pages",
            err=True,
        )
    if not (report.ingested or report.failed or report.needs_entry):
        click.echo(f"No new books to ingest from {books_dir}")
    else:
        click.echo(f"Sync complete: {len(report.ingested)} ingested, {len(report.failed)} failed.")


@cli.command("refresh-titles")
@_BOOKS_DIR_OPTION
def refresh_titles_cmd(books_dir: Path) -> None:
    """Rewrite title, edition, year and status of indexed books from library.toml.

    Titles of EPUBs without a catalog title are recomputed from their metadata.
    Nothing is re-embedded.
    """
    changed = bookshelf.refresh_metadata(books_dir, Catalog.load())
    for stem, chunks in changed:
        click.echo(f"  [{stem}] updated {chunks} chunks")
    click.echo(f"Refreshed metadata: {len(changed)} books changed.")


@cli.command("remove")
@click.argument("source_stem")
@_BOOKS_DIR_OPTION
def remove_cmd(source_stem: str, books_dir: Path) -> None:
    """Remove a book: delete its chunks, move its file to the Trash, drop its catalog entry."""
    result = bookshelf.remove(source_stem, books_dir, Catalog.load())
    click.echo(f"Deleted {result['chunks']} chunks for '{source_stem}'.")
    click.echo(f"  file: {result['trashed'] or 'not found in ' + str(books_dir)}")
    click.echo(f"  library.toml entry: {'removed' if result['catalog_entry'] else 'none'}")


@cli.command("rename")
@click.argument("source_stem")
@click.argument("new_name")
@_BOOKS_DIR_OPTION
def rename_cmd(source_stem: str, new_name: str, books_dir: Path) -> None:
    """Rename a book file (NEW_NAME includes the extension); chunks keep their embeddings."""
    try:
        result = bookshelf.rename(source_stem, new_name, books_dir, Catalog.load())
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Renamed to {result['file'].name}; moved {result['chunks']} chunks.")


@cli.command("check-library")
@_BOOKS_DIR_OPTION
def check_library_cmd(books_dir: Path) -> None:
    """Compare books/, the index and library.toml; exit 1 on a mismatch."""
    result = bookshelf.check(books_dir, Catalog.load())
    sections = [
        ("Files not in the index (rag sync-new-books)", result.not_indexed),
        ("Indexed books without a file (rag delete <stem>)", result.no_file),
        ("Files without a library.toml entry", result.no_catalog_entry),
        ("library.toml entries without a file", result.stale_entries),
        ("Unfinished editions (early release / MEAP)", result.unfinished),
    ]
    for heading, items in sections:
        if items:
            click.echo(f"{heading}:")
            for item in items:
                click.echo(f"  {item}")
    if result.ok:
        click.echo("Library is consistent.")
    else:
        raise SystemExit(1)


class _DownloadReporter:
    """Lifecycle lines on stdout, a single-line progress bar on stderr."""

    def __init__(self, *, quiet: bool, show_progress: bool) -> None:
        self.quiet = quiet
        self.interactive = show_progress and not quiet and sys.stderr.isatty()
        self._lock = threading.Lock()
        self._progress_open = False

    def _clear_progress_locked(self) -> None:
        if self._progress_open:
            sys.stderr.write("\r" + " " * 110 + "\r")
            sys.stderr.flush()
            self._progress_open = False

    def __call__(self, event) -> None:
        from .downloads import format_bytes

        name = event.item.target.name
        with self._lock:
            if event.kind == "progress":
                if not self.interactive:
                    return
                if event.total:
                    percent = min(100, int(event.downloaded * 100 / event.total))
                    bar = (
                        f"{percent:3d}%  {format_bytes(event.downloaded)}"
                        f" / {format_bytes(event.total)}"
                    )
                else:
                    bar = format_bytes(event.downloaded)
                speed = f"  {format_bytes(event.speed)}/s" if event.speed else ""
                line = f"  {name}  {bar}{speed}"
                if len(line) > 110:
                    line = line[:107] + "..."
                sys.stderr.write("\r" + line)
                sys.stderr.flush()
                self._progress_open = True
                return

            self._clear_progress_locked()
            if event.kind == "start":
                if not self.quiet:
                    resumed = (
                        f", resuming at {format_bytes(event.downloaded)}"
                        if event.downloaded
                        else ""
                    )
                    click.echo(f"→ {name}{resumed}")
            elif event.kind == "retry":
                click.echo(
                    f"  ! {name}: {event.message} — retrying in {event.wait:.0f}s",
                    err=True,
                )
            elif event.kind == "done":
                click.echo(f"✓ {name} ({format_bytes(event.downloaded)})")
            elif event.kind == "skipped":
                if not self.quiet:
                    click.echo(
                        f"· {name} already exists "
                        f"({format_bytes(event.downloaded)}), skipped"
                    )
            elif event.kind == "failed":
                click.echo(f"✗ {name}: {event.message}", err=True)


@cli.command("download")
@click.argument("urls", nargs=-1)
@click.option(
    "--from-file",
    "source_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Queue file: one URL per line, or 'name.ext | URL'.",
)
@click.option(
    "--books-dir",
    default="books",
    show_default=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory to save downloaded books into.",
)
@click.option(
    "--jobs", "-j", default=3, show_default=True, type=click.IntRange(1, 16),
    help="Parallel downloads.",
)
@click.option(
    "--retries", default=4, show_default=True, type=click.IntRange(0, 20),
    help="Attempts per file before giving up.",
)
@click.option(
    "--timeout", default=60.0, show_default=True,
    help="Read timeout per HTTP request, in seconds.",
)
@click.option("--overwrite", is_flag=True, help="Replace files that already exist.")
@click.option(
    "--short-names",
    is_flag=True,
    help="Shorten Anna's Archive names to 'Title -- Author.ext'.",
)
@click.option(
    "--retry-failed",
    is_flag=True,
    help="Re-queue files that failed or were interrupted in earlier runs.",
)
@click.option(
    "--ingest",
    "ingest_after",
    is_flag=True,
    help="Ingest newly downloaded EPUBs after the queue finishes.",
)
@click.option(
    "--header",
    "headers",
    multiple=True,
    metavar="NAME: VALUE",
    help="Extra HTTP header (repeatable).",
)
@click.option("--cookie", default=None, help="Cookie header value, e.g. 'a=1; b=2'.")
@click.option(
    "--cookie-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Browser-exported Netscape cookies.txt file.",
)
@click.option("--quiet", "-q", is_flag=True, help="Only print errors and the summary.")
def download_cmd(
    urls: tuple[str, ...],
    source_file: Path | None,
    books_dir: Path,
    jobs: int,
    retries: int,
    timeout: float,
    overwrite: bool,
    short_names: bool,
    retry_failed: bool,
    ingest_after: bool,
    headers: tuple[str, ...],
    cookie: str | None,
    cookie_file: Path | None,
    quiet: bool,
) -> None:
    """Download book files with resume, retries and file validation.

    URLs are saved into BOOKS_DIR (books/ by default), resuming any existing
    .part files and skipping files that are already present.
    """
    from . import config
    from .downloads import (
        DownloadSource,
        DownloadState,
        download_books,
        format_bytes,
        load_netscape_cookies,
        parse_cookie_string,
        parse_sources_file,
    )

    sources = [DownloadSource(url=url) for url in urls]
    if source_file is not None:
        try:
            sources.extend(parse_sources_file(source_file))
        except (OSError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc

    if retry_failed:
        state = DownloadState(config.DOWNLOADS_STATE_PATH)
        pending = state.urls_with_status("failed", "downloading", "pending")
        if not pending:
            click.echo("No failed downloads to retry.")
        sources.extend(DownloadSource(url=url) for url in pending)

    if not sources:
        raise click.UsageError(
            "Pass at least one URL, --from-file or --retry-failed."
        )

    extra_headers: dict[str, str] = {}
    for raw in headers:
        if ":" not in raw:
            raise click.BadParameter(f"expected 'Name: value', got {raw!r}")
        name, value = raw.split(":", 1)
        extra_headers[name.strip()] = value.strip()

    cookies: dict[str, str] = {}
    if cookie:
        cookies.update(parse_cookie_string(cookie))
    if cookie_file is not None:
        try:
            cookies.update(load_netscape_cookies(cookie_file))
        except OSError as exc:
            raise click.ClickException(f"Cannot read cookie file: {exc}") from exc

    reporter = _DownloadReporter(quiet=quiet, show_progress=jobs == 1)
    try:
        results = download_books(
            sources,
            books_dir=books_dir,
            jobs=jobs,
            retries=retries,
            timeout=timeout,
            overwrite=overwrite,
            short_names=short_names,
            headers=extra_headers,
            cookies=cookies,
            on_event=reporter,
        )
    except KeyboardInterrupt:
        click.echo(
            "\nInterrupted. Partial files are kept — run again or use "
            "--retry-failed to resume.",
            err=True,
        )
        raise SystemExit(130) from None

    counts = Counter(result.status for result in results)
    downloaded_bytes = sum(
        result.downloaded_bytes for result in results if result.status == "done"
    )
    parts = []
    if counts["done"]:
        parts.append(f"{counts['done']} downloaded ({format_bytes(downloaded_bytes)})")
    if counts["skipped"]:
        parts.append(f"{counts['skipped']} skipped")
    if counts["failed"]:
        parts.append(f"{counts['failed']} failed")
    click.echo("— " + (", ".join(parts) if parts else "nothing to do"))
    if counts["failed"]:
        click.echo(
            "Failed files keep their .part data; re-run with --retry-failed "
            "to resume them.",
            err=True,
        )

    if ingest_after:
        _sync(books_dir)


@cli.command("downloads")
@click.option("--json", "as_json", is_flag=True, help="Print raw queue state.")
def downloads_cmd(as_json: bool) -> None:
    """Show download history, failures and partial files."""
    from . import config
    from .downloads import DownloadState, format_bytes

    state = DownloadState(config.DOWNLOADS_STATE_PATH)
    if as_json:
        click.echo(json.dumps({"items": state.items}, indent=2, sort_keys=True))
        return
    if not state.items:
        click.echo(
            f"No downloads recorded yet (state: {config.DOWNLOADS_STATE_PATH})."
        )
        return

    counts = Counter(
        entry.get("status", "unknown") for entry in state.items.values()
    )
    summary = " · ".join(f"{status}: {count}" for status, count in sorted(counts.items()))
    click.echo(f"{len(state.items)} tracked — {summary}\n")

    entries = sorted(
        state.items.values(),
        key=lambda entry: entry.get("updated_at", ""),
        reverse=True,
    )
    for entry in entries:
        status = (entry.get("status") or "unknown")[:12].ljust(12)
        size = format_bytes(entry.get("downloaded_bytes") or 0).rjust(9)
        name = Path(entry.get("target") or entry.get("name") or entry["url"]).name
        if len(name) > 74:
            name = name[:71] + "..."
        click.echo(f"{status} {size}  {name}")
        if entry.get("error"):
            click.echo(f"{'':22}  {entry['error']}")


@cli.command("agent-search")
@click.argument("query")
@click.option("--top-k", default=5, show_default=True, help="Max results to show.")
@click.option("--book", default=None, help="Filter by source_stem.")
@click.option("--verbose", "-v", is_flag=True, help="Show agent reasoning steps.")
def agent_search_cmd(query: str, top_k: int, book: str | None, verbose: bool) -> None:
    """Multi-hop agentic search using Context-1 model."""
    from .agent_search import agent_search

    click.echo("Running agent search (this may take a few seconds)...")
    results = agent_search(query, book=book, verbose=verbose)
    if not results:
        click.echo("No results found.")
        return
    for i, r in enumerate(results[:top_k], 1):
        click.echo(f"\n{'='*60}")
        section = f"  [{r['section']}]" if r.get("section") else ""
        label = edition_label(r)
        edition = f" ({label})" if label else ""
        click.echo(
            f"[{i}] {r['book_title']}{edition}  pp. {r['page_start']}–{r['page_end']}"
            f"{section}  (score: {r['score']:.3f})"
        )
        click.echo(f"{'='*60}")
        text = r["text"]
        if len(text) > 800:
            text = text[:800] + " …"
        click.echo(text)


@cli.command("list")
def list_cmd() -> None:
    """List ingested books."""
    books = list_books()
    if not books:
        click.echo("No books ingested yet.")
        return
    for b in sorted(books, key=lambda book: book["book_title"].casefold()):
        click.echo(
            f"  {b['chunks']:>5d} chunks  {edition_label(b):>24s}  "
            f"\"{b['book_title']}\"  [{b['source_stem']}]"
        )


@cli.command()
@click.argument("source_stem")
def delete(source_stem: str) -> None:
    """Delete all chunks for a book by source_stem."""
    count = delete_by_source(source_stem)
    if count:
        click.echo(f"Deleted {count} chunks for '{source_stem}'.")
    else:
        click.echo(f"No chunks found for '{source_stem}'.")


@cli.command()
@click.option("--port", default=7777, show_default=True, help="Server port.")
@click.option("--host", default="0.0.0.0", show_default=True)
def serve(port: int, host: str) -> None:
    """Start HTTP API server for search."""
    import uvicorn

    from .server import app

    click.echo(f"Starting server at http://{host}:{port}")
    click.echo(f"  GET /search?q=...&top_k=5")
    click.echo(f"  GET /books")
    uvicorn.run(app, host=host, port=port)


@cli.command("mcp")
def mcp_cmd() -> None:
    """Run the MCP stdio server."""
    from .mcp_server import main as mcp_main

    mcp_main()


@cli.command("eval")
@click.argument("file", type=click.Path(exists=True))
@click.option(
    "--mode",
    type=click.Choice(["search", "agent-search", "compare"]),
    default="search",
    show_default=True,
    help="Which retrieval mode to evaluate.",
)
@click.option(
    "--compare-to",
    type=click.Choice(["search", "agent-search"]),
    default="agent-search",
    show_default=True,
    help="Candidate mode when --mode=compare.",
)
@click.option("--top-k", default=None, type=int, help="Override top_k for all cases.")
@click.option("--repeat", default=1, show_default=True, type=int, help="Repeat each case and average latency.")
@click.option("--json-output", is_flag=True, help="Print the raw JSON report.")
@click.option("--show-results", is_flag=True, help="Include ranked results per case.")
@click.option(
    "--allow-missing-targets",
    is_flag=True,
    help="Run even if the dataset targets books or headings missing from the index.",
)
def eval_cmd(
    file: str,
    mode: str,
    compare_to: str,
    top_k: int | None,
    repeat: int,
    json_output: bool,
    show_results: bool,
    allow_missing_targets: bool,
) -> None:
    """Evaluate search relevance from a JSON dataset."""
    from .eval import StaleDatasetError, compare_file, evaluate_file, format_text_report

    try:
        if mode == "compare":
            report = compare_file(
                file,
                baseline_mode="search",
                candidate_mode=compare_to,
                top_k=top_k,
                repeat=repeat,
                allow_missing_targets=allow_missing_targets,
            )
        else:
            report = evaluate_file(
                file, mode=mode, top_k=top_k, repeat=repeat,
                allow_missing_targets=allow_missing_targets,
            )
    except StaleDatasetError as exc:
        raise click.ClickException(str(exc)) from exc
    if json_output:
        click.echo(json.dumps(report, indent=2, ensure_ascii=False))
        return
    click.echo(format_text_report(report, show_results=show_results))
