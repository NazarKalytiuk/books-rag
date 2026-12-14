"""CLI for the Google RAG subproject."""

from __future__ import annotations

from pathlib import Path

import click

from .epub_ingest import ingest_epub
from .search import search as do_search
from .store import delete_by_source, list_books
from . import vertex_vector_search


@click.group()
def cli() -> None:
    """Google-backed RAG for books."""


def _missing_epubs(books_dir: Path) -> list[Path]:
    indexed = {book["source_stem"] for book in list_books()}
    return [path for path in sorted(books_dir.glob("*.epub")) if path.stem not in indexed]


@cli.command("ingest-epub")
@click.argument("file", type=click.Path(exists=True))
@click.option("--title", default=None, help="Book title for metadata.")
def ingest_epub_cmd(file: str, title: str | None) -> None:
    click.echo(f"Ingesting EPUB {file} ...")
    result = ingest_epub(file, title=title)
    click.echo(
        f"Done: {result['book_title']} - {result['chunks']} chunks stored "
        f"(stem: {result['source_stem']})"
    )


@cli.command("reingest-epubs")
@click.option(
    "--books-dir",
    default="../books",
    show_default=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Directory containing EPUB files.",
)
def reingest_epubs_cmd(books_dir: Path) -> None:
    epubs = sorted(books_dir.glob("*.epub"))
    if not epubs:
        click.echo(f"No EPUB files found in {books_dir}")
        return

    click.echo(f"Re-ingesting {len(epubs)} EPUB files from {books_dir} ...")
    for path in epubs:
        source_stem = path.stem
        deleted = delete_by_source(source_stem)
        click.echo(f"  [{source_stem}] deleted old chunks: {deleted}")
        result = ingest_epub(path)
        click.echo(
            f"  [{source_stem}] stored {result['chunks']} chunks "
            f'for "{result["book_title"]}"'
        )

    click.echo("Re-ingest complete.")


@cli.command("sync-new-books")
@click.option(
    "--books-dir",
    default="../books",
    show_default=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Directory containing EPUB files.",
)
def sync_new_books_cmd(books_dir: Path) -> None:
    """Ingest only EPUB books missing from the Google-backed vector store."""
    epubs = sorted(books_dir.glob("*.epub"))
    if not epubs:
        click.echo(f"No EPUB files found in {books_dir}")
        return

    missing = _missing_epubs(books_dir)
    if not missing:
        click.echo(f"No new EPUB books to ingest from {books_dir}")
        return

    click.echo(f"Syncing {len(missing)} new EPUB files from {books_dir} ...")
    failures: list[tuple[str, str]] = []
    for path in missing:
        try:
            result = ingest_epub(path)
        except Exception as exc:
            failures.append((path.stem, str(exc)))
            click.echo(f"  [{path.stem}] failed: {exc}")
            continue
        click.echo(
            f"  [{result['source_stem']}] stored {result['chunks']} chunks "
            f'for "{result["book_title"]}"'
        )

    if failures:
        click.echo(f"Sync complete with {len(failures)} failures.")
        for source_stem, error in failures:
            click.echo(f"  [{source_stem}] {error}")
        return

    click.echo("Sync complete.")


@cli.command()
@click.argument("query")
@click.option("--top-k", default=5, show_default=True, help="Number of results.")
@click.option("--book", default=None, help="Filter by source_stem.")
def search(query: str, top_k: int, book: str | None) -> None:
    results = do_search(query, top_k=top_k, book=book)
    if not results:
        click.echo("No results found.")
        return

    for index, result in enumerate(results, start=1):
        click.echo(f"\n{'=' * 60}")
        section = f"  [{result['section']}]" if result.get("section") else ""
        click.echo(
            f"[{index}] {result['book_title']}{section}  "
            f"(score: {result['score']:.3f})"
        )
        click.echo(f"{'=' * 60}")
        text = result["text"]
        if len(text) > 800:
            text = text[:800] + " ..."
        click.echo(text)


@cli.command("list")
def list_cmd() -> None:
    books = list_books()
    if not books:
        click.echo("No books ingested yet.")
        return

    for book in books:
        click.echo(
            f"  {book['source_stem']:30s}  {book['chunks']:>5d} chunks  "
            f'  "{book["book_title"]}"'
        )


@cli.command()
@click.argument("source_stem")
def delete(source_stem: str) -> None:
    count = delete_by_source(source_stem)
    if count:
        click.echo(f"Deleted {count} chunks for '{source_stem}'.")
    else:
        click.echo(f"No chunks found for '{source_stem}'.")


@cli.group("vertex")
def vertex_group() -> None:
    """Vertex AI Vector Search helpers."""


@vertex_group.command("create-index")
@click.option("--display-name", required=True, help="Vertex index display name.")
def vertex_create_index_cmd(display_name: str) -> None:
    index = vertex_vector_search.create_streaming_index(display_name)
    click.echo(f"Created Vertex index: {index.resource_name}")


@vertex_group.command("create-endpoint")
@click.option("--display-name", required=True, help="Vertex endpoint display name.")
def vertex_create_endpoint_cmd(display_name: str) -> None:
    endpoint = vertex_vector_search.create_index_endpoint(display_name)
    click.echo(f"Created Vertex index endpoint: {endpoint.resource_name}")


@vertex_group.command("deploy-index")
@click.option("--index-name", default=None, help="Override VERTEX_INDEX_NAME.")
@click.option(
    "--endpoint-name",
    default=None,
    help="Override VERTEX_INDEX_ENDPOINT_NAME.",
)
def vertex_deploy_index_cmd(index_name: str | None, endpoint_name: str | None) -> None:
    deployment = vertex_vector_search.deploy_index(
        index_name=index_name,
        endpoint_name=endpoint_name,
    )
    click.echo(f"Deployment started: {deployment}")
