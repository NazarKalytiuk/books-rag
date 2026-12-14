"""Local document cache used alongside managed vector backends."""

from __future__ import annotations

import json

from .config import DOC_CACHE_DIR, DOC_CACHE_PATH


def upsert_documents(items: list[dict]) -> None:
    current = _load_map()
    for item in items:
        current[item["id"]] = item
    _write_map(current)


def delete_by_source(source_stem: str) -> list[str]:
    current = _load_map()
    removed_ids = [
        doc_id
        for doc_id, item in current.items()
        if item["metadata"].get("source_stem") == source_stem
    ]
    for doc_id in removed_ids:
        current.pop(doc_id, None)
    _write_map(current)
    return removed_ids


def get_documents(book: str | None = None) -> list[dict]:
    items = list(_load_map().values())
    if book:
        items = [item for item in items if item["metadata"].get("source_stem") == book]
    items.sort(key=lambda item: item["metadata"].get("chunk_index", 0))
    return items


def get_documents_by_ids(ids: list[str]) -> list[dict]:
    current = _load_map()
    return [current[item_id] for item_id in ids if item_id in current]


def list_books() -> list[dict]:
    books: dict[str, dict] = {}
    for item in _load_map().values():
        meta = item["metadata"]
        stem = meta["source_stem"]
        if stem not in books:
            books[stem] = {
                "source_stem": stem,
                "source": meta.get("source", ""),
                "book_title": meta.get("book_title", ""),
                "chunks": 0,
            }
        books[stem]["chunks"] += 1
    return list(books.values())


def _load_map() -> dict[str, dict]:
    if not DOC_CACHE_PATH.exists():
        return {}

    items: dict[str, dict] = {}
    for line in DOC_CACHE_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        items[payload["id"]] = payload
    return items


def _write_map(items: dict[str, dict]) -> None:
    DOC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(items[item_id], ensure_ascii=False)
        for item_id in sorted(
            items,
            key=lambda key: (
                items[key]["metadata"].get("source_stem", ""),
                items[key]["metadata"].get("chunk_index", 0),
                key,
            ),
        )
    ]
    DOC_CACHE_PATH.write_text(
        "\n".join(lines) + ("\n" if lines else ""),
        encoding="utf-8",
    )
