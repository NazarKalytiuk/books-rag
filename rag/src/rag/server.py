"""HTTP API server for semantic book search.

Endpoints:
  GET  /search?q=...&top_k=5&book=...  — semantic search
  GET  /books                           — list ingested books
  GET  /health                          — health check

Run:
  python -m rag.server
  # or: uvicorn rag.server:app --port 7777
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from .catalog import edition_label
from .embeddings import embedding_status
from .library import (
    expand_passage_context,
    get_library_status,
    get_passage_view,
    get_section_view,
    list_books as list_books_view,
    search_passages,
)
from .search import search as do_search

app = FastAPI(
    title="Book RAG",
    description="Semantic search over ingested books — like Context7 for your library.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health(response: Response):
    """Report 503 when dense retrieval is unavailable.

    Search keeps answering lexically in that state, so without this the
    outage is invisible to callers and to the container healthcheck.
    """
    embedding = embedding_status()
    if not embedding["available"]:
        response.status_code = 503
        return {"status": "degraded", "embedding": embedding}
    return {"status": "ok", "embedding": embedding}


@app.get("/books")
def books():
    """List all ingested books."""
    return list_books_view()["books"]


@app.get("/api/status")
def api_status():
    """Structured library status for remote MCP adapters."""
    return get_library_status()


@app.get("/api/books")
def api_books(
    query: str | None = Query(None, description="Optional title/source_stem filter"),
):
    """Structured book listing."""
    return list_books_view(query=query)


@app.get("/api/passages/search")
def api_search_passages(
    q: str = Query(..., description="Search query"),
    top_k: int = Query(5, ge=1, le=50, description="Number of results"),
    book: str | None = Query(None, description="Filter by source_stem"),
    include_text: bool = Query(False, description="Include full passage text"),
):
    """Structured passage search for remote clients and MCP adapters."""
    return search_passages(q, top_k=top_k, book=book, include_text=include_text)


@app.get("/api/passages/{doc_id}")
def api_get_passage(doc_id: str):
    """Fetch a single passage by ID."""
    payload = get_passage_view(doc_id)
    if payload is None:
        raise HTTPException(status_code=404, detail=f"Passage not found: {doc_id}")
    return payload


@app.get("/api/passages/{doc_id}/context")
def api_expand_passage_context(
    doc_id: str,
    before: int = Query(1, ge=0, le=10, description="Chunks before the center passage"),
    after: int = Query(1, ge=0, le=10, description="Chunks after the center passage"),
):
    """Fetch neighboring chunks around a passage."""
    payload = expand_passage_context(doc_id, before=before, after=after)
    if payload is None:
        raise HTTPException(status_code=404, detail=f"Passage not found: {doc_id}")
    return payload


@app.get("/api/sections")
def api_get_section(
    book: str = Query(..., description="Book source_stem"),
    section: str = Query(..., description="Section name"),
):
    """Fetch a structured section view."""
    payload = get_section_view(book, section)
    if payload is None:
        raise HTTPException(
            status_code=404,
            detail=f"No section '{section}' found in book '{book}'",
        )
    return payload


@app.get("/search")
def search(
    q: str = Query(..., description="Search query"),
    top_k: int = Query(5, ge=1, le=50, description="Number of results"),
    book: str | None = Query(None, description="Filter by source_stem"),
):
    """Semantic search across ingested books. Returns JSON."""
    results = do_search(q, top_k=top_k, book=book)
    return results


@app.get("/context", response_class=PlainTextResponse)
def context(
    q: str = Query(..., description="Search query"),
    top_k: int = Query(10, ge=1, le=50, description="Number of raw results to fetch"),
    book: str | None = Query(None, description="Filter by source_stem"),
):
    """Semantic search — returns plain text formatted for LLMs (like Context7).

    Fetches top_k raw results, then merges chunks from the same section
    into single passages to eliminate redundancy and provide fuller context.
    """
    results = do_search(q, top_k=top_k, book=book)
    if not results:
        return "No results found for this query."

    # Group by (book, section) and merge texts, keeping best score
    merged = _merge_by_section(results)

    parts: list[str] = []
    for m in merged:
        sect = f" > {m['section']}" if m.get("section") else ""
        header = f"### {m['book_title']}{sect}"
        label = edition_label(m)
        edition = f" ({label})" if label else ""
        source = f"Source: {m['book_title']}{edition}, score: {m['score']:.3f}"
        hint = ""
        if m.get("section"):
            hint = f"\nFull section: /section?book={m['source_stem']}&section={m['section']}"
        parts.append(f"{header}\n\n{source}{hint}\n\n{m['text']}")

    return "\n\n--------------------------------\n\n".join(parts)


@app.get("/agent-search")
def agent_search_endpoint(
    q: str = Query(..., description="Search query"),
    top_k: int = Query(5, ge=1, le=50, description="Max results"),
    book: str | None = Query(None, description="Filter by source_stem"),
):
    """Multi-hop agentic search using Context-1 model."""
    from .agent_search import agent_search

    results = agent_search(q, book=book)
    return results[:top_k]


@app.get("/section", response_class=PlainTextResponse)
def section(
    book: str = Query(..., description="Book source_stem"),
    section: str = Query(..., description="Section name"),
):
    """Fetch full text of a specific section. Use after /context to get more detail."""
    payload = get_section_view(book, section)
    if payload is None:
        return f"No section '{section}' found in book '{book}'."

    header = f"### {payload['book_title']} > {payload['section']}"
    return f"{header}\n\n{payload['text']}"


def _merge_by_section(results: list[dict]) -> list[dict]:
    """Merge results from the same (book, section) into one passage.

    Chunks are sorted by chunk_index within each section so the text
    reads in order. Deduplicates overlapping text between adjacent chunks.
    """
    from collections import OrderedDict

    groups: OrderedDict[str, dict] = OrderedDict()
    for r in results:
        section = r.get("section", "")
        if section:
            key = f"{r['source_stem']}::{section}"
        else:
            key = f"{r['source_stem']}::__chunk__::{r.get('chunk_index', 0)}"
        if key not in groups:
            groups[key] = {
                "book_title": r["book_title"],
                "edition": r.get("edition"),
                "year": r.get("year"),
                "status": r.get("status", "complete"),
                "source_stem": r["source_stem"],
                "section": section,
                "score": r["score"],
                "chunks": [],
            }
        else:
            # Keep best score
            if r["score"] > groups[key]["score"]:
                groups[key]["score"] = r["score"]
        groups[key]["chunks"].append(r)

    merged: list[dict] = []
    for g in groups.values():
        # Sort chunks by chunk_index for reading order
        chunks = sorted(g["chunks"], key=lambda c: c.get("chunk_index", 0))
        # Merge texts, skipping duplicates
        seen_texts: set[str] = set()
        text_parts: list[str] = []
        for c in chunks:
            # Use first 100 chars as dedup key (handles overlap between chunks)
            dedup_key = c["text"][:100]
            if dedup_key not in seen_texts:
                seen_texts.add(dedup_key)
                text_parts.append(c["text"])

        merged.append({
            **{key: value for key, value in g.items() if key != "chunks"},
            "text": "\n\n".join(text_parts),
        })

    return merged


def main():
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=7777)


if __name__ == "__main__":
    main()
