"""MCP server for structured book retrieval.

Supports two backend modes:
  - local mode: query ChromaDB directly in this process
  - remote mode: proxy tool calls to a remote HTTP API via RAG_API_URL

The remote mode is useful when agents run on other machines in your LAN.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any
from urllib.parse import urljoin

import requests

from .library import (
    expand_passage_context,
    get_library_status,
    get_passage_view,
    get_section_view,
    list_books,
    search_passages,
)

SERVER_NAME = "book-rag"
SERVER_VERSION = "0.2.0"
RAG_API_URL = os.environ.get("RAG_API_URL", "").strip().rstrip("/")
REQUEST_TIMEOUT_SECONDS = 30

TOOLS = [
    {
        "name": "library_status",
        "description": (
            "Return collection metadata, number of books/chunks, active embedding "
            "model, and whether reranking is enabled."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_books",
        "description": (
            "List books available in the library. Optionally filter by title or "
            "source_stem."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional title/source_stem filter.",
                }
            },
        },
    },
    {
        "name": "search_passages",
        "description": (
            "Search for relevant passages. Returns doc_id, score, section, pages, "
            "snippet, and optionally full text."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to search for in the library.",
                },
                "book": {
                    "type": "string",
                    "description": "Optional source_stem filter.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results to return (default 5, max 20).",
                    "default": 5,
                },
                "include_text": {
                    "type": "boolean",
                    "description": "Include full passage text in each result.",
                    "default": False,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_passage",
        "description": "Fetch a single passage by doc_id, including full text and metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "Exact passage ID returned by search_passages.",
                }
            },
            "required": ["doc_id"],
        },
    },
    {
        "name": "expand_passage_context",
        "description": (
            "Fetch neighboring chunks around a passage to recover more context when "
            "the initial snippet is too narrow."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "Exact passage ID returned by search_passages.",
                },
                "before": {
                    "type": "integer",
                    "description": "How many chunks before the center chunk to include.",
                    "default": 1,
                },
                "after": {
                    "type": "integer",
                    "description": "How many chunks after the center chunk to include.",
                    "default": 1,
                },
            },
            "required": ["doc_id"],
        },
    },
    {
        "name": "get_section",
        "description": (
            "Fetch a full section by exact book source_stem and section title. Use this "
            "after search_passages when a result has a meaningful section value."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "book": {
                    "type": "string",
                    "description": "Exact source_stem of the book.",
                },
                "section": {
                    "type": "string",
                    "description": "Exact section title.",
                },
            },
            "required": ["book", "section"],
        },
    },
    {
        "name": "resolve_book",
        "description": "Backward-compatible alias for list_books(query=...).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Book name or keyword to search for.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_book_docs",
        "description": (
            "Backward-compatible alias for search_passages with full passage text."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to search for in the books.",
                },
                "book": {
                    "type": "string",
                    "description": "Optional source_stem filter.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results (default 5, max 20).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
]


def _write_message(msg: dict[str, Any]) -> None:
    """Write a JSON-RPC message to stdout using byte-accurate framing."""
    data = json.dumps(msg, ensure_ascii=False).encode("utf-8")
    header = f"Content-Length: {len(data)}\r\n\r\n".encode("ascii")
    sys.stdout.buffer.write(header)
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def _read_message() -> dict[str, Any] | None:
    """Read a JSON-RPC message from stdin using byte-accurate framing."""
    content_length: int | None = None

    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            break

        header = line.decode("ascii", errors="replace").strip()
        if ":" not in header:
            continue
        name, value = header.split(":", 1)
        if name.casefold() == "content-length":
            content_length = int(value.strip())

    if content_length is None:
        raise ValueError("Missing Content-Length header")

    body = sys.stdin.buffer.read(content_length)
    if len(body) != content_length:
        raise ValueError("Unexpected EOF while reading MCP message body")
    return json.loads(body.decode("utf-8"))


def _handle_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method", "")
    msg_id = msg.get("id")
    params = msg.get("params", {})

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": SERVER_NAME,
                    "version": SERVER_VERSION,
                },
            },
        }

    if method == "notifications/initialized":
        return None

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"tools": TOOLS},
        }

    if method == "tools/call":
        tool_name = params.get("name", "")
        args = params.get("arguments", {})
        return _call_tool(msg_id, tool_name, args)

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Unknown method: {method}"},
    }


def _call_tool(msg_id: Any, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    try:
        payload = _dispatch_tool(tool_name, args)
        summary = _summarize_payload(tool_name, payload)
        return _tool_result(msg_id, text=summary, structured=payload)
    except Exception as exc:
        return _tool_error(msg_id, str(exc))


def _dispatch_tool(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    if tool_name == "library_status":
        return _backend_library_status()

    if tool_name in {"list_books", "resolve_book"}:
        query = _opt_str(args, "query")
        return _backend_list_books(query=query)

    if tool_name in {"search_passages", "search_book_docs"}:
        query = _required_str(args, "query")
        top_k = min(_opt_int(args, "top_k", 5), 20)
        book = _opt_str(args, "book")
        include_text = bool(args.get("include_text", tool_name == "search_book_docs"))
        return _backend_search_passages(
            query=query,
            top_k=top_k,
            book=book,
            include_text=include_text,
        )

    if tool_name == "get_passage":
        doc_id = _required_str(args, "doc_id")
        payload = _backend_get_passage(doc_id)
        if payload is None:
            raise ValueError(f"Passage not found: {doc_id}")
        return payload

    if tool_name == "expand_passage_context":
        doc_id = _required_str(args, "doc_id")
        before = min(_opt_int(args, "before", 1), 10)
        after = min(_opt_int(args, "after", 1), 10)
        payload = _backend_expand_passage_context(doc_id, before=before, after=after)
        if payload is None:
            raise ValueError(f"Passage not found: {doc_id}")
        return payload

    if tool_name == "get_section":
        book = _required_str(args, "book")
        section = _required_str(args, "section")
        payload = _backend_get_section(book, section)
        if payload is None:
            raise ValueError(f"No section '{section}' found in book '{book}'")
        return payload

    raise ValueError(f"Unknown tool: {tool_name}")


def _backend_library_status() -> dict[str, Any]:
    if _use_remote_backend():
        return _remote_get_json("/api/status")
    return get_library_status()


def _backend_list_books(query: str | None) -> dict[str, Any]:
    if _use_remote_backend():
        params = {}
        if query:
            params["query"] = query
        return _remote_get_json("/api/books", params=params)
    return list_books(query=query)


def _backend_search_passages(
    *,
    query: str,
    top_k: int,
    book: str | None,
    include_text: bool,
) -> dict[str, Any]:
    if _use_remote_backend():
        params: dict[str, Any] = {
            "q": query,
            "top_k": top_k,
            "include_text": str(include_text).lower(),
        }
        if book:
            params["book"] = book
        return _remote_get_json("/api/passages/search", params=params)
    return search_passages(
        query=query,
        top_k=top_k,
        book=book,
        include_text=include_text,
    )


def _backend_get_passage(doc_id: str) -> dict[str, Any] | None:
    if _use_remote_backend():
        return _remote_get_json_optional(f"/api/passages/{doc_id}")
    return get_passage_view(doc_id)


def _backend_expand_passage_context(
    doc_id: str,
    *,
    before: int,
    after: int,
) -> dict[str, Any] | None:
    if _use_remote_backend():
        return _remote_get_json_optional(
            f"/api/passages/{doc_id}/context",
            params={"before": before, "after": after},
        )
    return expand_passage_context(doc_id, before=before, after=after)


def _backend_get_section(book: str, section: str) -> dict[str, Any] | None:
    if _use_remote_backend():
        return _remote_get_json_optional(
            "/api/sections",
            params={"book": book, "section": section},
        )
    return get_section_view(book, section)


def _use_remote_backend() -> bool:
    return bool(RAG_API_URL)


def _remote_get_json(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    response = requests.get(
        urljoin(RAG_API_URL + "/", path.lstrip("/")),
        params=params,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


def _remote_get_json_optional(
    path: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    response = requests.get(
        urljoin(RAG_API_URL + "/", path.lstrip("/")),
        params=params,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


def _tool_result(msg_id: Any, *, text: str, structured: dict[str, Any]) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "result": {
            "content": [{"type": "text", "text": text}],
            "structuredContent": structured,
        },
    }


def _tool_error(msg_id: Any, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "result": {
            "content": [{"type": "text", "text": f"Error: {message}"}],
            "isError": True,
        },
    }


def _summarize_payload(tool_name: str, payload: dict[str, Any]) -> str:
    if tool_name == "library_status":
        return (
            f"Library ready: {payload['books_count']} books, {payload['chunks_count']} chunks, "
            f"collection={payload['collection_name']}, embedding={payload['embedding_model']}, "
            f"rerank_enabled={payload['rerank_enabled']}"
        )

    if tool_name in {"list_books", "resolve_book"}:
        books = payload.get("books", [])
        if not books:
            return "No matching books found."
        lines = [f"Found {len(books)} book(s):"]
        for book in books:
            lines.append(
                f"- {book['book_title']} | source_stem={book['source_stem']} | chunks={book['chunks']}"
            )
        return "\n".join(lines)

    if tool_name in {"search_passages", "search_book_docs"}:
        results = payload.get("results", [])
        if not results:
            return "No passages found."
        lines = [f"Found {len(results)} passage(s) for query: {payload.get('query', '')}"]
        for index, result in enumerate(results, start=1):
            section = f" | section={result['section']}" if result.get("section") else ""
            pages = f"pp. {result['page_start']}-{result['page_end']}"
            lines.append(
                f"{index}. {result['doc_id']} | {result['book_title']} | {pages}{section} | score={result['score']:.3f}"
            )
            lines.append(result["snippet"])
        return "\n".join(lines)

    if tool_name == "get_passage":
        passage = payload["passage"]
        section = f" > {passage['section']}" if passage.get("section") else ""
        return (
            f"{passage['book_title']}{section}\n"
            f"doc_id={passage['doc_id']} | pp. {passage['page_start']}-{passage['page_end']}\n\n"
            f"{passage.get('text', '')}"
        )

    if tool_name == "expand_passage_context":
        lines = [
            f"Expanded context for {payload['doc_id']} with {payload['chunk_count']} chunk(s).",
            "",
            payload["text"],
        ]
        return "\n".join(lines)

    if tool_name == "get_section":
        return f"{payload['book_title']} > {payload['section']}\n\n{payload['text']}"

    return json.dumps(payload, ensure_ascii=False, indent=2)


def _required_str(args: dict[str, Any], key: str) -> str:
    value = _opt_str(args, key)
    if not value:
        raise ValueError(f"Missing required argument: {key}")
    return value


def _opt_str(args: dict[str, Any], key: str) -> str | None:
    value = args.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _opt_int(args: dict[str, Any], key: str, default: int) -> int:
    value = args.get(key, default)
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer for '{key}': {value!r}") from exc


def main() -> None:
    """Run the MCP server over stdio."""
    while True:
        msg = _read_message()
        if msg is None:
            break
        response = _handle_request(msg)
        if response is not None:
            _write_message(response)


if __name__ == "__main__":
    main()
