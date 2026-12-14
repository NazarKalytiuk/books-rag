"""Agentic multi-hop search using Chroma Context-1.

Drives the Context-1 model through an observe-reason-act loop:
  1. Model receives query + tool definitions
  2. Model emits tool calls (search_corpus, grep_corpus, read_document, prune_chunks)
  3. Harness executes tools against ChromaDB and feeds results back
  4. Loop until model emits final answer or max turns reached

Requires Context-1 served via an OpenAI-compatible completions API
(e.g. `mlx_lm.server --model foadmk/context-1-MLX-MXFP4 --port 8090`).
"""

from __future__ import annotations

import json
import re

import requests

from . import store
from .config import AGENT_MAX_TURNS, AGENT_MODEL_URL
from .sections import normalize_section_name

# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYSTEM_MSG = (
    "You are a retrieval agent. Your task is to find the most relevant "
    "passages from a book corpus to answer the user's query.\n"
    "Use the provided tools to search, read, and filter documents.\n"
    "When you have gathered enough relevant information, output your "
    "final answer on the 'final' channel as JSON with a 'selected_ids' "
    "array containing only the passage IDs you consider most relevant.\n"
    "Knowledge cutoff: 2024-06\n"
    "Reasoning: medium\n\n"
    "# Valid channels: analysis, commentary, final. "
    "Channel must be included for every message.\n"
    "Calls to these tools must go to the commentary channel: 'functions'."
)

TOOL_NAMESPACE = """\
## functions

namespace functions {

// Semantic search over the document corpus. Returns passages ranked by relevance.
type search_corpus = (_: {
// The search query
query: string,
// Number of results to return
top_k?: number, // default: 5
}) => any;

// Regex search across all documents in the corpus.
type grep_corpus = (_: {
// Regex pattern to match
pattern: string,
}) => any;

// Retrieve the full text of a document chunk by its ID.
type read_document = (_: {
// The chunk ID returned by search_corpus or grep_corpus
doc_id: string,
}) => any;

// Prune irrelevant chunks from your working context. Only the listed IDs are kept.
type prune_chunks = (_: {
// Chunk IDs to retain
keep_ids: string[],
}) => any;

} // namespace functions"""

_MAX_ACTION_LOG = 8
_MAX_WORKING_SET_DOCS = 12
_MAX_DOC_PREVIEW_CHARS = 1200


def _build_prompt(
    query: str,
    book: str | None,
    action_log: list[str],
    working_set: dict[str, dict],
) -> str:
    """Build a fresh prompt from the current agent state."""
    parts: list[str] = []

    # System
    parts.append(f"<|start|>system<|message|>{SYSTEM_MSG}<|end|>")

    # Developer (instructions + tools)
    dev = "# Instructions\n\n"
    if book:
        dev += f"Restrict your searches to the book with source_stem: {book}\n\n"
    dev += (
        "Decompose complex queries into sub-queries. "
        "Search iteratively—use results from one search to inform the next. "
        "Prune irrelevant results to stay within context limits. "
        "Before sending your final answer, ensure the IDs in 'selected_ids' "
        "are the exact passages you want returned.\n\n"
        f"# Tools\n\n{TOOL_NAMESPACE}"
    )
    parts.append(f"<|start|>developer<|message|>{dev}<|end|>")

    state_lines = [
        "# Current State",
        "",
        "Action log:",
        *_format_action_log(action_log),
        "",
        "Working set:",
        *_format_working_set(working_set),
    ]
    parts.append(
        f"<|start|>developer<|message|>{chr(10).join(state_lines)}<|end|>"
    )

    # User query
    parts.append(f"<|start|>user<|message|>{query}<|end|>")

    return "".join(parts) + "<|start|>assistant"


def _format_action_log(action_log: list[str]) -> list[str]:
    if not action_log:
        return ["- No tools called yet."]
    return [f"- {entry}" for entry in action_log[-_MAX_ACTION_LOG:]]


def _format_working_set(working_set: dict[str, dict]) -> list[str]:
    if not working_set:
        return ["- Working set is empty. Search first."]

    docs = sorted(
        working_set.values(),
        key=lambda item: item.get("score", 0.0),
        reverse=True,
    )[:_MAX_WORKING_SET_DOCS]

    lines: list[str] = []
    for doc in docs:
        text = doc.get("text", "").strip()
        if len(text) > _MAX_DOC_PREVIEW_CHARS:
            text = text[:_MAX_DOC_PREVIEW_CHARS] + " ..."
        title = doc.get("book_title") or doc.get("source_stem", "")
        section = doc.get("section", "")
        pages = f"pp. {doc.get('page_start', 0)}-{doc.get('page_end', 0)}"
        score = doc.get("score", 0.0)
        header = f"- {doc['id']} | {title} | {pages} | score={score:.4f}"
        if section:
            header += f" | section={section}"
        lines.append(header)
        lines.append(text or "[empty text]")
        lines.append("")

    return lines[:-1]


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

_RE_TOOL_CALL = re.compile(
    r"to=functions\.(\w+).*?<\|message\|>(.*)",
    re.DOTALL,
)
_RE_FINAL = re.compile(
    r"<\|channel\|>final<\|message\|>(.*)", re.DOTALL
)


def _parse_response(text: str) -> dict:
    """Parse raw model output into a structured action."""
    m = _RE_TOOL_CALL.search(text)
    if m:
        name = m.group(1)
        args_raw = m.group(2).strip()
        try:
            args = json.loads(args_raw)
        except json.JSONDecodeError:
            args = {"_raw": args_raw}
        return {"type": "tool_call", "name": name, "arguments": args}

    m = _RE_FINAL.search(text)
    if m:
        return {"type": "final", "content": m.group(1).strip()}

    # Fallback — treat as thinking / analysis that didn't resolve
    return {"type": "analysis", "content": text}


def _extract_selected_ids(content: str, available_ids: list[str]) -> list[str]:
    """Extract selected chunk IDs from a final message."""
    candidates = [content.strip()]

    fenced = re.findall(r"```(?:json)?\s*(.*?)```", content, re.DOTALL)
    candidates.extend(block.strip() for block in fenced if block.strip())

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue

        if isinstance(payload, dict):
            for key in ("selected_ids", "ids", "passage_ids", "doc_ids"):
                value = payload.get(key)
                if isinstance(value, list):
                    return [str(item) for item in value]
        if isinstance(payload, list):
            return [str(item) for item in payload]

    selected: list[str] = []
    for doc_id in available_ids:
        if re.search(rf"(?<!\w){re.escape(doc_id)}(?!\w)", content):
            selected.append(doc_id)
    return selected


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def _tool_search_corpus(args: dict, book: str | None) -> list[dict]:
    from .search import search as shared_search

    query = args.get("query", "")
    top_k = min(int(args.get("top_k", 5)), 20)
    results = shared_search(query, top_k=top_k, book=book, include_ids=True)
    for result in results:
        result["text"] = result["text"][:500]
        result["score"] = round(float(result.get("score", 0.0)), 4)
    return results


def _tool_grep_corpus(args: dict, book: str | None) -> list[dict]:
    pattern = args.get("pattern", "")
    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error:
        return [{"error": f"Invalid regex: {pattern}"}]

    where = {"source_stem": book} if book else None
    matches: list[dict] = []
    for id_, doc, meta in store.iter_chunks(where=where, include_documents=True):
        if regex.search(doc):
            matches.append({
                "id": id_,
                "text": doc[:300],
                "source_stem": meta["source_stem"],
                "section": meta.get("section", ""),
            })
            if len(matches) >= 10:
                break
    return matches


def _tool_read_document(args: dict) -> dict:
    doc_id = args.get("doc_id", "")
    col = store._get_collection()
    result = col.get(ids=[doc_id], include=["documents", "metadatas"])
    if result["ids"]:
        return {
            "id": result["ids"][0],
            "text": result["documents"][0],
            **result["metadatas"][0],
        }
    return {"error": f"Document {doc_id} not found"}


def _execute_tool(name: str, args: dict, book: str | None) -> str:
    """Dispatch and return JSON-serialized result."""
    if name == "search_corpus":
        result = _tool_search_corpus(args, book)
    elif name == "grep_corpus":
        result = _tool_grep_corpus(args, book)
    elif name == "read_document":
        result = _tool_read_document(args)
    elif name == "prune_chunks":
        result = {"status": "ok", "kept": args.get("keep_ids", [])}
    else:
        result = {"error": f"Unknown tool: {name}"}
    return json.dumps(result, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Model interaction
# ---------------------------------------------------------------------------

def _generate(prompt: str) -> str:
    """Call the completions API and return raw generated text."""
    resp = requests.post(
        f"{AGENT_MODEL_URL}/v1/completions",
        json={
            "prompt": prompt,
            "max_tokens": 2048,
            "temperature": 0.7,
            "stop": ["<|call|>", "<|return|>"],
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["text"]


# ---------------------------------------------------------------------------
# Main agent loop
# ---------------------------------------------------------------------------

def agent_search(
    query: str,
    book: str | None = None,
    max_turns: int | None = None,
    verbose: bool = False,
) -> list[dict]:
    """Run agentic multi-hop retrieval.

    Returns a list of result dicts compatible with search.search() output.
    """
    if max_turns is None:
        max_turns = AGENT_MAX_TURNS

    collected: dict[str, dict] = {}  # chunk_id → chunk data visible to the model
    action_log: list[str] = []
    consecutive_analysis = 0
    selected_ids: list[str] = []

    for turn in range(max_turns):
        prompt = _build_prompt(query, book, action_log, collected)
        raw = _generate(prompt)
        parsed = _parse_response(raw)

        if verbose:
            print(f"\n--- Turn {turn + 1}: {parsed['type']} ---")

        if parsed["type"] == "tool_call":
            consecutive_analysis = 0
            name = parsed["name"]
            args = parsed["arguments"]
            if verbose:
                print(f"  Tool: {name}({json.dumps(args, ensure_ascii=False)})")

            result_json = _execute_tool(name, args, book)
            action_log.append(f"{name}({json.dumps(args, ensure_ascii=False)})")

            # Track retrieved chunks
            try:
                result_data = json.loads(result_json)
                if isinstance(result_data, list):
                    for r in result_data:
                        if "id" in r and "error" not in r:
                                collected[r["id"]] = r
                elif isinstance(result_data, dict) and "id" in result_data:
                    collected[result_data["id"]] = result_data
            except json.JSONDecodeError:
                pass

            # Handle prune
            if name == "prune_chunks":
                keep = set(args.get("keep_ids", []))
                collected = {k: v for k, v in collected.items() if k in keep}
                action_log.append(f"working_set now has {len(collected)} chunks")
            else:
                action_log.append(_summarize_tool_result(name, result_json))

            if verbose:
                print(f"  Collected chunks: {len(collected)}")

        elif parsed["type"] == "final":
            selected_ids = _extract_selected_ids(parsed["content"], list(collected.keys()))
            if verbose:
                print(f"  Final answer received.")
                if selected_ids:
                    print(f"  Selected IDs: {selected_ids}")
            break

        elif parsed["type"] == "analysis":
            consecutive_analysis += 1
            if verbose:
                print(f"  Analysis: {parsed['content'][:200]}...")
            # Break out if model is stuck in analysis loop
            if consecutive_analysis >= 3:
                if verbose:
                    print("  (stopping — analysis loop detected)")
                break

    # Build results in the same format as search.search()
    # Re-fetch full text for selected chunks (or current working set as fallback).
    results: list[dict] = []
    result_ids = selected_ids or list(collected.keys())
    if result_ids:
        col = store._get_collection()
        full = col.get(ids=result_ids, include=["documents", "metadatas"])
        for id_, doc, meta in zip(full["ids"], full["documents"], full["metadatas"]):
            results.append({
                "id": id_,
                "text": doc,
                "source_stem": meta["source_stem"],
                "book_title": meta.get("book_title", ""),
                "page_start": meta["page_start"],
                "page_end": meta["page_end"],
                "chunk_index": meta.get("chunk_index", 0),
                "section": normalize_section_name(meta.get("section", "")),
                "score": collected[id_].get("score", 0.0),
            })

    # Sort by score descending
    results.sort(key=lambda r: r["score"], reverse=True)
    return results


def _summarize_tool_result(name: str, result_json: str) -> str:
    try:
        payload = json.loads(result_json)
    except json.JSONDecodeError:
        return f"{name} returned non-JSON output"

    if isinstance(payload, list):
        ids = [item["id"] for item in payload if isinstance(item, dict) and "id" in item]
        if ids:
            sample = ", ".join(ids[:3])
            suffix = "..." if len(ids) > 3 else ""
            return f"{name} returned {len(ids)} chunks: {sample}{suffix}"
        return f"{name} returned {len(payload)} items"

    if isinstance(payload, dict) and "id" in payload:
        return f"{name} loaded {payload['id']}"

    if isinstance(payload, dict) and payload.get("status") == "ok":
        kept = payload.get("kept", [])
        return f"{name} kept {len(kept)} chunks"

    return f"{name} completed"
