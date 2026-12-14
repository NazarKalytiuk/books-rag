"""Heuristic query decomposition for multi-concept retrieval."""

from __future__ import annotations

import re

from .config import MULTI_QUERY_MAX_QUERIES

_SPACE_RE = re.compile(r"\s+")
_LEADIN_RE = re.compile(
    r"^(how does|how do|how to|what is|what are|what|why does|why do|why|when|where)\s+",
    re.IGNORECASE,
)
_SPLIT_PATTERNS = [
    re.compile(r"\s+and\s+what\s+(?:is|are)\s+the\s+", re.IGNORECASE),
    re.compile(r"\s+and\s+", re.IGNORECASE),
    re.compile(r"\s+without\s+", re.IGNORECASE),
    re.compile(r"\s+vs\.?\s+", re.IGNORECASE),
    re.compile(r"\s+versus\s+", re.IGNORECASE),
]


def decompose_query(query: str) -> list[str]:
    """Return a small set of query variants for retrieval fusion."""
    normalized = _normalize(query)
    if not normalized:
        return []

    candidates = [normalized]
    candidates.extend(_rewrite_query(normalized))
    candidates.extend(_split_query(normalized))

    seen: set[str] = set()
    deduped: list[str] = []
    for candidate in candidates:
        cleaned = _normalize(candidate)
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        deduped.append(cleaned)
        if len(deduped) >= MULTI_QUERY_MAX_QUERIES:
            break
    return deduped


def _split_query(query: str) -> list[str]:
    parts: list[str] = []
    for pattern in _SPLIT_PATTERNS:
        split = [
            _strip_leadin(piece.strip(" ,.;:"))
            for piece in pattern.split(query)
            if piece.strip(" ,.;:")
        ]
        if len(split) >= 2:
            parts.extend(split)
    return [part for part in parts if _is_specific_fragment(part)]


def _rewrite_query(query: str) -> list[str]:
    variants: list[str] = []
    stripped = _strip_leadin(query)

    if re.search(r"\bwithout\b", query, re.IGNORECASE):
        parts = re.split(r"\bwithout\b", query, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            left = _strip_leadin(parts[0])
            right = _normalize(parts[1])
            if left:
                variants.append(left)
            if left and right:
                base_topic = _topic_tail(left)
                variants.append(f"alternatives to {right} in {base_topic}")

    if re.search(r"\btradeoffs?\b", query, re.IGNORECASE):
        base = re.sub(r"\band\s+what\s+(?:is|are)\s+the\s+tradeoffs?\b", "", stripped, flags=re.IGNORECASE)
        base = re.sub(r"\bwhat\s+(?:is|are)\s+the\s+tradeoffs?\b", "", base, flags=re.IGNORECASE)
        base = re.sub(r"\btradeoffs?\b", "", base, flags=re.IGNORECASE)
        base = _normalize(base)
        if base:
            variants.append(base)
            variants.append(f"tradeoffs of {base}")

    if re.search(r"\brelate(?:s)?\s+to\b", query, re.IGNORECASE):
        parts = re.split(r"\brelate(?:s)?\s+to\b", query, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            left = _strip_leadin(parts[0])
            right = _strip_leadin(parts[1])
            if left:
                variants.append(left)
            if right:
                variants.append(right)
            if left and right:
                variants.append(f"{left} {right}")

    if stripped != query and len(stripped) >= 8:
        variants.append(stripped)

    return variants


def _strip_leadin(query: str) -> str:
    return _normalize(_LEADIN_RE.sub("", query))


def _normalize(text: str) -> str:
    return _SPACE_RE.sub(" ", text).strip(" ,.;:\n\t")


def _topic_tail(text: str) -> str:
    parts = re.split(r"\b(?:across|for|in|with|when)\b", text, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 2:
        tail = _normalize(parts[1])
        if tail:
            return tail
    return text


def _is_specific_fragment(text: str) -> bool:
    if len(text) < 8:
        return False
    words = text.split()
    if len(words) < 2:
        return False
    if text.casefold() in {"tradeoffs", "patterns"}:
        return False
    return True
