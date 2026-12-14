"""Lightweight lexical retrieval for the Google RAG corpus."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from . import store
from .sections import normalize_section_name

_TOKEN_RE = re.compile(r"\b[^\W_]{2,}\b", re.UNICODE)
_BM25_K1 = 1.5
_BM25_B = 0.75
_LOW_SIGNAL_SECTION_RE = re.compile(
    r"\b(table of contents|contents|index)\b",
    re.IGNORECASE,
)


def clear_cache() -> None:
    _load_corpus.cache_clear()


def search(query: str, top_k: int = 5, book: str | None = None) -> list[dict]:
    query_terms = _tokenize(query)
    if not query_terms:
        return []

    corpus = _load_corpus(store.get_collection_name(), book)
    if corpus["size"] == 0:
        return []

    idf = corpus["idf"]
    avg_doc_len = corpus["avg_doc_len"] or 1.0
    results: list[dict] = []

    for doc in corpus["docs"]:
        score = 0.0
        tf = doc["term_freq"]
        doc_len = doc["doc_len"] or 1

        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue

            numerator = freq * (_BM25_K1 + 1)
            denominator = freq + _BM25_K1 * (
                1 - _BM25_B + _BM25_B * (doc_len / avg_doc_len)
            )
            score += idf.get(term, 0.0) * (numerator / denominator)

        score *= _quality_multiplier(doc["metadata"], doc["text"])
        if score <= 0:
            continue

        meta = doc["metadata"]
        section = normalize_section_name(meta.get("section", ""))
        results.append({
            "id": doc["id"],
            "text": doc["text"],
            "source_stem": meta["source_stem"],
            "book_title": meta.get("book_title", ""),
            "page_start": meta.get("page_start", 0),
            "page_end": meta.get("page_end", 0),
            "chunk_index": meta.get("chunk_index", 0),
            "section": section,
            "document_id": meta.get("document_id", ""),
            "chapter_id": meta.get("chapter_id", ""),
            "chapter_title": meta.get("chapter_title", ""),
            "chapter_path": meta.get("chapter_path", ""),
            "heading_level": meta.get("heading_level", 0),
            "epub_item_href": meta.get("epub_item_href", ""),
            "score_lexical": float(score),
        })

    results.sort(key=lambda item: item["score_lexical"], reverse=True)
    return results[:top_k]


@lru_cache(maxsize=8)
def _load_corpus(collection_name: str, book: str | None) -> dict:
    corpus_docs = store.get_corpus_documents(book=book)
    if not corpus_docs:
        return {"docs": [], "idf": {}, "avg_doc_len": 0.0, "size": 0}

    entries: list[dict] = []
    doc_freq: Counter[str] = Counter()
    total_len = 0

    for item in corpus_docs:
        doc_id = item["id"]
        text = item["text"]
        meta = item["metadata"]
        weighted_text = _build_weighted_text(text, meta)
        term_freq = Counter(_tokenize(weighted_text))
        doc_len = sum(term_freq.values())
        total_len += doc_len
        for term in term_freq:
            doc_freq[term] += 1
        entries.append({
            "id": doc_id,
            "text": text,
            "metadata": meta,
            "term_freq": term_freq,
            "doc_len": doc_len,
        })

    size = len(entries)
    idf = {
        term: math.log(1 + ((size - freq + 0.5) / (freq + 0.5)))
        for term, freq in doc_freq.items()
    }
    avg_doc_len = total_len / size if size else 0.0

    return {
        "docs": entries,
        "idf": idf,
        "avg_doc_len": avg_doc_len,
        "size": size,
    }


def _tokenize(text: str) -> list[str]:
    return [match.group(0).casefold() for match in _TOKEN_RE.finditer(text)]


def _build_weighted_text(text: str, meta: dict) -> str:
    section = normalize_section_name(meta.get("section", ""))
    book_title = meta.get("book_title", "")
    return "\n".join([section, section, book_title, text])


def _quality_multiplier(meta: dict, text: str) -> float:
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
