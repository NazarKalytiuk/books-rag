"""Search pipeline for the Google RAG subproject."""

from __future__ import annotations

from . import embeddings, lexical, store
from .config import (
    HYBRID_DENSE_MULTIPLIER,
    HYBRID_LEXICAL_MULTIPLIER,
    HYBRID_RETRIEVAL_ENABLED,
    HYBRID_RRF_K,
)
from .sections import normalize_section_name


def search(query: str, top_k: int = 5, book: str | None = None) -> list[dict]:
    candidate_k = top_k
    dense_results = _dense_search(
        query,
        top_k=max(candidate_k, candidate_k * HYBRID_DENSE_MULTIPLIER),
        book=book,
    )

    if not HYBRID_RETRIEVAL_ENABLED:
        return dense_results[:top_k]

    lexical_results = lexical.search(
        query,
        top_k=max(candidate_k, candidate_k * HYBRID_LEXICAL_MULTIPLIER),
        book=book,
    )
    return _fuse_results(dense_results, lexical_results)[:top_k]


def _dense_search(query: str, top_k: int, book: str | None) -> list[dict]:
    vec = embeddings.embed_query(query)
    where = {"source_stem": book} if book else None
    raw = store.query(embedding=vec, top_k=top_k, where=where)

    results: list[dict] = []
    if not raw["ids"] or not raw["ids"][0]:
        return results

    for doc_id, doc, meta, dist in zip(
        raw["ids"][0],
        raw["documents"][0],
        raw["metadatas"][0],
        raw["distances"][0],
    ):
        results.append(store.format_result(doc_id, doc, meta, dist))

    return results


def _fuse_results(dense_results: list[dict], lexical_results: list[dict]) -> list[dict]:
    fused: dict[str, dict] = {}

    for rank, result in enumerate(dense_results, start=1):
        item = fused.setdefault(result["id"], dict(result))
        item["score"] = item.get("score", 0.0) + (1.0 / (HYBRID_RRF_K + rank))
        item["score_dense"] = result.get("score_dense", item.get("score_dense", 0.0))

    for rank, result in enumerate(lexical_results, start=1):
        item = fused.setdefault(result["id"], dict(result))
        item["score"] = item.get("score", 0.0) + (1.0 / (HYBRID_RRF_K + rank))
        item["score_lexical"] = result.get(
            "score_lexical",
            item.get("score_lexical", 0.0),
        )

    items = list(fused.values())
    items.sort(key=lambda item: item["score"], reverse=True)
    return items
