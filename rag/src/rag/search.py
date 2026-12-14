"""Search pipeline: embed query → query DB → rerank → return structured results."""

from __future__ import annotations

import logging

from . import embeddings, lexical, store
from .config import (
    HYBRID_DENSE_MULTIPLIER,
    HYBRID_LEXICAL_MULTIPLIER,
    HYBRID_RETRIEVAL_ENABLED,
    HYBRID_RRF_K,
    MULTI_QUERY_ENABLED,
    RESULT_DIVERSITY_ENABLED,
    RESULT_DIVERSITY_MAX_PER_SOURCE,
    RERANK_ENABLED,
    RERANK_OVERSAMPLE,
)
from .query_plan import decompose_query

logger = logging.getLogger(__name__)


def search(
    query: str,
    top_k: int = 5,
    book: str | None = None,
    include_ids: bool = False,
) -> list[dict]:
    """Semantic search across ingested books.

    When reranking is enabled, over-fetches candidates from the vector store
    and reranks them with a cross-encoder for better relevance.

    Returns a list of result dicts, each with:
      text, source_stem, book_title, page_start, page_end, chunk_index, section, score
    """
    candidate_k = top_k * RERANK_OVERSAMPLE if RERANK_ENABLED else top_k
    queries = [query]
    if MULTI_QUERY_ENABLED and not book:
        queries = decompose_query(query) or [query]

    ranked_lists: list[tuple[list[dict], float]] = []
    last_error: Exception | None = None
    for index, variant in enumerate(queries):
        try:
            weight = 1.0 if index == 0 else 0.55
            ranked_lists.append((_retrieve_candidates(variant, candidate_k, book), weight))
        except Exception as exc:
            last_error = exc
            if not HYBRID_RETRIEVAL_ENABLED:
                raise

    if len(ranked_lists) > 1:
        results = _fuse_ranked_lists(ranked_lists)
    elif ranked_lists:
        results = ranked_lists[0][0]
    else:
        results = []

    if not results and last_error is not None:
        raise last_error

    # Dedupe the full ranked pool before truncating, otherwise collapsing
    # same-section chunks leaves fewer than top_k results.
    results = _dedupe_results(results)

    if RERANK_ENABLED and results:
        from .rerank import rerank
        # Hybrid fusion returns several times candidate_k items; the
        # cross-encoder only scores the best candidate_k of them. Scoring the
        # whole pool costs seconds per query and grows memory on MPS.
        results = rerank(query, results[:candidate_k])

    if RESULT_DIVERSITY_ENABLED and not book:
        results = _diversify_results(results, top_k)
    else:
        results = results[:top_k]

    if not include_ids:
        for result in results:
            result.pop("id", None)

    return results


def _retrieve_candidates(query: str, candidate_k: int, book: str | None) -> list[dict]:
    dense_error: Exception | None = None
    results: list[dict] = []

    try:
        results = _dense_search(query, top_k=candidate_k, book=book)
    except Exception as exc:
        dense_error = exc
        if not HYBRID_RETRIEVAL_ENABLED:
            raise
        logger.warning(
            "Dense retrieval failed, falling back to lexical-only results: %s",
            exc,
        )

    if HYBRID_RETRIEVAL_ENABLED:
        dense_extra = results
        if dense_error is None:
            dense_extra = _dense_search(
                query,
                top_k=max(candidate_k, candidate_k * HYBRID_DENSE_MULTIPLIER),
                book=book,
            )
        lexical_results = lexical.search(
            query,
            top_k=max(candidate_k, candidate_k * HYBRID_LEXICAL_MULTIPLIER),
            book=book,
        )
        results = _fuse_results(dense_extra, lexical_results)
        if not results and dense_error is not None:
            raise dense_error

    return results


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
        results.append({
            **store.chunk_result(doc_id, doc, meta),
            "score_dense": 1 - dist,
            "score": 1 - dist,
        })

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

    results = list(fused.values())
    results.sort(key=lambda item: item["score"], reverse=True)
    return results


def _fuse_ranked_lists(ranked_lists: list[tuple[list[dict], float]]) -> list[dict]:
    fused: dict[str, dict] = {}

    for ranked, weight in ranked_lists:
        for rank, result in enumerate(ranked, start=1):
            item = fused.setdefault(result["id"], dict(result))
            item["score"] = item.get("score", 0.0) + (weight / (HYBRID_RRF_K + rank))

    results = list(fused.values())
    results.sort(key=lambda item: item["score"], reverse=True)
    return results


def _dedupe_results(results: list[dict]) -> list[dict]:
    deduped: list[dict] = []
    seen: set[tuple] = set()

    for result in results:
        section = (result.get("section") or "").strip().casefold()
        if section:
            key = ("section", result["source_stem"], section)
        else:
            key = ("chunk", result["source_stem"], result.get("chunk_index", -1))

        if key in seen:
            continue
        seen.add(key)
        deduped.append(result)

    return deduped


def _diversify_results(results: list[dict], top_k: int) -> list[dict]:
    if len(results) <= top_k:
        return results[:top_k]

    selected: list[dict] = []
    selected_ids: set[str] = set()
    per_source_cap = 1

    while len(selected) < top_k and per_source_cap <= max(1, RESULT_DIVERSITY_MAX_PER_SOURCE):
        added = False
        source_counts: dict[str, int] = {}
        for item in selected:
            source_counts[item["source_stem"]] = source_counts.get(item["source_stem"], 0) + 1

        for result in results:
            result_id = result.get("id")
            if result_id and result_id in selected_ids:
                continue

            source = result["source_stem"]
            if source_counts.get(source, 0) >= per_source_cap:
                continue

            selected.append(result)
            if result_id:
                selected_ids.add(result_id)
            source_counts[source] = source_counts.get(source, 0) + 1
            added = True
            if len(selected) >= top_k:
                break

        if not added:
            per_source_cap += 1
        else:
            per_source_cap += 1

    if len(selected) < top_k:
        for result in results:
            result_id = result.get("id")
            if result_id and result_id in selected_ids:
                continue
            selected.append(result)
            if result_id:
                selected_ids.add(result_id)
            if len(selected) >= top_k:
                break

    return selected[:top_k]
