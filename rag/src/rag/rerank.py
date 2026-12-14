"""Cross-encoder reranker for search results.

Loads a CrossEncoder model lazily on first use and scores (query, passage)
pairs to reorder initial retrieval results by relevance.
"""

from __future__ import annotations

from sentence_transformers import CrossEncoder

from .config import RERANKER_MAX_LENGTH, RERANKER_MODEL

_model: CrossEncoder | None = None


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder(RERANKER_MODEL, max_length=RERANKER_MAX_LENGTH)
    return _model


def rerank(
    query: str,
    results: list[dict],
) -> list[dict]:
    """Rerank search results using a cross-encoder.

    Takes the initial retrieval results, scores each (query, text) pair,
    and returns all of them sorted by cross-encoder score. Truncation is left
    to the caller so that dedupe/diversity can still fill top_k.
    """
    if not results:
        return results

    model = _get_model()
    pairs = [(query, r["text"]) for r in results]
    scores = model.predict(pairs)

    for r, score in zip(results, scores):
        r["score"] = float(score)

    results.sort(key=lambda r: r["score"], reverse=True)
    return results
