"""Embedding wrapper using Ollama API.

Calls Ollama's local embedding endpoint — no PyTorch loaded in-process.
"""

from __future__ import annotations

import math
import re

import requests

from .config import (
    EMBEDDING_DOCUMENT_PREFIX,
    EMBEDDING_MODEL,
    EMBEDDING_QUERY_PREFIX,
    OLLAMA_BASE_URL,
)

_BATCH_SIZE = 64
_CONTEXT_LENGTH_MARKER = "input length exceeds the context length"
_STATUS_TIMEOUT_SECONDS = 3


def embedding_status() -> dict:
    """Report whether Ollama is reachable and serves the embedding model.

    Uses /api/show, which resolves tags (e.g. ":latest") the same way
    /api/embed does, without computing an embedding.
    """
    status = {"model": EMBEDDING_MODEL, "base_url": OLLAMA_BASE_URL, "available": False}
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/show",
            json={"model": EMBEDDING_MODEL},
            timeout=_STATUS_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        status["error"] = f"Ollama unreachable: {exc.__class__.__name__}"
        return status

    if resp.status_code == 404:
        status["error"] = f"Model '{EMBEDDING_MODEL}' is not pulled in Ollama"
    elif not resp.ok:
        status["error"] = f"Ollama returned HTTP {resp.status_code}"
    else:
        status["available"] = True
    return status


def embed_query(text: str) -> list[float]:
    """Embed a single search query."""
    return _embed_one(text, EMBEDDING_QUERY_PREFIX)


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Embed a batch of document passages."""
    all_vecs: list[list[float]] = []

    for i in range(0, len(texts), _BATCH_SIZE):
        batch = texts[i : i + _BATCH_SIZE]
        try:
            all_vecs.extend(_embed_batch(batch, EMBEDDING_DOCUMENT_PREFIX))
        except requests.HTTPError as exc:
            if not _is_context_length_error(exc):
                raise
            all_vecs.extend(
                _embed_one_with_fallback(text, EMBEDDING_DOCUMENT_PREFIX) for text in batch
            )

        done = min(i + _BATCH_SIZE, len(texts))
        print(f"  Embedded {done}/{len(texts)} passages")

    return all_vecs


def _embed_batch(texts: list[str], prefix: str) -> list[list[float]]:
    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/embed",
        json={"model": EMBEDDING_MODEL, "input": [prefix + text for text in texts]},
    )
    _raise_for_status(resp)
    return resp.json()["embeddings"]


def _embed_one(text: str, prefix: str) -> list[float]:
    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/embed",
        json={"model": EMBEDDING_MODEL, "input": prefix + text},
    )
    _raise_for_status(resp)
    return resp.json()["embeddings"][0]


def _embed_one_with_fallback(text: str, prefix: str) -> list[float]:
    try:
        return _embed_one(text, prefix)
    except requests.HTTPError as exc:
        if not _is_context_length_error(exc):
            raise

    # Each part keeps the task prefix: it is part of the model input, not text.
    parts = _split_text_for_embedding(text)
    if len(parts) == 1 and parts[0] == text:
        raise RuntimeError("Failed to split an over-context passage for embedding")
    return _average_vectors([_embed_one_with_fallback(part, prefix) for part in parts])


def _split_text_for_embedding(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return [text]

    for separator in ("\n\n", "\n"):
        parts = [part.strip() for part in stripped.split(separator) if part.strip()]
        if len(parts) > 1:
            midpoint = max(1, len(parts) // 2)
            return [separator.join(parts[:midpoint]), separator.join(parts[midpoint:])]

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", stripped) if part.strip()]
    if len(sentences) > 1:
        midpoint = max(1, len(sentences) // 2)
        return [" ".join(sentences[:midpoint]), " ".join(sentences[midpoint:])]

    words = stripped.split()
    if len(words) > 1:
        midpoint = max(1, len(words) // 2)
        return [" ".join(words[:midpoint]), " ".join(words[midpoint:])]

    midpoint = len(stripped) // 2
    if midpoint <= 0:
        return [text]
    return [stripped[:midpoint], stripped[midpoint:]]


def _average_vectors(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        raise ValueError("No vectors to average")

    dims = len(vectors[0])
    averaged = [
        sum(vector[index] for vector in vectors) / len(vectors)
        for index in range(dims)
    ]
    norm = math.sqrt(sum(value * value for value in averaged))
    if norm == 0:
        return averaged
    return [value / norm for value in averaged]


def _is_context_length_error(exc: requests.HTTPError) -> bool:
    response = exc.response
    if response is None:
        return False
    return response.status_code == 400 and _CONTEXT_LENGTH_MARKER in response.text.lower()


def _raise_for_status(response: requests.Response) -> None:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        body = response.text.strip()
        if body:
            exc.args = (*exc.args, body[:500])
        raise
