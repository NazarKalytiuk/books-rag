"""Google embedding wrapper for Gemini Embedding 2."""

from __future__ import annotations

import math

import requests

from .config import (
    GOOGLE_API_BASE,
    GOOGLE_API_KEY,
    GOOGLE_EMBEDDING_DIM,
    GOOGLE_EMBEDDING_MODEL,
)

_BATCH_SIZE = 32


def embed_query(text: str) -> list[float]:
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY is not set")

    url = f"{GOOGLE_API_BASE}/models/{GOOGLE_EMBEDDING_MODEL}:embedContent"
    payload = {
        "model": f"models/{GOOGLE_EMBEDDING_MODEL}",
        "content": {
            "parts": [{"text": _format_query(text)}],
        },
        "output_dimensionality": GOOGLE_EMBEDDING_DIM,
    }
    response = requests.post(
        url,
        json=payload,
        headers={"x-goog-api-key": GOOGLE_API_KEY},
        timeout=120,
    )
    response.raise_for_status()
    body = response.json()
    return _normalize(body["embedding"]["values"])


def embed_passages(texts: list[str], titles: list[str] | None = None) -> list[list[float]]:
    formatted = [
        _format_document(text, titles[index] if titles else None)
        for index, text in enumerate(texts)
    ]

    vectors: list[list[float]] = []
    for start in range(0, len(formatted), _BATCH_SIZE):
        batch = formatted[start : start + _BATCH_SIZE]
        vectors.extend(_embed_contents(batch))
        done = min(start + _BATCH_SIZE, len(formatted))
        print(f"  Embedded {done}/{len(formatted)} passages")
    return vectors


def _embed_contents(contents: list[str]) -> list[list[float]]:
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY is not set")

    url = f"{GOOGLE_API_BASE}/models/{GOOGLE_EMBEDDING_MODEL}:batchEmbedContents"
    payload = {
        "requests": [
            {
                "model": f"models/{GOOGLE_EMBEDDING_MODEL}",
                "content": {
                    "parts": [{"text": item}],
                },
                "output_dimensionality": GOOGLE_EMBEDDING_DIM,
            }
            for item in contents
        ]
    }

    response = requests.post(
        url,
        json=payload,
        headers={"x-goog-api-key": GOOGLE_API_KEY},
        timeout=120,
    )
    response.raise_for_status()
    body = response.json()
    embeddings = body.get("embeddings", [])
    return [_normalize(item["values"]) for item in embeddings]


def _format_query(text: str) -> str:
    return f"task: search result | query: {text.strip()}"


def _format_document(text: str, title: str | None) -> str:
    clean_text = text.strip()
    if title:
        return f"title: {title.strip()} | text: {clean_text}"
    return f"title: none | text: {clean_text}"


def _normalize(values: list[float]) -> list[float]:
    if GOOGLE_EMBEDDING_DIM == 3072:
        return values

    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0:
        return values
    return [value / norm for value in values]
