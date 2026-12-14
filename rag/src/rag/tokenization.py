"""Tokenizer helpers with a local-only Hugging Face fast path.

For offline/local workflows, we prefer a cached tokenizer. If it is not
available, we fall back to a stable heuristic token counter so ingest still
works without network access.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .config import CHUNKER_TOKENIZER

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@lru_cache(maxsize=1)
def _get_tokenizer():
    try:
        from transformers import AutoTokenizer
    except Exception:
        return None

    try:
        return AutoTokenizer.from_pretrained(
            CHUNKER_TOKENIZER,
            local_files_only=True,
        )
    except Exception:
        return None


def count_tokens(text: str) -> int:
    tokenizer = _get_tokenizer()
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return _estimate_tokens(text)


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_TOKEN_RE.findall(text))

