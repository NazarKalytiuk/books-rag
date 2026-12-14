from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOTENV_PATH = PROJECT_ROOT / ".env"

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

if load_dotenv is not None and DOTENV_PATH.exists():
    load_dotenv(DOTENV_PATH)

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
GOOGLE_API_BASE = os.environ.get(
    "GOOGLE_API_BASE",
    "https://generativelanguage.googleapis.com/v1beta",
)
GOOGLE_EMBEDDING_MODEL = os.environ.get(
    "GOOGLE_EMBEDDING_MODEL",
    "gemini-embedding-2-preview",
)
GOOGLE_EMBEDDING_DIM = int(os.environ.get("GOOGLE_EMBEDDING_DIM", "3072"))

VECTOR_BACKEND = os.environ.get("VECTOR_BACKEND", "vertex_vector_search")


def _resolve_chromadb_dir() -> Path:
    raw = os.environ.get("CHROMADB_DIR")
    if not raw:
        return PROJECT_ROOT / "data" / "chromadb"
    path = Path(raw)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


CHROMADB_DIR = _resolve_chromadb_dir()
MANIFEST_PATH = CHROMADB_DIR / "manifest.json"
DOC_CACHE_DIR = PROJECT_ROOT / "data" / "doc_cache"
DOC_CACHE_PATH = DOC_CACHE_DIR / "documents.jsonl"

CHUNK_TARGET_CHARS = int(os.environ.get("CHUNK_TARGET_CHARS", "1800"))
CHUNK_OVERLAP_CHARS = int(os.environ.get("CHUNK_OVERLAP_CHARS", "240"))
MIN_CHUNK_CHARS = int(os.environ.get("MIN_CHUNK_CHARS", "80"))

EPUB_CHUNK_MAX_CHARS = int(os.environ.get("EPUB_CHUNK_MAX_CHARS", "2200"))
EPUB_CHUNK_OVERLAP_CHARS = int(os.environ.get("EPUB_CHUNK_OVERLAP_CHARS", "300"))

COLLECTION_NAMESPACE = os.environ.get("COLLECTION_NAMESPACE", "books_google")


def _sanitize_collection_part(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    return cleaned or "default"


_DEFAULT_COLLECTION_NAME = (
    f"{COLLECTION_NAMESPACE}__{_sanitize_collection_part(GOOGLE_EMBEDDING_MODEL)}"
    f"__{GOOGLE_EMBEDDING_DIM}d"
)
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", _DEFAULT_COLLECTION_NAME)

HYBRID_RETRIEVAL_ENABLED = os.environ.get("HYBRID_RETRIEVAL_ENABLED", "1") != "0"
HYBRID_DENSE_MULTIPLIER = int(os.environ.get("HYBRID_DENSE_MULTIPLIER", "4"))
HYBRID_LEXICAL_MULTIPLIER = int(os.environ.get("HYBRID_LEXICAL_MULTIPLIER", "4"))
HYBRID_RRF_K = int(os.environ.get("HYBRID_RRF_K", "60"))

VERTEX_PROJECT_ID = os.environ.get("VERTEX_PROJECT_ID", "static-smoke-483513-f1")
VERTEX_LOCATION = os.environ.get("VERTEX_LOCATION", "europe-central2")
VERTEX_INDEX_NAME = os.environ.get(
    "VERTEX_INDEX_NAME",
    "projects/831017605048/locations/europe-central2/indexes/3858203894052028416",
)
VERTEX_INDEX_ENDPOINT_NAME = os.environ.get(
    "VERTEX_INDEX_ENDPOINT_NAME",
    "projects/831017605048/locations/europe-central2/indexEndpoints/3803333865779494912",
)
VERTEX_DEPLOYED_INDEX_ID = os.environ.get(
    "VERTEX_DEPLOYED_INDEX_ID",
    "books_google_3072",
)
VERTEX_PUBLIC_ENDPOINT_ENABLED = (
    os.environ.get("VERTEX_PUBLIC_ENDPOINT_ENABLED", "1") != "0"
)
VERTEX_APPROXIMATE_NEIGHBORS_COUNT = int(
    os.environ.get("VERTEX_APPROXIMATE_NEIGHBORS_COUNT", "150")
)
VERTEX_LEAF_NODE_EMBEDDING_COUNT = int(
    os.environ.get("VERTEX_LEAF_NODE_EMBEDDING_COUNT", "1000")
)
VERTEX_LEAVES_TO_SEARCH_PERCENT = int(
    os.environ.get("VERTEX_LEAVES_TO_SEARCH_PERCENT", "10")
)
