import hashlib
import os
import re
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMADB_DIR = Path(os.environ.get("CHROMADB_DIR", PROJECT_ROOT / "data" / "chromadb"))
MANIFEST_PATH = CHROMADB_DIR / "manifest.json"
# Versioned library catalog (rag.catalog); lives next to books/ in the repo root.
CATALOG_PATH = Path(os.environ.get("CATALOG_PATH", PROJECT_ROOT.parent / "library.toml"))

# Embedding model (served by Ollama)
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "nomic-embed-text")
_KNOWN_EMBEDDING_DIMS = {
    "nomic-embed-text": 768,
    "BAAI/bge-m3": 1024,
    "bge-m3": 1024,
    "embeddinggemma": 768,
    "qwen3-embedding:0.6b": 1024,
    "qwen3-embedding:4b": 2560,
    "qwen3-embedding:8b": 4096,
}
EMBEDDING_DIM = int(
    os.environ.get(
        "EMBEDDING_DIM",
        str(_KNOWN_EMBEDDING_DIMS.get(EMBEDDING_MODEL, 0)),
    )
)

# Task prompts the embedding models were trained with: queries and documents
# get different prefixes, and omitting them degrades retrieval (model cards).
# Keyed by model name without the Ollama tag.
_EMBEDDING_PROMPTS = {
    "nomic-embed-text": ("search_query: ", "search_document: "),
    "qwen3-embedding": (
        "Instruct: Given a question about software engineering, retrieve "
        "passages from technical books that answer it\nQuery: ",
        "",
    ),
    "embeddinggemma": ("task: search result | query: ", "title: none | text: "),
}
EMBEDDING_PROMPTS_ENABLED = os.environ.get("EMBEDDING_PROMPTS", "0") != "0"
EMBEDDING_QUERY_PREFIX, EMBEDDING_DOCUMENT_PREFIX = (
    _EMBEDDING_PROMPTS.get(EMBEDDING_MODEL.split(":", 1)[0], ("", ""))
    if EMBEDDING_PROMPTS_ENABLED
    else ("", "")
)
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

# Docling chunker needs a HuggingFace tokenizer for token counting
CHUNKER_TOKENIZER = "BAAI/bge-m3"

# Chunking
CHUNK_TARGET_CHARS = 1500
CHUNK_OVERLAP_CHARS = 200
MIN_CHUNK_CHARS = 50
PAGE_MARKER_PATTERN = r"<!--\s*Page\s+(\d+)\s*-->"
EPUB_CHUNK_MAX_TOKENS = int(os.environ.get("EPUB_CHUNK_MAX_TOKENS", "384"))
EPUB_CHUNK_OVERLAP_TOKENS = int(os.environ.get("EPUB_CHUNK_OVERLAP_TOKENS", "48"))
EPUB_CHUNK_MAX_CHARS = int(os.environ.get("EPUB_CHUNK_MAX_CHARS", "2200"))
EPUB_CHUNK_OVERLAP_CHARS = int(os.environ.get("EPUB_CHUNK_OVERLAP_CHARS", "300"))
# OCR text out of content images during EPUB ingest (Apple Vision, macOS only)
EPUB_IMAGE_OCR = os.environ.get("EPUB_IMAGE_OCR", "1") != "0"
OCR_CACHE_DIR = Path(os.environ.get("OCR_CACHE_DIR", PROJECT_ROOT / "data" / "ocr_cache"))

# Book download manager (`rag download`)
DOWNLOADS_DIR = Path(
    os.environ.get("DOWNLOADS_DIR", PROJECT_ROOT / "data" / "downloads")
)
DOWNLOADS_STATE_PATH = DOWNLOADS_DIR / "state.json"

# ChromaDB
COLLECTION_NAMESPACE = os.environ.get("COLLECTION_NAMESPACE", "books")


def _sanitize_collection_part(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    return cleaned or "default"


_DEFAULT_COLLECTION_NAME = (
    f"{COLLECTION_NAMESPACE}__{_sanitize_collection_part(EMBEDDING_MODEL)}"
)
if EMBEDDING_DIM > 0:
    _DEFAULT_COLLECTION_NAME += f"__{EMBEDDING_DIM}d"
if EMBEDDING_QUERY_PREFIX or EMBEDDING_DOCUMENT_PREFIX:
    # Prompts change the vectors, so prompted and plain embeddings must never
    # share a collection; the hash also separates future prompt revisions.
    _prompt_hash = hashlib.sha1(
        f"{EMBEDDING_QUERY_PREFIX}\0{EMBEDDING_DOCUMENT_PREFIX}".encode("utf-8")
    ).hexdigest()[:8]
    _DEFAULT_COLLECTION_NAME += f"__p{_prompt_hash}"

COLLECTION_NAME = os.environ.get("COLLECTION_NAME", _DEFAULT_COLLECTION_NAME)

# Reranker (cross-encoder applied after initial retrieval)
RERANKER_MODEL = os.environ.get("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_ENABLED = os.environ.get("RERANK_ENABLED", "1") != "0"
RERANK_OVERSAMPLE = int(os.environ.get("RERANK_OVERSAMPLE", "3"))
# Token limit per (query, passage) pair. The model accepts 8192, but chunks are
# ~500 tokens and long padded batches make memory use explode on MPS.
RERANKER_MAX_LENGTH = int(os.environ.get("RERANKER_MAX_LENGTH", "512"))

# Retrieval
HYBRID_RETRIEVAL_ENABLED = os.environ.get("HYBRID_RETRIEVAL_ENABLED", "1") != "0"
HYBRID_DENSE_MULTIPLIER = int(os.environ.get("HYBRID_DENSE_MULTIPLIER", "4"))
HYBRID_LEXICAL_MULTIPLIER = int(os.environ.get("HYBRID_LEXICAL_MULTIPLIER", "4"))
HYBRID_RRF_K = int(os.environ.get("HYBRID_RRF_K", "60"))
MULTI_QUERY_ENABLED = os.environ.get("MULTI_QUERY_ENABLED", "0") != "0"
MULTI_QUERY_MAX_QUERIES = int(os.environ.get("MULTI_QUERY_MAX_QUERIES", "4"))
RESULT_DIVERSITY_ENABLED = os.environ.get("RESULT_DIVERSITY_ENABLED", "0") != "0"
RESULT_DIVERSITY_MAX_PER_SOURCE = int(os.environ.get("RESULT_DIVERSITY_MAX_PER_SOURCE", "2"))

# Agent search (Context-1 model served via mlx_lm.server or compatible API)
AGENT_MODEL_URL = os.environ.get("AGENT_MODEL_URL", "http://localhost:8090")
AGENT_MAX_TURNS = int(os.environ.get("AGENT_MAX_TURNS", "10"))
