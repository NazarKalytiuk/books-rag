# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Local RAG (Retrieval-Augmented Generation) system for semantic search over a personal library of software-engineering books. The library is English EPUBs in `books/` (mostly Anna's Archive downloads); markdown (OCR) and PDF ingestion paths also exist. Uses Ollama-served embeddings (`nomic-embed-text` unless overridden), a ChromaDB vector store, hybrid dense + lexical retrieval and an optional cross-encoder reranker.

## Commands

```bash
# Activate venv (required for all commands); run from the repo root
source .venv/bin/activate

# Ollama must serve the embedding model, otherwise search silently degrades to lexical-only
ollama pull nomic-embed-text

# Library (primary workflow); every ingest records its parameters in library.toml
rag sync-new-books                 # ingest books in books/ that are not in the index yet (PDFs need a library.toml entry)
rag ingest-epub <file.epub> [--title "Title"] [--edition 2 --year 2025 --status early-release]
rag ingest-pdf <file.pdf> --title "Title" --skip-pages "1-12,400-420" --lang en-US [--edition/--year/--status]
rag reingest-epubs                 # delete + re-ingest every EPUB in books/
rag reingest-pdfs                  # delete + re-ingest every PDF listed in library.toml
rag refresh-titles                 # rewrite title/edition/year/status from library.toml (EPUB titles: metadata), no re-embedding
rag remove <source_stem>           # delete chunks, move the file to ~/.Trash, drop the library.toml entry
rag rename <source_stem> <new file name>  # rename a book file; chunks move to the new stem with their embeddings
rag check-library                  # books/ vs index vs library.toml; exit 1 on a mismatch

# Markdown (OCR) ingest
rag ingest <file.md> --title "Title" --skip-pages "1-4,437-450"

# Query / manage
rag search "query" --top-k 5 --book <source_stem>
rag list
rag delete <source_stem>          # index only; `rag remove` also trashes the file and catalog entry

# Book downloads (resume, retries, validation)
rag download <url> ...             # save into books/, resumes existing .part files
rag download --from-file links.txt --short-names --ingest
rag download --retry-failed        # resume failed/interrupted downloads
rag downloads                      # queue history, failures and partial files
rag agent-search "query"           # needs the Context-1 model server, see rag/AGENT_SEARCH.md

# Serving
rag serve --port 7777
rag mcp                            # MCP stdio server

# Tests (no pytest; run from rag/ so the rag/ dir does not shadow the package)
cd rag && PYTHONPATH=src:tests ../.venv/bin/python -m unittest discover -s tests

# Evaluation (fails if a target book/heading/section is not in the index; --allow-missing-targets scores them as misses)
rag eval rag/evals/sample_eval.json --mode search --show-results
rag eval rag/evals/sample_eval.json --mode compare --compare-to agent-search
MULTI_QUERY_ENABLED=1 rag eval rag/evals/sample_eval.json --mode search

# Docker (the long-running server on :7777 lives here)
cd rag && docker compose up -d --build
```

## Architecture

### `rag/` — Python package (`rag/src/rag/`)

**EPUB ingest** (`rag ingest-epub`, `sync-new-books`, `reingest-epubs`): `epub_ingest.py` → `embeddings.py` → `store.py`
- Reads spine documents, converts HTML to heading-aware markdown, chunks by token budget (`EPUB_CHUNK_MAX_TOKENS`, default 384) and stores chapter/section metadata per chunk
- Documents without `<h1>`–`<h4>` get headings injected from the EPUB navigation TOC (NCX/nav); heading-less files continue the previous spine document's section
- Front/back matter (index, contents, lists of figures, copyright, acknowledgments, …) is dropped by exact heading title or chapter path, see `_BOILERPLATE_TITLES`
- `build_chunk_records()` parses and chunks without embedding, useful for dry-running parser changes before `reingest-epubs`
- Content images (≥64×32 px) are OCR'd with Apple Vision (`image_ocr.py`) and inserted as code blocks marked `*(text recognized from an image)*`. Results are cached by image sha256 in `rag/data/ocr_cache/`. Disable with `EPUB_IMAGE_OCR=0`; on non-macOS it is skipped with a warning
- `resolve_epub_title()` cleans `dc:title` (strips store and release watermarks like `(for <name>)`, `epub`, `MEAP Vnn`, `@Team LiB`) and falls back to the Anna's Archive filename when the metadata title is missing or is an ISBN

**Markdown ingest** (`rag ingest`): `ingest.py` → `preprocess.py` → `chunker.py` → `embeddings.py` → `store.py`
- `preprocess.py` is tuned for Apple Vision OCR output of the Russian Evans DDD book (running headers, OCR fixes, ЧАСТЬ/Глава heading detection). Input comes from `pdf_to_md_vision.py` in the repo root

**PDF ingest** (`rag ingest-pdf`): `docling_ingest.py` — Docling + OcrMac (macOS only) with HybridChunker
- A chunk's section is its innermost real heading. Link labels Docling mistakes for headers (`_ARTIFACT_HEADINGS`, e.g. Pearson's "Click here to view code image") are skipped, and a chunk with only such a label inherits the previous chunk's section, otherwise search's per-section dedupe collapses all of them into one result

**Retrieval:**
- `search.py`: dense vector search + `lexical.py` BM25 fused with RRF, then optional rerank (`rerank.py`, `BAAI/bge-reranker-v2-m3`), section dedupe, and truncation to `top_k` last. If dense retrieval fails it falls back to lexical-only and logs a warning
- `lexical.py`: SQLite FTS5 index next to the collection (`rag/data/chromadb/<collection>.fts.sqlite3`; porter stemming, section weighted 2×, TOC-like chunks demoted). `store.add`/`delete_by_source`/`update_book_metadata` keep it in step, so writes are visible to other processes without a restart; if its row count differs from the collection's it rebuilds itself (~5 s)
- `query_plan.py`: experimental multi-query decomposition, opt-in via `MULTI_QUERY_ENABLED=1`
- `agent_search.py`: multi-hop search driven by the Context-1 model (see `rag/AGENT_SEARCH.md`)
- `eval.py`: relevance harness over JSON datasets

**Shared components:**
- `embeddings.py`: Ollama `/api/embed` client; `embedding_status()` checks the model is served
- `store.py`: ChromaDB wrapper. Read whole-collection data through `iter_chunks()` (paged): an unpaged `col.get()` over ~50k chunks fails with SQLite "too many SQL variables". The collection name is versioned by model and dimension (`books__nomic-embed-text__768d`); switching `EMBEDDING_MODEL` targets a new collection and requires re-ingest. `rag/data/chromadb/manifest.json` records model/dim per collection and rejects mismatches
- `library.py`: structured operations shared by HTTP and MCP surfaces
- `catalog.py` + `bookshelf.py`: `library.toml` (repo root, versioned) lists every book file with title, edition, year, status (`complete` / `early-release` / `meap`), and for PDFs `skip_pages` and `lang`. Ingest commands write it; edition/year/status are copied into chunk metadata and returned by search, `/api/books` and MCP. `bookshelf.py` holds sync, re-ingest, remove and check
- `config.py`: all constants and env overrides

**Downloads:**
- `downloads.py`: resumable HTTP downloader behind `rag download`. Streams into `<name>.part`, resumes with `Range`, retries transient failures with backoff (`Retry-After` aware), validates PDF/EPUB signatures and HTML error pages before the atomic rename, dedupes by URL/name, and persists queue state in `data/downloads/state.json`. File names come from the URL (percent-decoded, UTF-8-truncated to 230 bytes); `--short-names` turns Anna's Archive names into `Title -- Author.ext`

**Serving:**
- `server.py`: FastAPI. `/health` returns 503 `degraded` when Ollama or the embedding model is unavailable. Structured API under `/api/*`, legacy `/search`, `/books`, `/context`, `/section`, `/agent-search`
- `mcp_server.py`: MCP stdio server (`library_status`, `list_books`, `search_passages`, `get_passage`, `expand_passage_context`, `get_section`, plus aliases `resolve_book`, `search_book_docs`). Local mode reads the index directly; remote mode proxies to `RAG_API_URL`
- `cli.py`: Click CLI, a thin shell over the modules above

### Other top-level items
- `pdf_to_md_vision.py <file.pdf> [out.md]`: standalone Apple Vision OCR converter (scanned PDF → markdown with `<!-- Page N -->` markers)
- `google-rag/` (+ `grag` wrapper): separate Google-embedding variant, installed into the same `.venv`, with its own index in `google-rag/data/chromadb`

### Data
- `books/`: source EPUBs and PDFs. `library.toml` is the record of how each one is ingested; a PDF needs an entry (title, `skip_pages` for front matter, index and duplicate code-image pages, `lang`) before `sync-new-books` will take it, and `rag ingest-pdf` with those flags creates the entry. After a model switch or full re-ingest run `rag reingest-epubs` and `rag reingest-pdfs`; `rag check-library` shows what is out of step
- The library is English-only on purpose: `nomic-embed-text` does not match English queries to Russian text (a Russian translation of a passage scores the same cosine as an unrelated passage, ~0.36 vs ~0.82 for the English original), so Russian books are not ingested unless the collection moves to a multilingual model such as `bge-m3`
- `rag/data/chromadb/`: persistent ChromaDB + manifest (gitignored, mounted into the Docker container)
- `rag/data/downloads/state.json`: download queue history for `rag downloads` / `--retry-failed` (gitignored)

## Key Details

- Python ≥3.11, venv at `.venv/`. The venv is built on proto Python 3.13.12 (pinned in `.prototools`); if `.venv/bin/python` is a dangling link, run `proto install python 3.13.12` in this directory
- Docker container `rag-rag-1` serves :7777 with `RERANK_ENABLED=0` and reaches Ollama at `host.docker.internal:11434`. Source is baked into the image, so rebuild (`docker compose up -d --build`) after code changes. Stop it before bulk writes to ChromaDB from the host (shared SQLite); single-book changes are picked up live
- Locally `RERANK_ENABLED` defaults to on; the first query loads the cross-encoder (tens of seconds)
- The `search-book` Claude Code skill at `.claude/skills/search-book/SKILL.md` provides `/search-book` and calls the HTTP API on :7777
- Chunk IDs follow `{source_stem}__{index:04d}`; `source_stem` is the file name, so rename book files with `rag rename`, never by hand
- Eval datasets should target books via `relevant.book_titles` (stable across re-ingest); `source_stems` still works but breaks when files are renamed
