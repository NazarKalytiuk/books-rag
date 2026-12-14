# books-rag

Local semantic search over a personal library of software-engineering books.
EPUB and PDF books are split into heading-aware chunks, embedded with an
Ollama model and searched with hybrid dense + BM25 retrieval. Results come
back over a CLI, an HTTP API and an MCP server, so agents such as Claude Code
can cite the books.

Books are not part of this repository. Bring your own files into `books/`.

## Requirements

- macOS for PDF ingest and OCR of images inside EPUBs (Apple Vision). Search,
  EPUB ingest and the Docker server also run on Linux, without OCR.
- Python 3.11 or newer. The repo pins 3.13.12 for [proto](https://moonrepo.dev/proto) in `.prototools`.
- [Ollama](https://ollama.com) with the `nomic-embed-text` embedding model.
- Docker, optional, for the long-running HTTP server.

## Setup

```bash
git clone https://github.com/NazarKalytiuk/books-rag.git
cd books-rag

python3 -m venv .venv            # or: proto install python && proto run python -- -m venv .venv
source .venv/bin/activate
pip install -e rag

ollama pull nomic-embed-text     # without it, search silently falls back to keyword-only
mkdir -p books
```

## Add books

Put `.epub` and `.pdf` files into `books/`, then ingest them.

```bash
# EPUBs: title, chapters and sections come from the file itself
rag sync-new-books

# PDFs: give a title and the pages to leave out (front matter, index)
rag ingest-pdf "books/Some Book.pdf" --title "Some Book" --skip-pages "1-12,400-420" --lang en-US

# Record what the book is: shown next to every search result
rag ingest-epub "books/Other.epub" --edition 2 --year 2025 --status early-release
```

Every ingest records its parameters in [`library.toml`](library.toml). After
that, `rag sync-new-books`, `rag reingest-epubs` and `rag reingest-pdfs`
reproduce the index without retyping titles or page ranges. The `library.toml`
in this repository describes the author's own library. Replace it with
yours, or delete it and let the ingest commands build a new one.

| Command | What it does |
| --- | --- |
| `rag list` | Books in the index, with edition, year and status |
| `rag check-library` | Compare `books/`, the index and `library.toml` |
| `rag refresh-titles` | Apply `library.toml` edits to the index, without re-embedding |
| `rag rename <stem> <new file name>` | Rename a book file, keeping its embeddings |
| `rag remove <stem>` | Delete a book from the index, move the file to the Trash, drop its entry |

`<stem>` is the file name without its extension, as `rag list` shows it.

## Search

```bash
rag search "transactional outbox" --top-k 5
rag search "backpressure" --book "<stem>"
```

### HTTP server

```bash
cd rag && docker compose up -d --build      # or, without Docker: rag serve --port 7777
curl "http://localhost:7777/health"
curl -G "http://localhost:7777/context" --data-urlencode "q=saga orchestration"
```

The container mounts `rag/data` (the index) and reaches Ollama on the host. It
runs with the reranker off. The code is baked into the image, so rebuild after
code changes. Stop the container before a bulk re-ingest from the host. See
[rag/README.md](rag/README.md) for the full API, LAN setup and downloads.

### MCP (Claude Code and other agents)

```bash
claude mcp add books -- "$(pwd)/.venv/bin/rag" mcp
# or, against a running HTTP server:
claude mcp add books -e RAG_API_URL=http://localhost:7777 -- "$(pwd)/.venv/bin/rag" mcp
```

The repo also ships a `/search-book` Claude Code skill
(`.claude/skills/search-book/`) that queries the HTTP server.

## Configuration

Environment variables, defaults in `rag/src/rag/config.py`:

| Variable | Default | |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Changing it targets a new collection and needs a full re-ingest |
| `RERANK_ENABLED` | `1` | Cross-encoder reranking; the first query loads the model |
| `EPUB_IMAGE_OCR` | `1` | OCR text in EPUB images (macOS) |
| `RAG_API_URL` | unset | Makes `rag mcp` proxy to an HTTP server instead of reading the index |
| `CATALOG_PATH` | `library.toml` in the repo root | Library catalog |

## Development

```bash
cd rag && PYTHONPATH=src:tests ../.venv/bin/python -m unittest discover -s tests

# Retrieval quality: hit rate, MRR and coverage on labelled queries
rag eval rag/evals/library_eval.json --mode search
```

Eval datasets point at books by title and heading, so they only pass against a
library that has those books.

## Layout

- `rag/`: the Python package. Ingest, retrieval, server, MCP, evals and tests.
- `library.toml`: the library catalog.
- `pdf_to_md_vision.py`: standalone Apple Vision OCR of scanned PDFs into
  markdown, which `rag ingest` then reads.
- `google-rag/`: a variant that uses Google embeddings, with its own index.
- `READING_PROFILE.md`, `READING_LIST.md`: the author's stack, topics and reading list.
