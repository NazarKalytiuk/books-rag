# Book RAG

Local-first book retrieval service with two integration surfaces:

- HTTP API for LAN and remote access
- MCP stdio adapter for agent clients

## Recommended deployment

For multi-machine use, run the HTTP API on one machine with the index mounted on disk.
Then run the MCP adapter locally on each client machine and point it at that HTTP API with `RAG_API_URL`.

That gives you:

- one persistent Docker service with the book index
- lightweight client-side MCP processes
- the option to expose the HTTP API later via your domain/reverse proxy

## Docker: server mode

Build and start the API service:

```bash
cd rag
docker compose up -d --build
```

This starts the API on port `7777` and stores Chroma data in `rag/data`.

Check status:

```bash
curl http://localhost:7777/health
curl http://localhost:7777/api/status
```

If you want other machines on your LAN to use it, expose port `7777` on the host machine and use that machine's LAN IP or DNS name.

## Docker: MCP adapter mode

If the same machine has direct access to the index volume, you can run MCP in local mode:

```bash
docker run -i --rm \
  -v "$(pwd)/data:/app/data" \
  book-rag:local \
  mcp
```

If the index lives on another machine, run MCP in remote mode:

```bash
docker run -i --rm \
  -e RAG_API_URL=http://192.168.1.10:7777 \
  book-rag:local \
  mcp
```

Replace `192.168.1.10` with your LAN IP or domain.

## Structured API endpoints

- `GET /api/status`
- `GET /api/books?query=...`
- `GET /api/passages/search?q=...&top_k=5&book=...&include_text=false`
- `GET /api/passages/{doc_id}`
- `GET /api/passages/{doc_id}/context?before=1&after=1`
- `GET /api/sections?book=...&section=...`

Legacy endpoints remain available:

- `GET /books`
- `GET /search`
- `GET /context`
- `GET /section`

## Downloading books

`rag download` queues HTTP(S) links straight into `books/`. Downloads resume
from `.part` files with Range requests, retry transient errors (including
`Retry-After`) and reject HTML error pages or files with the wrong signature.

```bash
rag download "https://example.com/Some%20Book.pdf"
rag download --from-file links.txt --short-names --ingest
rag download --retry-failed
rag downloads
```

A queue file contains one URL per line; `Name.epub | URL` overrides the file
name, and `#` starts a comment. `--short-names` rewrites Anna's Archive names
to `Title -- Author.ext`. `--jobs` controls parallelism, and per-file progress
is shown when `--jobs 1` runs in a terminal. History lives in
`data/downloads/state.json`; `rag downloads` lists failures and partial files.

## CLI sync

Run from the repository root. `library.toml` records how each book is ingested
(see the root README), so new books and full refreshes need no extra flags:

```bash
rag sync-new-books                  # EPUBs, and PDFs that have a library.toml entry
rag reingest-epubs                  # delete + re-ingest every EPUB
rag reingest-pdfs                   # delete + re-ingest every PDF in library.toml
rag refresh-titles                  # apply library.toml edits, no re-embedding
rag check-library                   # books/ vs index vs library.toml
```

`/health` returns `503` with `"status": "degraded"` when Ollama is down or the embedding model is not pulled; search keeps answering lexically in that state.

## MCP tools

- `library_status`
- `list_books`
- `search_passages`
- `get_passage`
- `expand_passage_context`
- `get_section`

Backward-compatible aliases are also kept:

- `resolve_book`
- `search_book_docs`

## External exposure

For LAN-only use, binding port `7777` is enough.

If you later expose this on a public IP or domain, put it behind authentication and a reverse proxy first. Right now the service is optimized for trusted-network use, not internet-facing multi-tenant use.
