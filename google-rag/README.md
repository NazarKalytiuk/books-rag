# Google RAG

Separate Google-focused RAG subproject.

This project exists alongside the local-first [`rag/`](../rag) package:

- `rag/`: fully local stack, Ollama embeddings, local ChromaDB
- `google-rag/`: Google services stack, Gemini embeddings now, optional Vertex AI managed retrieval later

The goal is to keep the two paths independent so changes for Google services do not leak into the local project.

## Current scope

- Gemini Embedding 2 (`gemini-embedding-2-preview`) via Google AI Studio API
- Vertex AI Vector Search as the default vector backend
- EPUB ingestion
- Dense + lexical hybrid retrieval

## Planned next step

The code keeps a backend seam so you can still switch to another retrieval stack later:

- Vertex AI RAG Engine
- Local ChromaDB fallback

## Setup

```bash
cd google-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Set at least:

```bash
edit .env and set GOOGLE_API_KEY=your-key
```

## Usage

```bash
google-rag ingest-epub ../books/Understanding\ Distributed\ Systems.epub
google-rag search "how does bounded context relate to strategic design" --top-k 5
google-rag list
google-rag sync-new-books --books-dir ../books
google-rag reingest-epubs --books-dir ../books
```

From the repo root you can use the shortcut launcher:

```bash
./grag list
./grag sync-new-books --books-dir ../books
./grag search "your query" --top-k 5
./grag reingest-epubs --books-dir ../books
```

Create the managed vector backend:

```bash
google-rag vertex create-index --display-name books-google-index
google-rag vertex create-endpoint --display-name books-google-endpoint
google-rag vertex deploy-index
```

Current provisioned Vertex resources in this workspace are already prefilled in `.env`:

```bash
export VERTEX_LOCATION=europe-central2
export VERTEX_INDEX_NAME=projects/831017605048/locations/europe-central2/indexes/3858203894052028416
export VERTEX_INDEX_ENDPOINT_NAME=projects/831017605048/locations/europe-central2/indexEndpoints/3803333865779494912
export VERTEX_DEPLOYED_INDEX_ID=books_google_3072
```

## Notes

- The default embedding dimensionality is `3072` for maximum retrieval quality.
- Query and document inputs are formatted differently for Gemini retrieval embeddings.
- The default vector backend is `vertex_vector_search`.
- Vertex AI Vector Search needs Google Cloud authentication via ADC or a service account, not only a Google AI Studio API key.
- `google-rag` automatically loads `google-rag/.env` on startup when `python-dotenv` is available.
