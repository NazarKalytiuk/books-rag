# Agent Search (Context-1)

Multi-hop agentic retrieval using [Chroma Context-1](https://huggingface.co/chromadb/context-1) — a 20B MoE model trained specifically as a retrieval sub-agent.

## Setup

```bash
# 1. Install mlx-lm in a separate venv (avoids dependency conflicts with docling)
python3 -m venv ~/.mlx-server
~/.mlx-server/bin/pip install mlx-lm

# 2. Start the model server (11.8GB, runs comfortably on 128GB Apple Silicon)
~/.mlx-server/bin/python -m mlx_lm.server --model foadmk/context-1-MLX-MXFP4 --port 8090
```

Alternative: GGUF version (15.8GB) via llama.cpp — `Ai3-VE/context-1-20b-Q4_K_M-GGUF`.

## Usage

```bash
# CLI
rag agent-search "your complex query" -v          # -v shows reasoning steps
rag agent-search "query" --book some-book          # filter by book

# HTTP API
GET /agent-search?q=your+query&top_k=5&book=...
```

## How It Works

The harness (`rag/src/rag/agent_search.py`) drives Context-1 through a tool-calling loop:

1. Model receives query + tool definitions (TypeScript namespace format)
2. Harness rebuilds each turn from an action log plus the current working set
3. Model reasons on the `analysis` channel, then emits tool calls
4. Harness executes tools against ChromaDB, updates the working set, and repeats
5. Loop ends when the model emits `final` with JSON `selected_ids` or max turns is reached

Available tools:
- `search_corpus(query, top_k)` — semantic search via embeddings + ChromaDB
- `grep_corpus(pattern)` — regex search across all stored documents
- `read_document(doc_id)` — fetch full text of a specific chunk
- `prune_chunks(keep_ids)` — drop irrelevant chunks from working context

## Config

| Env var | Default | Description |
|---|---|---|
| `AGENT_MODEL_URL` | `http://localhost:8090` | Model server URL (OpenAI-compatible completions API) |
| `AGENT_MAX_TURNS` | `10` | Max tool-calling turns per query |

## Comparison: Vector Search vs Agent Search

Benchmarked on 2026-03-28 against 6 ingested books with reranker (`bge-reranker-v2-m3`) enabled for vector search.

### Query 1: "how does bounded context relate to strategic design"

| | Vector Search | Agent Search |
|---|---|---|
| Time | 6.8s | 35.4s |
| Results | 5 | 20 |
| Tool calls | — | 3 (search_corpus) |
| Books hit | 1 | 3 |

Vector search returned results only from "Building Event-Driven Microservices". Agent search additionally found relevant sections in "Software Architecture: The Hard Parts" and "Microservices Patterns", including 12 sections not found by vector search.

### Query 2: "what patterns help when migrating from monolith to microservices and what are the tradeoffs"

| | Vector Search | Agent Search |
|---|---|---|
| Time | 0.8s | 15.3s |
| Results | 5 | 13 |
| Tool calls | — | 3 (search_corpus) |
| Books hit | 2 | 2 |

Agent search surfaced specific pattern sections ("Identify and Size Components Pattern", "Component-Based Decomposition Patterns", "Chapter 5") missed by vector search. The model decomposed the query into sub-queries for "patterns" and "tradeoffs" separately.

### Query 3: "how to maintain data consistency across microservices without two-phase commit"

| | Vector Search | Agent Search |
|---|---|---|
| Time | 0.8s | 33.7s |
| Results | 5 | 22 |
| Tool calls | — | 3+ (search_corpus) |
| Books hit | 3 | 4 |

Agent search found sections from 4 books including "Understanding Distributed Systems" (missed by vector search entirely) and specific sections like "Introduction to two-phase commit" and "Distributed Transactions in Practice" from "Designing Data-Intensive Applications".

### Summary

| | Vector Search (`rag search`) | Agent Search (`rag agent-search`) |
|---|---|---|
| Speed | <1s | 15–35s |
| Results per query | 5 (fixed) | 13–22 (variable) |
| Query decomposition | None | Automatic sub-queries |
| Cross-book coverage | 1–3 books | 3–4 books |
| Best for | Quick lookups, simple queries | Complex multi-concept queries |

Both modes are complementary. Use vector search for fast single-concept lookups, agent search for thorough cross-book research on complex topics.

## Known Limitations

- The official Context-1 agent harness has not been released yet; this is a custom implementation based on the model's chat template
- The model sometimes enters analysis loops instead of making tool calls (mitigated by a 3-turn consecutive analysis guard)
- `grep_corpus` and `read_document` tools are available but the model currently favors `search_corpus`
- Requires a running model server (~12GB memory for MLX MXFP4 version)
- Parallel tool calling and hybrid lexical+dense retrieval are not implemented yet
