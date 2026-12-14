---
name: search-book
description: >
  Search ingested books in the RAG knowledge base for relevant passages.
  Use when looking for definitions, concepts, patterns, architecture guidance,
  or any topic covered in the books. ALWAYS use this when the user asks about
  software design, architecture, refactoring, data systems, or coding practices.
argument-hint: <search query in English>
allowed-tools: Bash(curl:*)
---

# Book Search (book7)

Search the local book knowledge base and present results to the user.

## Available books

!`curl -s http://localhost:7777/books | python3 -m json.tool`

## Search results

!`curl -sG --data-urlencode "q=$ARGUMENTS" --data-urlencode "top_k=5" http://localhost:7777/context`

## Query language

The books are in English and the embedding model (`nomic-embed-text`) is English-only:
queries in Ukrainian or Russian return unrelated passages. If the query above is not in
English, ignore those results and search again with an English rephrasing:

```bash
curl -sG --data-urlencode "q=<english query>" --data-urlencode "top_k=5" http://localhost:7777/context
```

Add `--data-urlencode "book=<source_stem>"` to restrict the search to one book.

## Drill down into a section

If a result looks relevant but you need more context, fetch the full section using the
`book` and `section` values from the `Full section:` hint of that result:

```bash
curl -sG --data-urlencode "book=<source_stem>" --data-urlencode "section=<section name>" http://localhost:7777/section
```

Always pass parameters with `--data-urlencode`: book stems and section names contain
spaces and punctuation that break a hand-built URL.

## Instructions

1. Present the most relevant passages that answer the user's question
2. Synthesize findings across multiple results into actionable guidance
3. If a result snippet looks relevant but incomplete, use the /section endpoint to fetch the full section text
4. If results seem insufficient, run another search with refined English terms
5. A `Source:` line may carry the edition in parentheses. If it says `early-release` or `meap`,
   the passage comes from an unfinished pre-release edition: say so when you cite it
