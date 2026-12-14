FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1
ENV RERANK_ENABLED=0

RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

# Server-only deps (no sentence-transformers, no docling, no ebooklib)
# Embeddings are served by Ollama over HTTP
RUN pip install --no-cache-dir \
    "chromadb>=0.5" \
    "requests>=2.31" \
    "click>=8.1" \
    "fastapi>=0.110" \
    "uvicorn>=0.27" \
    "tomli-w>=1.0"

COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 7777

ENTRYPOINT ["rag"]
CMD ["serve", "--host", "0.0.0.0", "--port", "7777"]
