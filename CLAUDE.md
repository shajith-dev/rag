# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Start PostgreSQL + pgvector
docker compose up -d

# Install dependencies
pip install -r requirements.txt

# Pull required Ollama models before first use
ollama pull nomic-embed-text
ollama pull llama3

# Ingest a web page
python main.py ingest <url>

# Ask a question against ingested content
python main.py ask "<question>"
```

## Architecture

This is a RAG (Retrieval-Augmented Generation) pipeline using LangChain, Ollama (local LLMs), and pgvector.

**Data flow:** Web page → WebBaseLoader → RecursiveCharacterTextSplitter (1000 chars, 200 overlap) → Ollama embeddings (nomic-embed-text) → pgvector storage → similarity retrieval (top-k=4) → ChatOllama (llama3) → answer.

**Key design decisions:**
- `src/db.py` instantiates a singleton `vector_store` (LangChain `PGVector`) and `embeddings` object at module level — all other modules import from here
- `src/rag.py` builds the chain as a module-level LCEL pipeline: `retriever | format_docs` feeds context into a prompt template alongside the question
- `main.py` uses lazy imports inside each subcommand to avoid loading the full chain when only ingesting
- Database connection uses `psycopg` (v3) via the `postgresql+psycopg://` URL scheme
- Configuration is centralized in `src/config.py` which reads from `.env` via python-dotenv
- Model names are configured in `src/config.py` (`EMBEDDING_MODEL`, `LLM_MODEL`) for easy swapping

## Environment

Requires Ollama running locally (default `http://localhost:11434`). `DATABASE_URL` defaults to `postgresql+psycopg://rag:rag@localhost:5432/rag` (matching docker-compose.yml).
