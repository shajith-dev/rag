# RAG Pipeline with LangChain, Ollama & pgvector

A local Retrieval-Augmented Generation (RAG) system that ingests web pages, stores embeddings in PostgreSQL (pgvector), and answers questions using a local LLM via Ollama. Includes an interactive chat mode with persistent conversation memory.

## Features

- **Web page ingestion** — scrape any URL, chunk the content, and store embeddings in pgvector
- **Advanced retrieval** — multi-query expansion, hybrid search (vector + BM25 via Reciprocal Rank Fusion), and cross-encoder reranking (FlashRank)
- **Stateless Q&A** — one-shot `ask` command for quick questions
- **Interactive chat with memory** — REPL-based `chat` mode that maintains conversation history across turns and sessions (stored in PostgreSQL)
- **Fully local** — all models run on your machine via Ollama; no API keys needed

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) (for PostgreSQL + pgvector)
- [Ollama](https://ollama.ai/) running locally
- Python 3.9+

## Setup

### 1. Start PostgreSQL with pgvector

```bash
docker compose up -d
```

This launches a PostgreSQL 17 instance with the pgvector extension on port 5432 (user/password/db: `rag`).

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Pull Ollama models

```bash
ollama pull nomic-embed-text   # embeddings
ollama pull gemma3             # LLM (chat/generation)
```

### 4. Configure environment (optional)

Copy the example env file and edit as needed:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg://rag:rag@localhost:5432/rag` | PostgreSQL connection string |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |

## Usage

### Ingest a web page

```bash
python main.py ingest <url>
```

Scrapes the URL, splits the content into chunks (500 chars, 100 overlap), generates embeddings with `nomic-embed-text`, and stores them in pgvector.

```bash
python main.py ingest https://en.wikipedia.org/wiki/Kamal_Haasan
# Ingested 142 chunks from https://en.wikipedia.org/wiki/Kamal_Haasan
```

### Ask a one-off question

```bash
python main.py ask "Who is Kamal Haasan?"
```

Runs the full retrieval pipeline (multi-query + hybrid search + reranking) and returns an answer. Each call is stateless — no conversation history is maintained.

### Interactive chat (with memory)

```bash
python main.py chat
```

Starts a REPL where you can ask follow-up questions. Conversation history is persisted to PostgreSQL, so context survives across sessions.

```
Chat session: default
Type 'quit' or 'exit' to end the session.

You: Who is Kamal Haasan?
Assistant: Kamal Haasan is an Indian filmmaker and actor...

You: What movies has he acted in?
Assistant: The text mentions Hey Ram, Virumaandi, Vikram...

You: Tell me more about the first one
Assistant: Hey Ram is a 2000 bilingual film written by Kamal Haasan...
```

Use `--session` to maintain separate conversation threads:

```bash
python main.py chat --session research-topic-1
python main.py chat --session research-topic-2
```

### Manage ingested documents

```bash
# Remove chunks from a specific URL
python main.py remove <url>

# Clear all ingested documents
python main.py clear
```

## Architecture

```
                         ┌──────────────────────┐
                         │     Web Page (URL)    │
                         └──────────┬───────────┘
                                    │ ingest
                                    ▼
                         ┌──────────────────────┐
                         │   WebBaseLoader       │
                         │   + TextSplitter      │
                         │   (500 chars/100 ovlp)│
                         └──────────┬───────────┘
                                    │
                                    ▼
                    ┌───────────────────────────────┐
                    │   Ollama Embeddings            │
                    │   (nomic-embed-text)           │
                    └───────────────┬───────────────┘
                                    │
                                    ▼
                    ┌───────────────────────────────┐
                    │   pgvector (PostgreSQL)        │
                    │   langchain_pg_embedding table │
                    └───────────────┬───────────────┘
                                    │ query
                                    ▼
        ┌───────────────────────────────────────────────────┐
        │              Retrieval Pipeline                    │
        │                                                   │
        │  1. Multi-Query Expansion (LLM generates variants)│
        │  2. Hybrid Search:                                │
        │     - Vector similarity (pgvector)                │
        │     - BM25 keyword search (in-memory)             │
        │     - Reciprocal Rank Fusion (50/50 blend)        │
        │  3. Cross-Encoder Reranking (FlashRank, top 4)    │
        └───────────────────────┬───────────────────────────┘
                                │
                                ▼
                    ┌───────────────────────────────┐
                    │   ChatOllama (gemma3)          │
                    │   + Retrieved context          │
                    │   + Chat history (chat mode)   │
                    └───────────────────────────────┘
```

### Chat Memory

In chat mode, a history-aware retriever reformulates follow-up questions using conversation history before retrieval. For example, "Tell me more about that" becomes "Tell me more about Kamal Haasan's role in Hey Ram" before searching the vector store. Messages are stored in a `chat_history` table in PostgreSQL, keyed by session ID.

## Project Structure

```
├── main.py              # CLI entry point (ingest, ask, chat, remove, clear)
├── src/
│   ├── config.py        # Configuration (env vars, model names, chunking params)
│   ├── db.py            # Singleton pgvector store + embeddings
│   ├── ingest.py        # Web scraping + chunking + embedding pipeline
│   ├── retriever.py     # Multi-query + hybrid (vector+BM25) + rerank pipeline
│   ├── rag.py           # RAG chains (stateless ask + history-aware chat)
│   └── memory.py        # PostgreSQL-backed chat message history
├── docker-compose.yml   # PostgreSQL + pgvector container
├── requirements.txt     # Python dependencies
├── .env.example         # Example environment variables
└── CLAUDE.md            # Claude Code project instructions
```

## Configuration

Model and retrieval parameters are set in `src/config.py`:

| Parameter | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `nomic-embed-text` | Ollama model for embeddings |
| `LLM_MODEL` | `gemma3` | Ollama model for generation |
| `CHUNK_SIZE` | `500` | Text splitter chunk size (characters) |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks |
| `RETRIEVER_K` | `8` | Number of documents retrieved before reranking |
| `RERANK_TOP_N` | `4` | Number of documents kept after reranking |
| `CHAT_SESSION_ID` | `default` | Default chat session identifier |

To swap models, edit the values in `src/config.py` or pull a different Ollama model and update the variable.
