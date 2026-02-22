import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql+psycopg://rag:rag@localhost:5432/rag")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "gemma3"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

RETRIEVER_K = 8
RERANK_TOP_N = 4

CHAT_SESSION_ID = "default"

# Sync connection string for PostgresChatMessageHistory (needs psycopg:// scheme, not +psycopg)
_db_url = DATABASE_URL.replace("postgresql+psycopg://", "postgresql://")
SYNC_DATABASE_URL = _db_url
