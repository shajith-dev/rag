import uuid

import psycopg
from langchain_postgres import PostgresChatMessageHistory

from src.config import SYNC_DATABASE_URL, CHAT_SESSION_ID

# Persistent connection for chat history (created once, reused)
_conn = None


def _get_connection() -> psycopg.Connection:
    global _conn
    if _conn is None or _conn.closed:
        _conn = psycopg.connect(SYNC_DATABASE_URL)
        # Create the table if it doesn't exist
        PostgresChatMessageHistory.create_tables(_conn, "chat_history")
    return _conn


def _to_uuid(session_id: str) -> str:
    """Convert a human-friendly session name to a deterministic UUID string."""
    try:
        uuid.UUID(session_id)
        return session_id
    except ValueError:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, session_id))


def get_memory(session_id: str = CHAT_SESSION_ID) -> PostgresChatMessageHistory:
    """Return a PostgresChatMessageHistory for the given session."""
    conn = _get_connection()
    return PostgresChatMessageHistory(
        "chat_history",
        _to_uuid(session_id),
        sync_connection=conn,
    )
