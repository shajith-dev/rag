from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGVector

from src.config import DATABASE_URL, OLLAMA_BASE_URL, EMBEDDING_MODEL

embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)

vector_store = PGVector(
    embeddings=embeddings,
    collection_name="documents",
    connection=DATABASE_URL,
    use_jsonb=True,
)
