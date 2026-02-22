from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_community.document_compressors import FlashrankRerank
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from sqlalchemy import create_engine, text

from src.config import (
    DATABASE_URL,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    RERANK_TOP_N,
    RETRIEVER_K,
)
from src.db import vector_store


def _load_documents_from_db() -> list[Document]:
    """Load all documents from the langchain_pg_embedding table for BM25."""
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT document, cmetadata FROM langchain_pg_embedding")
        ).fetchall()
    return [
        Document(page_content=row[0], metadata=row[1] if row[1] else {})
        for row in rows
        if row[0]
    ]


def build_retriever():
    """Build the enhanced retrieval pipeline: MultiQuery → Ensemble(vector+BM25) → Rerank."""
    # Base vector retriever
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": RETRIEVER_K})

    # BM25 keyword retriever (in-memory, loaded from DB)
    docs = _load_documents_from_db()
    if not docs:
        # No documents ingested yet — fall back to plain vector retriever
        return vector_retriever
    bm25_retriever = BM25Retriever.from_documents(docs, k=RETRIEVER_K)

    # Ensemble: combine vector + BM25 via Reciprocal Rank Fusion
    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5],
    )

    # Multi-query: LLM generates query variants for better recall
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL)
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=ensemble_retriever,
        llm=llm,
    )

    # Re-rank with cross-encoder
    reranker = FlashrankRerank(top_n=RERANK_TOP_N)
    retriever = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=multi_query_retriever,
    )

    return retriever


retriever = build_retriever()
