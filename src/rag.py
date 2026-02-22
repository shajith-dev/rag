from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

from src.config import OLLAMA_BASE_URL, LLM_MODEL, CHAT_SESSION_ID
from src.retriever import retriever

SYSTEM_PROMPT = (
    "Answer the user's question using only the provided context. "
    "If you're not sure or the context doesn't contain the answer, say so.\n\n"
    "Context:\n{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])

llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


def ask(question: str) -> str:
    """Run the RAG chain and return the answer (stateless)."""
    return rag_chain.invoke(question)


# --- History-aware chain for chat mode ---

_contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history and the latest user question, "
     "reformulate the question so it can be understood without the chat history. "
     "Do NOT answer the question — just reformulate it if needed, "
     "or return it as-is if it already stands alone."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

_history_aware_retriever = create_history_aware_retriever(
    llm, retriever, _contextualize_q_prompt,
)

_qa_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

_qa_chain = create_stuff_documents_chain(llm, _qa_prompt)
_rag_with_history = create_retrieval_chain(_history_aware_retriever, _qa_chain)


def chat(question: str, session_id: str = CHAT_SESSION_ID) -> str:
    """Run the history-aware RAG chain, persisting messages to PostgreSQL."""
    from src.memory import get_memory

    history = get_memory(session_id)
    past_messages = history.get_messages()

    result = _rag_with_history.invoke({
        "input": question,
        "chat_history": past_messages,
    })

    answer = result["answer"]

    history.add_user_message(question)
    history.add_ai_message(answer)

    return answer
