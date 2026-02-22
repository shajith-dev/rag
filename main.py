import argparse


def main():
    parser = argparse.ArgumentParser(description="RAG with pgvector")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest a web page")
    ingest_parser.add_argument("url", help="URL to ingest")

    ask_parser = subparsers.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("question", help="Question to ask")

    remove_parser = subparsers.add_parser("remove", help="Remove chunks from a specific URL")
    remove_parser.add_argument("url", help="Source URL to remove")

    subparsers.add_parser("clear", help="Clear all ingested documents")

    chat_parser = subparsers.add_parser("chat", help="Interactive chat with memory")
    chat_parser.add_argument("--session", default=None, help="Session ID (default: 'default')")

    args = parser.parse_args()

    if args.command == "ingest":
        from src.ingest import ingest_url

        count = ingest_url(args.url)
        print(f"Ingested {count} chunks from {args.url}")

    elif args.command == "ask":
        from src.rag import ask

        answer = ask(args.question)
        print(answer)

    elif args.command == "remove":
        from sqlalchemy import text, create_engine
        from src.config import DATABASE_URL

        engine = create_engine(DATABASE_URL)
        with engine.connect() as conn:
            result = conn.execute(
                text("DELETE FROM langchain_pg_embedding WHERE cmetadata->>'source' = :url"),
                {"url": args.url},
            )
            conn.commit()
            print(f"Removed {result.rowcount} chunks from {args.url}")

    elif args.command == "clear":
        from src.db import vector_store

        vector_store.delete_collection()
        print("Cleared all documents.")

    elif args.command == "chat":
        from src.config import CHAT_SESSION_ID
        from src.rag import chat

        session_id = args.session or CHAT_SESSION_ID
        print(f"Chat session: {session_id}")
        print("Type 'quit' or 'exit' to end the session.\n")

        while True:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question:
                continue
            if question.lower() in ("quit", "exit"):
                break
            answer = chat(question, session_id=session_id)
            print(f"\nAssistant: {answer}\n")


if __name__ == "__main__":
    main()
