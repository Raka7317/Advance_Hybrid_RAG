
from langchain_core.messages import HumanMessage

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

from src.rag.graph import build_rag_graph


def main():

    print("=" * 60)
    print("INTELLIGENT RAG WITH SHORT-TERM AND LONG-TERM MEMORY")
    print("=" * 60)

    user_id = "user_001"

    with (
        SqliteSaver.from_conn_string("checkpoints.sqlite") as checkpointer,
        SqliteStore.from_conn_string("long_term_memory.sqlite") as store
    ):

        checkpointer.setup()
        store.setup()

        rag_app = build_rag_graph(
            checkpointer,
            store
        )

        while True:

            thread_id = input(
                "\nEnter conversation ID: "
            ).strip()

            if not thread_id:
                print("Please enter a conversation ID.")
                continue

            config = {
                "configurable": {
                    "thread_id": thread_id
                }
            }

            question = input(
                "\nEnter your question: "
            ).strip()

            if question.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break

            if not question:
                print("Please enter a valid question.")
                continue

            initial_state = {
                "question": question,
                "messages": [
                    HumanMessage(content=question)
                ]
            }

            try:

                result = rag_app.invoke(
                    initial_state,
                    config=config,
                    context={
                        "user_id": user_id
                    }
                )

                print("\nANSWER:")
                print(result["answer"])

                print("\nSOURCES:")

                for source in result["sources"]:
                    print("-", source)

            except Exception as e:

                print("\nError:", str(e))


if __name__ == "__main__":
    main()
