
from langchain_core.messages import HumanMessage

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

from src.rag.graph import build_rag_graph


def main():

    print("=" * 60)
    print("MEMORY INTEGRATION TEST")
    print("=" * 60)

    user_id = "user_001"

    with (
        SqliteSaver.from_conn_string("checkpoints.sqlite") as checkpointer,
        SqliteStore.from_conn_string("long_term_memory.sqlite") as store
    ):

        checkpointer.setup()
        store.setup()

        rag_app = build_rag_graph(checkpointer, store)

        # Test 1: First conversation
        print("\nTEST 1: First conversation")

        result1 = rag_app.invoke(
            {
                "question": "I am learning Python and building a RAG project.",
                "messages": [
                    HumanMessage(
                        content="I am learning Python and building a RAG project."
                    )
                ]
            },
            config={
                "configurable": {
                    "thread_id": "test_thread_1"
                }
            },
            context={
                "user_id": user_id
            }
        )

        print("\nAnswer:", result1["answer"])

        # Test 2: Different conversation
        print("\nTEST 2: New conversation")

        result2 = rag_app.invoke(
            {
                "question": "What do you remember about my projects?",
                "messages": [
                    HumanMessage(
                        content="What do you remember about my projects?"
                    )
                ]
            },
            config={
                "configurable": {
                    "thread_id": "test_thread_2"
                }
            },
            context={
                "user_id": user_id
            }
        )

        print("\nAnswer:", result2["answer"])

        # Test 3: Verify long-term memories
        print("\nTEST 3: Saved long-term memories")

        memories = store.search(
            ("users", user_id, "memories"),
            limit=100
        )

        for memory in memories:
            print("-", memory.value["text"])


if __name__ == "__main__":
    main()
