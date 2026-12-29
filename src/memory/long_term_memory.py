from langgraph.store.sqlite import SqliteStore

DATABASE_PATH = "long_term_memory.sqlite"


def save_memory(user_id, memory_id, memory_text):
    """
    Save user information permanently in SQLite.
    """

    namespace = ("users", user_id, "memories")

    with SqliteStore.from_conn_string(DATABASE_PATH) as store:

        store.setup()

        store.put(
            namespace,
            memory_id,
            {
                "text": memory_text
            }
        )

    print("Memory saved successfully!")


def get_memories(user_id):
    """
    Retrieve saved memories for a user.
    """

    namespace = ("users", user_id, "memories")

    with SqliteStore.from_conn_string(DATABASE_PATH) as store:

        store.setup()

        memories = store.search(namespace)

        return [
            memory.value["text"]
            for memory in memories
        ]