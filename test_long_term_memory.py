from src.memory.long_term_memory import (
    save_memory,
    get_memories
)


def main():

    print("=" * 50)
    print("PERSISTENT LONG-TERM MEMORY TEST")
    print("=" * 50)

    user_id = "user_001"

    # Save memories
    save_memory(
        user_id,
        "memory_1",
        "I am learning Python."
    )

    save_memory(
        user_id,
        "memory_2",
        "I am building an Intelligent RAG project."
    )

    # Retrieve memories
    print("\nRetrieving memories...")

    memories = get_memories(user_id)

    for memory in memories:
        print("-", memory)


if __name__ == "__main__":
    main()