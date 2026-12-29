
from src.rag.graph import rag_app


def main():

    print("=" * 60)
    print("INTELLIGENT RAG APPLICATION")
    print("=" * 60)

    print("\nWelcome to the RAG Question Answering System!")
    print("Ask questions about your uploaded VTT transcripts.")
    print("Type 'exit' to stop the application.")

    while True:

        question = input("\nEnter your question: ").strip()

        # Exit application
        if question.lower() in ["exit", "quit"]:
            print("\nThank you for using Intelligent RAG!")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        try:

            # Initial state
            initial_state = {
                "question": question,
                "context": "",
                "answer": "",
                "sources": []
            }

            print("\nProcessing your question...")

            # Execute LangGraph
            result = rag_app.invoke(initial_state)

            # Display answer
            print("\n" + "=" * 60)
            print("ANSWER")
            print("=" * 60)

            print(result["answer"])

            # Display sources
            print("\n" + "=" * 60)
            print("SOURCE DOCUMENTS")
            print("=" * 60)

            for source in result["sources"]:
                print("-", source)

        except Exception as e:

            print("\nSomething went wrong!")
            print("Error:", str(e))


if __name__ == "__main__":
    main()
