
from src.rag.graph import rag_app

print("=" * 60)
print("LANGGRAPH RAG WORKFLOW TEST")
print("=" * 60)

# Get user question
question = input("\nEnter your question: ")

# Initial graph state
initial_state = {
    "question": question,
    "context": "",
    "answer": "",
    "sources": []
}

# Execute LangGraph
result = rag_app.invoke(initial_state)

# Display final answer
print("\n" + "=" * 60)
print("FINAL ANSWER")
print("=" * 60)

print(result["answer"])

# Display sources
print("\n" + "=" * 60)
print("SOURCE DOCUMENTS")
print("=" * 60)

for source in result["sources"]:
    print("-", source)

print("\nLangGraph RAG workflow completed successfully!")
