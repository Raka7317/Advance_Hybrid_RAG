
from src.rag.retriever import retrieve_documents
from src.rag.generator import generate_answer

print("=" * 60)
print("RAG ANSWER GENERATION TEST")
print("=" * 60)

# Get question
question = input("\nEnter your question: ")

# Step 1: Retrieve relevant documents
print("\nRetrieving relevant documents...")

documents = retrieve_documents(
    question=question,
    k=3
)

# Step 2: Combine retrieved chunks into context
context = "\n\n".join(
    doc.page_content for doc in documents
)

# Step 3: Generate answer
print("\nGenerating answer using GPT-4o-mini...")

answer = generate_answer(
    question=question,
    context=context
)

# Step 4: Display results
print("\n" + "=" * 60)
print("FINAL ANSWER")
print("=" * 60)

print(answer)

print("\n" + "=" * 60)
print("SOURCE DOCUMENTS")
print("=" * 60)

for doc in documents:
    print("-", doc.metadata.get("source", "Unknown"))

print("\nRAG generation completed successfully!")
