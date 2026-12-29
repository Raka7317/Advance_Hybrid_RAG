
from src.rag.retriever import retrieve_documents

print("=" * 60)
print("DOCUMENT RETRIEVAL TEST")
print("=" * 60)

# Get question from user
question = input("\nEnter your question: ")

# Retrieve top 3 documents
results = retrieve_documents(
    question=question,
    k=3
)

print("\nRetrieved Documents")
print("=" * 60)

for i, doc in enumerate(results, start=1):

    print(f"\nRESULT {i}")

    print("Source:", doc.metadata.get("source", "Unknown"))

    print("\nContent:")
    print(doc.page_content)

    print("\n" + "-" * 60)

print("\nRetrieval completed successfully!")
