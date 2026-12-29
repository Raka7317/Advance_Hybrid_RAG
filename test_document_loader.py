
from src.ingestion.document_loader import load_vtt_documents


# Load all VTT documents
documents = load_vtt_documents()


print("\n" + "=" * 50)
print("DOCUMENT LOADING TEST")
print("=" * 50)

# Display information about each document
for i, doc in enumerate(documents):

    print(f"\nDocument {i + 1}")

    print("Source:", doc.metadata["source"])

    print("Content length:", len(doc.page_content))

    print("Content preview:")
    print(doc.page_content[:300])

    print("-" * 50)


print("\nAll documents loaded successfully!")
