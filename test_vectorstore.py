
from src.ingestion.embedding_store import create_vector_store


print("=" * 50)
print("CHROMADB STORAGE TEST")
print("=" * 50)


# Create vector database
vector_store = create_vector_store()


# Check stored records
total_chunks = vector_store._collection.count()


print("\nVerification Results")
print("--------------------")

print("Database connection: Successful")
print("Stored chunks:", total_chunks)


# Retrieve a few stored records
results = vector_store.get(limit=3)

print("\nStored document examples:")

for i, content in enumerate(results["documents"]):

    print(f"\nRecord {i + 1}")

    print("Content:", content[:200])

    print("Metadata:", results["metadatas"][i])


print("\nVector database test completed!")
