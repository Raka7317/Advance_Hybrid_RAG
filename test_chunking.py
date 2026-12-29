
from src.ingestion.text_splitter import create_chunks


# Generate document chunks
chunks = create_chunks()


print("\n" + "=" * 60)
print("CHUNKING TEST RESULTS")
print("=" * 60)


# Display first five chunks
for i, chunk in enumerate(chunks[:5]):

    print(f"\nCHUNK {i + 1}")

    print("Source:", chunk.metadata["source"])

    print("Chunk length:", len(chunk.page_content))

    print("Content:")
    print(chunk.page_content)

    print("-" * 60)


print("\nTotal chunks generated:", len(chunks))
