from src.config import OPENAI_API_KEY

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from src.ingestion.text_splitter import create_chunks


# ChromaDB configuration
VECTORSTORE_PATH = "vectorstore"
COLLECTION_NAME = "rag_documents"


def create_vector_store():

    print("\nStarting embedding generation...")

    # Step 1: Load document chunks
    chunks = create_chunks()

    print(f"\nTotal chunks received: {len(chunks)}")

    # Step 2: Initialize OpenAI embedding model
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    print("\nEmbedding model initialized!")

    # Step 3: Initialize ChromaDB
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=VECTORSTORE_PATH
    )

    # Step 4: Create unique IDs for chunks
    ids = []

    for i, chunk in enumerate(chunks):

        source = chunk.metadata["source"]

        chunk_id = f"{source}_{i}"

        ids.append(chunk_id)

    # Step 5: Store chunks and generate embeddings
    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    print("\nDocuments stored in ChromaDB successfully!")

    # Step 6: Display database information
    total_chunks = vector_store._collection.count()

    print("\nVECTOR DATABASE INFORMATION")
    print("---------------------------")
    print("Collection:", COLLECTION_NAME)
    print("Total stored chunks:", total_chunks)
    print("Database location:", VECTORSTORE_PATH)

    return vector_store


if __name__ == "__main__":

    create_vector_store()
