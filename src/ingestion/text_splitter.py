
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.document_loader import load_vtt_documents


# Chunk configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def split_documents(documents):

    # Initialize text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )

    # Split documents into chunks
    chunks = text_splitter.split_documents(documents)

    print("\nDocument chunking completed!")

    print("Original documents:", len(documents))
    print("Total chunks:", len(chunks))

    return chunks


def create_chunks():

    # Step 1: Load original documents
    documents = load_vtt_documents()

    # Step 2: Split documents
    chunks = split_documents(documents)

    return chunks
