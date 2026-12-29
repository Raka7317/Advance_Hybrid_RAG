
from src.config import OPENAI_API_KEY

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


# ChromaDB configuration
VECTORSTORE_PATH = "vectorstore"
COLLECTION_NAME = "rag_documents"


def get_vector_store():

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=OPENAI_API_KEY
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=VECTORSTORE_PATH
    )

    return vector_store


def retrieve_documents(question, k=3):

    vector_store = get_vector_store()

    results = vector_store.similarity_search(
        query=question,
        k=k
    )

    return results
