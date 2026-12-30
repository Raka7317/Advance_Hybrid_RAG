
from src.rag.retriever import retrieve_documents
from src.rag.grader import grade_and_separate_documents
from src.rag.router import route_documents
from src.rag.web_search import search_web
from src.rag.query_rewriter import rewrite_query


def test_corrective_rag(question):

    print("\n======================================")
    print("CORRECTIVE RAG TEST")
    print("======================================")

    # STEP 1: Retrieve documents
    documents = retrieve_documents(
        question=question,
        k=3
    )

    print("\nRetrieved documents:", len(documents))

    # STEP 2: Grade documents
    relevant_documents, irrelevant_documents = (
        grade_and_separate_documents(
            question=question,
            documents=documents
        )
    )

    # STEP 3: Select route
    route = route_documents(
        relevant_documents=relevant_documents,
        irrelevant_documents=irrelevant_documents
    )

    print("\nSelected Route:", route)

    # STEP 4: Execute selected route

    if route == "correct":

        print("\nUsing ChromaDB documents only.")

        context = "\n\n".join(
            doc.page_content
            for doc in relevant_documents
        )

        sources = list(dict.fromkeys(
            doc.metadata.get("source", "Unknown")
            for doc in relevant_documents
        ))

    elif route == "ambiguous":

        print("\nUsing relevant documents + internet.")

        local_context = "\n\n".join(
            doc.page_content
            for doc in relevant_documents
        )

        search_query = rewrite_query(question)

        web_result = search_web(search_query)

        context = f"""
LOCAL DOCUMENTS:
{local_context}

INTERNET INFORMATION:
{web_result["web_context"]}
"""

        sources = [
            doc.metadata.get("source", "Unknown")
            for doc in relevant_documents
        ]

        sources.extend(
            source["url"]
            for source in web_result["web_sources"]
        )

    else:

        print("\nUsing internet information only.")

        search_query = rewrite_query(question)

        web_result = search_web(search_query)

        context = web_result["web_context"]

        sources = [
            source["url"]
            for source in web_result["web_sources"]
        ]

    # STEP 5: Display selected context
    print("\n======================================")
    print("FINAL CONTEXT")
    print("======================================")

    print(context[:2000])

    print("\n======================================")
    print("FINAL SOURCES")
    print("======================================")

    for source in sources:
        print(source)

    print("\n======================================")
    print("TEST COMPLETED")
    print("======================================")


if __name__ == "__main__":

    question = input("\nEnter your question: ")

    test_corrective_rag(question)
