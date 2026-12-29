
from typing import TypedDict, List

from langgraph.graph import StateGraph, START, END

from src.rag.retriever import retrieve_documents
from src.rag.generator import generate_answer


# Step 1: Define the graph state
class RAGState(TypedDict):

    question: str
    context: str
    answer: str
    sources: List[str]


# Step 2: Create retrieval node
def retrieve_node(state: RAGState):

    print("\nRetrieving documents...")

    documents = retrieve_documents(
        question=state["question"],
        k=3
    )

    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    sources = list(set(
        doc.metadata.get("source", "Unknown")
        for doc in documents
    ))

    return {
        "context": context,
        "sources": sources
    }


# Step 3: Create generation node
def generate_node(state: RAGState):

    print("\nGenerating answer...")

    answer = generate_answer(
        question=state["question"],
        context=state["context"]
    )

    return {
        "answer": answer
    }


# Step 4: Build LangGraph workflow
def build_rag_graph():

    workflow = StateGraph(RAGState)

    workflow.add_node(
        "retrieve",
        retrieve_node
    )

    workflow.add_node(
        "generate",
        generate_node
    )

    workflow.add_edge(
        START,
        "retrieve"
    )

    workflow.add_edge(
        "retrieve",
        "generate"
    )

    workflow.add_edge(
        "generate",
        END
    )

    # Compile graph
    app = workflow.compile()

    return app


# Step 5: Create reusable RAG application
rag_app = build_rag_graph()
