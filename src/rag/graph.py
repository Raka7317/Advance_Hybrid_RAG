
from typing import TypedDict, List, Annotated

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime

from langchain_core.messages import AnyMessage, AIMessage

from src.rag.retriever import retrieve_documents
from src.rag.generator import generate_answer


# Runtime context
class Context(TypedDict):
    user_id: str


# Graph state
class RAGState(TypedDict):
    question: str
    context: str
    answer: str
    sources: List[str]
    long_term_memories: str
    messages: Annotated[List[AnyMessage], add_messages]


# Node 1: Retrieve documents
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


# Node 2: Retrieve long-term memories
def memory_node(state: RAGState, runtime: Runtime[Context]):

    print("\nRetrieving long-term memories...")

    user_id = runtime.context["user_id"]

    namespace = ("users", user_id, "memories")

    memories = runtime.store.search(
        namespace,
        query=state["question"],
        limit=5
    )

    memory_text = "\n".join(
        item.value["text"]
        for item in memories
    )

    return {
        "long_term_memories": memory_text
    }


# Node 3: Generate answer
def generate_node(state: RAGState):

    print("\nGenerating answer...")

    previous_messages = state.get("messages", [])[:-1]

    chat_history = "\n".join(
        f"{message.type}: {message.content}"
        for message in previous_messages
    )

    combined_context = f"""
Retrieved Documents:
{state["context"]}

User Long-Term Memories:
{state.get("long_term_memories", "")}
"""

    answer = generate_answer(
        question=state["question"],
        context=combined_context,
        chat_history=chat_history
    )

    return {
        "answer": answer,
        "messages": [
            AIMessage(content=answer)
        ]
    }


# Build graph
def build_rag_graph(checkpointer, store):

    workflow = StateGraph(
        RAGState,
        context_schema=Context
    )

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("memory", memory_node)
    workflow.add_node("generate", generate_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "memory")
    workflow.add_edge("memory", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile(
        checkpointer=checkpointer,
        store=store
    )
