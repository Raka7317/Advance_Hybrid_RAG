
from typing import TypedDict, List, Annotated
from uuid import uuid4

from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from langgraph.config import get_stream_writer

from langchain_core.messages import AnyMessage, AIMessage
from langchain_openai import ChatOpenAI

# Corrective RAG components
from src.rag.retriever import retrieve_documents
from src.rag.grader import grade_and_separate_documents
from src.rag.router import route_documents
from src.rag.web_search import search_web
from src.rag.query_rewriter import rewrite_query

# Self-RAG component
from src.rag.self_rag_graph import build_self_rag_graph


# ==========================================
# 1. INITIALIZE LLM
# ==========================================

memory_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# Build Self-RAG workflow once
self_rag_workflow = build_self_rag_graph()


# ==========================================
# 2. MEMORY EXTRACTION STRUCTURE
# ==========================================

class MemoryExtraction(BaseModel):

    memories: List[str] = Field(
        description="Useful, non-sensitive facts to remember"
    )


# ==========================================
# 3. RUNTIME CONTEXT
# ==========================================

class Context(TypedDict):
    user_id: str


# ==========================================
# 4. MAIN GRAPH STATE
# ==========================================

class RAGState(TypedDict):

    question: str
    context: str
    answer: str
    sources: List[str]

    long_term_memories: str

    messages: Annotated[List[AnyMessage], add_messages]

    relevant_documents: List
    irrelevant_documents: List
    _retrieved_documents: List

    route: str

    web_context: str
    web_sources: List

    # Self-RAG fields
    accepted: bool
    feedback: str
    revision_count: int
    final_status: str


# ==========================================
# NODE 1: RETRIEVE DOCUMENTS
# ==========================================

def retrieve_node(state: RAGState):

    print("\nRetrieving documents from ChromaDB...")

    documents = retrieve_documents(
        question=state["question"],
        k=3
    )

    print("Retrieved Documents:", len(documents))

    return {
        "_retrieved_documents": documents,
        "relevant_documents": [],
        "irrelevant_documents": [],
        "context": "",
        "sources": [],
        "web_context": "",
        "web_sources": []
    }


# ==========================================
# NODE 2: GRADE DOCUMENTS
# ==========================================

def grade_node(state: RAGState):

    print("\nGrading retrieved documents...")

    documents = state.get("_retrieved_documents", [])

    relevant_documents, irrelevant_documents = (
        grade_and_separate_documents(
            question=state["question"],
            documents=documents
        )
    )

    return {
        "relevant_documents": relevant_documents,
        "irrelevant_documents": irrelevant_documents
    }


# ==========================================
# NODE 3: RETRIEVE LONG-TERM MEMORY
# ==========================================

def memory_node(state: RAGState, runtime: Runtime[Context]):

    print("\nRetrieving long-term memories...")

    user_id = runtime.context["user_id"]

    namespace = ("users", user_id, "memories")

    memories = runtime.store.search(
        namespace,
        limit=5
    )

    memory_text = "\n".join(
        item.value["text"]
        for item in memories
    )

    return {
        "long_term_memories": memory_text
    }


# ==========================================
# NODE 4: CORRECTIVE RAG ROUTING
# ==========================================

def routing_node(state: RAGState):

    print("\nSelecting Corrective RAG route...")

    route = route_documents(
        relevant_documents=state["relevant_documents"],
        irrelevant_documents=state["irrelevant_documents"]
    )

    return {
        "route": route
    }


def decide_route(state: RAGState):

    return state["route"]


# ==========================================
# NODE 5A: CORRECT ROUTE
# ==========================================

def correct_node(state: RAGState):

    print("\nCORRECT ROUTE SELECTED")
    print("Using ChromaDB documents only.")

    documents = state["relevant_documents"]

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    sources = list(dict.fromkeys(
        document.metadata.get("source", "Unknown")
        for document in documents
    ))

    return {
        "context": context,
        "sources": sources
    }


# ==========================================
# NODE 5B: AMBIGUOUS ROUTE
# ==========================================

def ambiguous_node(state: RAGState):

    print("\nAMBIGUOUS ROUTE SELECTED")

    documents = state["relevant_documents"]

    local_context = "\n\n".join(
        document.page_content
        for document in documents
    )

    local_sources = list(dict.fromkeys(
        document.metadata.get("source", "Unknown")
        for document in documents
    ))

    search_query = rewrite_query(state["question"])

    web_result = search_web(search_query)

    web_context = web_result["web_context"]

    web_sources = web_result["web_sources"]

    web_source_names = [
        f"Web: {source['title']} - {source['url']}"
        for source in web_sources
    ]

    combined_context = f"""
LOCAL DOCUMENTS:
{local_context}

ADDITIONAL INTERNET INFORMATION:
{web_context}
"""

    return {
        "context": combined_context,
        "sources": local_sources + web_source_names,
        "web_context": web_context,
        "web_sources": web_sources
    }


# ==========================================
# NODE 5C: INCORRECT ROUTE
# ==========================================

def incorrect_node(state: RAGState):

    print("\nINCORRECT ROUTE SELECTED")

    search_query = rewrite_query(state["question"])

    web_result = search_web(search_query)

    web_context = web_result["web_context"]

    web_sources = web_result["web_sources"]

    web_source_names = [
        f"Web: {source['title']} - {source['url']}"
        for source in web_sources
    ]

    return {
        "context": web_context,
        "sources": web_source_names,
        "web_context": web_context,
        "web_sources": web_sources
    }


# ==========================================
# NODE 6: GENERATE INITIAL ANSWER
# ==========================================

def generate_node(state: RAGState):

    print("\nGenerating initial answer...")

    previous_messages = state.get("messages", [])[:-1]

    chat_history = "\n".join(
        f"{message.type}: {message.content}"
        for message in previous_messages
    )

    prompt = f"""
You are a helpful AI assistant using Corrective RAG.

Answer the user's question using the retrieved context.

RULES:

1. Use the provided context as evidence.
2. Do not invent facts or sources.
3. Explain when information is insufficient.
4. Distinguish local and internet information when relevant.
5. Use conversation history to understand the question.
6. Do not reveal private memories unnecessarily.

Conversation History:
{chat_history}

Retrieved Context:
{state.get("context", "")}

Long-Term Memories:
{state.get("long_term_memories", "")}

Current Question:
{state["question"]}

Answer:
"""

    response = memory_llm.invoke(prompt)

    answer = response.content.strip()

    print("\nInitial answer generated.")

    return {
        "answer": answer,
        "accepted": False,
        "feedback": "",
        "revision_count": 0,
        "final_status": ""
    }


# ==========================================
# NODE 7: SELF-RAG EVALUATION AND REVISION
# ==========================================

def self_rag_node(state: RAGState):

    print("\nStarting Self-RAG evaluation...")

    result = self_rag_workflow.invoke({

        "question": state["question"],

        "context": state["context"],

        "answer": state["answer"],

        "feedback": "",

        "accepted": False,

        "revision_count": 0,

        "max_revisions": 2,

        "evidence_sufficient": False,

        "web_context": "",

        "web_sources": [],

        "final_status": ""
    })

    # Preserve additional internet sources
    updated_sources = list(state.get("sources", []))

    additional_sources = [
        f"Web: {source['title']} - {source['url']}"
        for source in result.get("web_sources", [])
    ]

    updated_sources = list(dict.fromkeys(
        updated_sources + additional_sources
    ))

    return {
        "answer": result["answer"],
        "context": result.get("context", state["context"]),
        "accepted": result["accepted"],
        "feedback": result["feedback"],
        "revision_count": result["revision_count"],
        "final_status": result["final_status"],
        "sources": updated_sources
    }


# ==========================================
# NODE 8: STREAM FINAL ANSWER
# ==========================================

def stream_final_node(state: RAGState):

    print("\nStreaming validated final answer...")

    answer = state["answer"]

    writer = get_stream_writer()

    # Stream the already validated answer in chunks.
    # Do not generate a second answer here.
    for index in range(0, len(answer), 20):

        writer({
            "token": answer[index:index + 20]
        })

    return {
        "messages": [
            AIMessage(content=answer)
        ]
    }


# ==========================================
# NODE 9: SAVE LONG-TERM MEMORY
# ==========================================

def save_memory_node(state: RAGState, runtime: Runtime[Context]):

    print("\nExtracting and updating memories...")

    user_id = runtime.context["user_id"]

    namespace = ("users", user_id, "memories")

    existing_memories = runtime.store.search(
        namespace,
        limit=100
    )

    existing_text = "\n".join(
        f"ID: {item.key} | Memory: {item.value['text']}"
        for item in existing_memories
    )

    prompt = f"""
You are a long-term memory manager.

Analyze the user's latest conversation.

Tasks:
1. Identify useful, non-sensitive facts about the user.
2. Avoid duplicate memories.
3. Do not save passwords, API keys, health information,
   financial information, or highly sensitive details.

Existing memories:
{existing_text}

Latest user message:
{state["question"]}

Assistant response:
{state["answer"]}
"""

    extraction = memory_llm.with_structured_output(
        MemoryExtraction
    ).invoke(prompt)

    existing_texts = [
        item.value["text"]
        for item in existing_memories
    ]

    for memory in extraction.memories:

        if memory not in existing_texts:

            memory_id = str(uuid4())

            runtime.store.put(
                namespace,
                memory_id,
                {
                    "text": memory
                }
            )

            print("New memory saved:", memory)

    return {}


# ==========================================
# BUILD UNIFIED RAG GRAPH
# ==========================================

def build_rag_graph(checkpointer, store):

    workflow = StateGraph(
        RAGState,
        context_schema=Context
    )

    # Register nodes
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("memory", memory_node)
    workflow.add_node("routing", routing_node)

    workflow.add_node("correct", correct_node)
    workflow.add_node("ambiguous", ambiguous_node)
    workflow.add_node("incorrect", incorrect_node)

    workflow.add_node("generate", generate_node)

    workflow.add_node("self_rag", self_rag_node)

    workflow.add_node("stream_final", stream_final_node)

    workflow.add_node("save_memory", save_memory_node)

    # Main workflow
    workflow.add_edge(START, "retrieve")

    workflow.add_edge("retrieve", "grade")

    workflow.add_edge("grade", "memory")

    workflow.add_edge("memory", "routing")

    # Corrective RAG conditional routing
    workflow.add_conditional_edges(
        "routing",
        decide_route,
        {
            "correct": "correct",
            "ambiguous": "ambiguous",
            "incorrect": "incorrect"
        }
    )

    # Join corrective branches
    workflow.add_edge("correct", "generate")
    workflow.add_edge("ambiguous", "generate")
    workflow.add_edge("incorrect", "generate")

    # Self-RAG evaluation
    workflow.add_edge("generate", "self_rag")

    # Stream only after Self-RAG finishes
    workflow.add_edge("self_rag", "stream_final")

    # Save memory after final answer
    workflow.add_edge("stream_final", "save_memory")

    workflow.add_edge("save_memory", END)

    return workflow.compile(
        checkpointer=checkpointer,
        store=store
    )
