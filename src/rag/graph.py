
from typing import TypedDict, List, Annotated
from uuid import uuid4

from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from langgraph.config import get_stream_writer

from langchain_core.messages import AnyMessage, AIMessage
from langchain_openai import ChatOpenAI

# Existing RAG components
from src.rag.retriever import retrieve_documents
from src.rag.grader import grade_and_separate_documents
from src.rag.router import route_documents
from src.rag.web_search import search_web
from src.rag.query_rewriter import rewrite_query


# ==========================================
# 1. INITIALIZE LLM
# ==========================================

memory_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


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
# 4. GRAPH STATE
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

    route: str

    web_context: str

    web_sources: List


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
        "relevant_documents": [],
        "irrelevant_documents": [],
        "context": "",
        "sources": [],
        "web_context": "",
        "web_sources": [],
        "_retrieved_documents": documents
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
# NODE 3: RETRIEVE LONG-TERM MEMORIES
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
# NODE 4: SELECT CORRECTIVE RAG ROUTE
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


# ==========================================
# CONDITIONAL ROUTING FUNCTION
# ==========================================

def decide_route(state: RAGState):

    return state["route"]


# ==========================================
# NODE 5A: CORRECT ROUTE
# USE RELEVANT DOCUMENTS ONLY
# ==========================================

def correct_node(state: RAGState):

    print("\nCORRECT ROUTE SELECTED")
    print("Using relevant ChromaDB documents only.")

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
# RELEVANT DOCUMENTS + INTERNET SEARCH
# ==========================================

def ambiguous_node(state: RAGState):

    print("\nAMBIGUOUS ROUTE SELECTED")
    print("Using relevant documents and internet search.")

    # Keep relevant local documents
    documents = state["relevant_documents"]

    local_context = "\n\n".join(
        document.page_content
        for document in documents
    )

    local_sources = list(dict.fromkeys(
        document.metadata.get("source", "Unknown")
        for document in documents
    ))

    # Rewrite query for internet search
    search_query = rewrite_query(state["question"])

    # Search the internet
    web_result = search_web(search_query)

    web_context = web_result["web_context"]

    web_sources = [
        f"Web: {source['title']} - {source['url']}"
        for source in web_result["web_sources"]
    ]

    combined_context = f"""
LOCAL DOCUMENTS:
{local_context}

ADDITIONAL INTERNET INFORMATION:
{web_context}
"""

    return {
        "context": combined_context,
        "sources": local_sources + web_sources
    }


# ==========================================
# NODE 5C: INCORRECT ROUTE
# INTERNET SEARCH ONLY
# ==========================================

def incorrect_node(state: RAGState):

    print("\nINCORRECT ROUTE SELECTED")
    print("Using internet search only.")

    # Rewrite the query
    search_query = rewrite_query(state["question"])

    # Search the internet
    web_result = search_web(search_query)

    web_context = web_result["web_context"]

    web_sources = [
        f"Web: {source['title']} - {source['url']}"
        for source in web_result["web_sources"]
    ]

    return {
        "context": web_context,
        "sources": web_sources
    }


# ==========================================
# NODE 6: GENERATE ANSWER
# ==========================================

def generate_node(state: RAGState):

    print("\nGenerating final answer...")

    previous_messages = state.get("messages", [])[:-1]

    chat_history = "\n".join(
        f"{message.type}: {message.content}"
        for message in previous_messages
    )

    combined_context = f"""
Retrieved Information:
{state.get("context", "")}

User Long-Term Memories:
{state.get("long_term_memories", "")}
"""

    writer = get_stream_writer()

    answer = ""

    prompt = f"""
You are a helpful AI assistant using a Corrective RAG system.

Answer the user's question using the retrieved information.

IMPORTANT RULES:

1. Use the provided context as your evidence.
2. Do not invent facts or sources.
3. If the context does not contain enough information,
   clearly explain that the available information is insufficient.
4. Distinguish information from local documents and the internet
   when relevant.
5. Use conversation history to understand the user's intent.
6. Do not reveal private long-term memories unnecessarily.

Conversation History:
{chat_history}

Retrieved Context:
{combined_context}

Current Question:
{state["question"]}

Answer:
"""

    for chunk in memory_llm.stream(prompt):

        if isinstance(chunk.content, str) and chunk.content:

            answer += chunk.content

            writer({
                "token": chunk.content
            })

    return {
        "answer": answer,
        "messages": [AIMessage(content=answer)]
    }


# ==========================================
# NODE 7: SAVE LONG-TERM MEMORIES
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
2. Compare them with existing memories.
3. Avoid duplicate memories.
4. Do not save passwords, API keys, health information,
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
# BUILD CORRECTIVE RAG GRAPH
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
    workflow.add_node("save_memory", save_memory_node)

    # Main workflow
    workflow.add_edge(START, "retrieve")

    workflow.add_edge("retrieve", "grade")

    workflow.add_edge("grade", "memory")

    workflow.add_edge("memory", "routing")

    # Three-way conditional routing
    workflow.add_conditional_edges(
        "routing",
        decide_route,
        {
            "correct": "correct",
            "ambiguous": "ambiguous",
            "incorrect": "incorrect"
        }
    )

    # Join all three branches
    workflow.add_edge("correct", "generate")
    workflow.add_edge("ambiguous", "generate")
    workflow.add_edge("incorrect", "generate")

    # Final workflow
    workflow.add_edge("generate", "save_memory")
    workflow.add_edge("save_memory", END)

    return workflow.compile(
        checkpointer=checkpointer,
        store=store
    )
