
from typing import TypedDict, List, Annotated
from uuid import uuid4
from langchain_core.messages import SystemMessage, HumanMessage

from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime

from langchain_core.messages import AnyMessage, AIMessage
from langchain_openai import ChatOpenAI

from src.rag.retriever import retrieve_documents
from src.rag.generator import generate_answer


# LLM for extracting memories
memory_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


# Structured output for memory extraction
class MemoryExtraction(BaseModel):
    memories: List[str] = Field(
        description="Useful, non-sensitive facts to remember"
    )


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
def retrieve_node(state):

    documents = retrieve_documents(
        question=state["question"],
        k=3
    )

    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    sources = list(dict.fromkeys(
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

from langgraph.config import get_stream_writer

def generate_node(state):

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

    writer = get_stream_writer()

    answer = ""

    prompt = f"""
You are a helpful AI assistant.

Use the retrieved context to answer the user's question.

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

            # Send each generated chunk immediately
            writer({
                "token": chunk.content
            })

    from langchain_core.messages import AIMessage

    return {
        "answer": answer,
        "messages": [AIMessage(content=answer)]
    }


# Node 4: Automatically extract and save memories

def save_memory_node(state: RAGState, runtime: Runtime[Context]):

    print("\nExtracting and updating memories...")

    user_id = runtime.context["user_id"]

    namespace = ("users", user_id, "memories")

    # Retrieve existing memories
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

Your tasks:
1. Identify useful, non-sensitive facts about the user.
2. Compare them with existing memories.
3. Avoid duplicate memories.
4. Update an existing memory when new information
   changes or improves it.
5. Add genuinely new facts.

Do not save passwords, API keys, health information,
financial information, or other highly sensitive details.

Existing memories:
{existing_text}

Latest user message:
{state["question"]}

Assistant response:
{state["answer"]}
"""

    # Extract useful facts
    extraction = memory_llm.with_structured_output(
        MemoryExtraction
    ).invoke(prompt)

    for memory in extraction.memories:

        # Check whether this fact already exists
        all_text = [
            item.value["text"]
            for item in existing_memories
        ]

        if memory not in all_text:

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



# Build graph
def build_rag_graph(checkpointer, store):

    workflow = StateGraph(
        RAGState,
        context_schema=Context
    )

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("memory", memory_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("save_memory", save_memory_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "memory")
    workflow.add_edge("memory", "generate")
    workflow.add_edge("generate", "save_memory")
    workflow.add_edge("save_memory", END)

    return workflow.compile(
        checkpointer=checkpointer,
        store=store
    )
