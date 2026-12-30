
from contextlib import asynccontextmanager, ExitStack

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from langchain_core.messages import HumanMessage

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

from src.rag.graph import build_rag_graph


# Initialize database connections and RAG graph
@asynccontextmanager
async def lifespan(app: FastAPI):

    with ExitStack() as stack:

        checkpointer = stack.enter_context(
            SqliteSaver.from_conn_string("checkpoints.sqlite")
        )

        store = stack.enter_context(
            SqliteStore.from_conn_string("long_term_memory.sqlite")
        )
        

        checkpointer.setup()
        
        store.setup()
        app.state.store = store

        app.state.rag_app = build_rag_graph(
            checkpointer,
            store
        )

        yield


# Create FastAPI application
app = FastAPI(
    title="Intelligent RAG API",
    description="RAG application with short-term and long-term memory",
    version="1.0.0",
    lifespan=lifespan
)


# Request model
class ChatRequest(BaseModel):

    user_id: str
    thread_id: str
    question: str


# Response model
class ChatResponse(BaseModel):

    user_id: str
    thread_id: str
    question: str
    answer: str
    sources: list[str]


# Root endpoint
@app.get("/")
def home():

    return {
        "message": "Welcome to Intelligent RAG API!",
        "status": "running"
    }


# Health check endpoint
@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# Chat endpoint
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    config = {
        "configurable": {
            "thread_id": request.thread_id
        }
    }

    initial_state = {
        "question": request.question,
        "messages": [
            HumanMessage(content=request.question)
        ]
    }

    try:

        result = app.state.rag_app.invoke(
            initial_state,
            config=config,
            context={
                "user_id": request.user_id
            }
        )

        return ChatResponse(
            user_id=request.user_id,
            thread_id=request.thread_id,
            question=request.question,
            answer=result["answer"],
            sources=result["sources"]
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )



# Conversation history endpoint
@app.get("/history/{thread_id}")
def get_conversation_history(thread_id: str):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:

        checkpoint = app.state.rag_app.get_state(config)

        if not checkpoint.values:
            return {
                "thread_id": thread_id,
                "messages": []
            }

        messages = checkpoint.values.get("messages", [])

        history = []

        for message in messages:

            history.append({
                "role": message.type,
                "content": message.content
            })

        return {
            "thread_id": thread_id,
            "messages": history
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# Long-term memory endpoint
@app.get("/memories/{user_id}")
def get_user_memories(user_id: str):

    try:

        namespace = (
            "users",
            user_id,
            "memories"
        )

        memories = app.state.store.search(
            namespace,
            limit=100
        )

        return {
            "user_id": user_id,
            "memories": [
                memory.value["text"]
                for memory in memories
            ]
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
