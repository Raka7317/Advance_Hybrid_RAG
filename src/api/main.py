
from contextlib import asynccontextmanager, ExitStack

from fastapi import FastAPI

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

from src.rag.graph import build_rag_graph

from src.api.routers import chat, history, memory


@asynccontextmanager
async def lifespan(app: FastAPI):

    with ExitStack() as stack:

        checkpointer = stack.enter_context(
            SqliteSaver.from_conn_string(
                "checkpoints.sqlite"
            )
        )

        store = stack.enter_context(
            SqliteStore.from_conn_string(
                "long_term_memory.sqlite"
            )
        )

        checkpointer.setup()
        store.setup()

        app.state.store = store

        app.state.rag_app = build_rag_graph(
            checkpointer,
            store
        )

        yield


app = FastAPI(
    title="Intelligent RAG API",
    description="RAG with short-term and long-term memory",
    version="1.0.0",
    lifespan=lifespan
)


# Register routers
app.include_router(chat.router)
app.include_router(history.router)
app.include_router(memory.router)


@app.get("/", tags=["General"])
def home():

    return {
        "message": "Welcome to Intelligent RAG API!",
        "status": "running"
    }


@app.get("/health", tags=["General"])
def health_check():

    return {
        "status": "healthy"
    }
