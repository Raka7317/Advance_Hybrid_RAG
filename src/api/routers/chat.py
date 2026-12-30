
from fastapi import APIRouter, HTTPException, Request

from langchain_core.messages import HumanMessage

from src.api.schemas.chat import ChatRequest, ChatResponse


router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


@router.post("/", response_model=ChatResponse)
def chat(request: ChatRequest, http_request: Request):

    if not request.user_id.strip():
        raise HTTPException(
            status_code=400,
            detail="User ID cannot be empty."
        )

    if not request.thread_id.strip():
        raise HTTPException(
            status_code=400,
            detail="Thread ID cannot be empty."
        )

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
        "question": request.question.strip(),
        "messages": [
            HumanMessage(content=request.question.strip())
        ]
    }

    try:

        result = http_request.app.state.rag_app.invoke(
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

        print("Chat API Error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Failed to generate answer."
        )
