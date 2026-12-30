
import json

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage

from src.api.schemas.chat import ChatRequest


router = APIRouter(
    prefix="/chat",
    tags=["Streaming Chat"]
)


@router.post("/stream")
def stream_chat(
    request: ChatRequest,
    http_request: Request
):

    # Validate input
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

    rag_app = http_request.app.state.rag_app

    config = {
        "configurable": {
            "thread_id": request.thread_id
        }
    }

    initial_state = {
        "question": request.question.strip(),
        "messages": [
            HumanMessage(
                content=request.question.strip()
            )
        ]
    }

    # Generate streaming response
    def generate():

        try:

            for message, metadata in rag_app.stream(
                initial_state,
                config=config,
                context={
                    "user_id": request.user_id
                },
                stream_mode="messages"
            ):

                # Forward AI-generated text chunks
                if (
                    getattr(message, "type", None) == "ai"
                    and isinstance(message.content, str)
                    and message.content
                ):

                    data = json.dumps({
                        "content": message.content
                    })

                    yield f"data: {data}\n\n"

            # Indicate completion
            yield "data: [DONE]\n\n"

        except Exception as e:

            print("Streaming API Error:", str(e))

            data = json.dumps({
                "error": "Answer generation failed."
            })

            yield f"data: {data}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )
