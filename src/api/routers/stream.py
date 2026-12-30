
import json

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage

from src.api.schemas.chat import ChatRequest
from src.api.conversation_db import save_conversation


router = APIRouter(
    prefix="/chat",
    tags=["Streaming Chat"]
)


@router.post("/stream")
def stream_chat(
    request: ChatRequest,
    http_request: Request
):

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

    user_id = request.user_id.strip()
    thread_id = request.thread_id.strip()
    question = request.question.strip()

    rag_app = http_request.app.state.rag_app

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    initial_state = {
        "question": question,
        "messages": [
            HumanMessage(content=question)
        ]
    }

    try:

        save_conversation(
            user_id,
            thread_id,
            question
        )

    except Exception as e:

        print("Conversation Save Error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Failed to save conversation."
        )

    def generate():

        try:

            for event in rag_app.stream(
                initial_state,
                config=config,
                context={
                    "user_id": user_id
                },
                stream_mode=["custom", "updates"]
            ):

                stream_type, event_data = event

                # Send generated answer tokens
                if stream_type == "custom":

                    if "token" in event_data:

                        yield "data: " + json.dumps({
                            "type": "content",
                            "content": event_data["token"]
                        }) + "\n\n"

                # Send retrieval sources
                elif stream_type == "updates":

                    retrieve_result = event_data.get(
                        "retrieve", {}
                    )

                    if retrieve_result:

                        yield "data: " + json.dumps({
                            "type": "sources",
                            "sources": retrieve_result.get(
                                "sources", []
                            )
                        }) + "\n\n"

            yield "data: [DONE]\n\n"

        except Exception as e:

            print("Streaming Error:", str(e))

            yield "data: " + json.dumps({
                "type": "error",
                "error": "Answer generation failed."
            }) + "\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )
