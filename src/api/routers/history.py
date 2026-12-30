
from fastapi import APIRouter, HTTPException, Request


router = APIRouter(
    prefix="/history",
    tags=["Conversation History"]
)


@router.get("/{thread_id}")
def get_conversation_history(
    thread_id: str,
    request: Request
):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:

        checkpoint = request.app.state.rag_app.get_state(config)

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

        print("History API Error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve conversation history."
        )
