
from fastapi import APIRouter, Request, HTTPException

router = APIRouter(
    prefix="/history",
    tags=["Conversation History"]
)


@router.get("/{thread_id}")
def get_conversation_history(
    thread_id: str,
    request: Request
):

    try:

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        # Retrieve saved LangGraph state
        state = request.app.state.rag_app.get_state(
            config
        )

        # Check whether checkpoint exists
        if not state or not state.values:

            return {
                "thread_id": thread_id,
                "messages": []
            }

        messages = state.values.get(
            "messages", []
        )

        formatted_messages = []

        for message in messages:

            if message.type == "human":
                role = "user"

            elif message.type == "ai":
                role = "assistant"

            else:
                continue

            formatted_messages.append({
                "role": role,
                "content": message.content
            })

        return {
            "thread_id": thread_id,
            "messages": formatted_messages
        }

    except Exception as e:

        print("History API Error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve conversation history."
        )
