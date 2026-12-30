
from fastapi import APIRouter, HTTPException

from src.api.conversation_db import get_user_conversations


router = APIRouter(
    prefix="/conversations",
    tags=["Conversation List"]
)


@router.get("/{user_id}")
def list_conversations(user_id: str):

    if not user_id.strip():
        raise HTTPException(
            status_code=400,
            detail="User ID cannot be empty."
        )

    try:

        conversations = get_user_conversations(
            user_id.strip()
        )

        return {
            "user_id": user_id,
            "conversations": conversations
        }

    except Exception as e:

        print("Conversation List Error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve conversations."
        )
