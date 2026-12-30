
from fastapi import APIRouter, HTTPException, Request


router = APIRouter(
    prefix="/memories",
    tags=["Long-Term Memory"]
)


@router.get("/{user_id}")
def get_user_memories(
    user_id: str,
    request: Request
):

    try:

        namespace = (
            "users",
            user_id,
            "memories"
        )

        memories = request.app.state.store.search(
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

        print("Memory API Error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve user memories."
        )
