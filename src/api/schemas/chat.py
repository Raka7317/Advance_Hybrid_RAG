
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):

    user_id: str = Field(
        min_length=1,
        max_length=100
    )

    thread_id: str = Field(
        min_length=1,
        max_length=100
    )

    question: str = Field(
        min_length=1,
        max_length=5000
    )


class ChatResponse(BaseModel):

    user_id: str
    thread_id: str
    question: str
    answer: str
    sources: list[str]
