
from langchain_openai import ChatOpenAI

from src.config import OPENAI_API_KEY


# ==========================================
# 1. INITIALIZE LLM
# ==========================================

rewrite_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=OPENAI_API_KEY
)


# ==========================================
# 2. QUERY REWRITING FUNCTION
# ==========================================

def rewrite_query(question: str):

    prompt = f"""
    You are an expert search query optimizer.

    Your task is to rewrite the user's question into
    a clear and meaningful search query.

    Rules:
    1. Preserve the original meaning.
    2. Resolve vague references when possible.
    3. Remove unnecessary conversational words.
    4. Do not answer the question.
    5. Return only the rewritten search query.

    Original Question:
    {question}

    Rewritten Search Query:
    """

    response = rewrite_llm.invoke(prompt)

    rewritten_question = response.content.strip()

    print("\nOriginal Question:", question)
    print("Rewritten Question:", rewritten_question)

    return rewritten_question
