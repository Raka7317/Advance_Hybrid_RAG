
from langchain_openai import ChatOpenAI

# Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


def generate_answer(question, context):
    """
    Generate an answer using the question
    and retrieved document context.
    """

    prompt = f"""
You are a helpful AI assistant.

Answer the user's question using only the
provided context.

If the answer is not available in the context,
say that you don't have enough information.

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)

    return response.content
