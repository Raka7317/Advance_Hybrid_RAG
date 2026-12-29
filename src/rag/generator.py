
from langchain_openai import ChatOpenAI

# Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


def generate_answer(question, context, chat_history=""):

    prompt = f"""
You are a helpful AI assistant.

Use the retrieved context to answer the user's question.

You can also use the conversation history to
understand follow-up questions and references.

Do not invent facts that are not supported by
the retrieved context.

If the required information is unavailable,
clearly say that you don't have enough information.

Conversation History:
{chat_history}

Retrieved Context:
{context}

Current Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)

    return response.content
