
from langchain_openai import ChatOpenAI

from src.config import OPENAI_API_KEY


# ==========================================
# 1. INITIALIZE REVISION LLM
# ==========================================

revision_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=OPENAI_API_KEY
)


# ==========================================
# 2. REVISE GENERATED ANSWER
# ==========================================

def revise_answer(
    question: str,
    context: str,
    previous_answer: str,
    feedback: str
):

    print("\nRevising the generated answer...")

    prompt = f"""
You are an expert AI answer improvement system.

Your task is to improve an answer that failed Self-RAG
evaluation.

Follow these rules:

1. Answer the user's original question directly.
2. Use the provided context as the primary evidence.
3. Correct unsupported or fabricated claims.
4. Address the evaluator's feedback.
5. Do not introduce facts that are not supported
   by the provided context.
6. If the context does not contain enough information,
   clearly state the limitation.
7. Preserve useful information from the previous answer.
8. Return only the improved answer.

USER QUESTION:
{question}

RETRIEVED CONTEXT:
{context}

PREVIOUS ANSWER:
{previous_answer}

EVALUATOR FEEDBACK:
{feedback}

IMPROVED ANSWER:
"""

    response = revision_llm.invoke(prompt)

    improved_answer = response.content.strip()

    print("\nAnswer revision completed.")

    return improved_answer
