
from typing import Literal

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

from src.config import OPENAI_API_KEY


# ==========================================
# 1. INITIALIZE EVALUATION LLM
# ==========================================

self_rag_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=OPENAI_API_KEY
)


# ==========================================
# 2. STRUCTURED EVALUATION OUTPUT
# ==========================================

class AnswerGrade(BaseModel):

    relevance: Literal["yes", "no"] = Field(
        description="Whether the answer addresses the user's question."
    )

    faithfulness: Literal["yes", "no"] = Field(
        description="Whether the answer is supported by the provided context."
    )

    feedback: str = Field(
        description="Explain any problems found in the answer."
    )


# ==========================================
# 3. STRUCTURED OUTPUT
# ==========================================

structured_evaluator = self_rag_llm.with_structured_output(
    AnswerGrade
)


# ==========================================
# 4. EVALUATE GENERATED ANSWER
# ==========================================

def evaluate_answer(
    question: str,
    context: str,
    answer: str
):

    prompt = f"""
You are an expert Self-RAG answer evaluator.

Evaluate the generated answer using the provided context.

Check 1: RELEVANCE

Does the answer directly address the user's question?

Return yes if relevant.
Return no if irrelevant or incomplete.

Check 2: FAITHFULNESS

Are the factual claims in the answer supported by
the provided context?

Return yes if supported.
Return no if unsupported or fabricated.

Important:
- Do not assume unsupported information is correct.
- Identify missing evidence.
- Consider the entire answer.

USER QUESTION:
{question}

RETRIEVED CONTEXT:
{context}

GENERATED ANSWER:
{answer}
"""

    result = structured_evaluator.invoke(prompt)

    print("\n===================================")
    print("SELF-RAG ANSWER EVALUATION")
    print("===================================")

    print("Relevance:", result.relevance)
    print("Faithfulness:", result.faithfulness)
    print("Feedback:", result.feedback)

    return result


# ==========================================
# 5. CHECK WHETHER ANSWER PASSES
# ==========================================

def is_answer_acceptable(result):

    if (
        result.relevance == "yes"
        and result.faithfulness == "yes"
    ):
        return True

    return False
