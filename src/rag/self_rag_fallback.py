
from typing import Literal

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

from src.config import OPENAI_API_KEY
from src.rag.web_search import search_web
from src.rag.query_rewriter import rewrite_query


# ==========================================
# 1. INITIALIZE LLM
# ==========================================

fallback_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=OPENAI_API_KEY
)


# ==========================================
# 2. EVIDENCE EVALUATION STRUCTURE
# ==========================================

class EvidenceGrade(BaseModel):

    evidence_sufficiency: Literal["yes", "no"] = Field(
        description="Whether the available context contains enough "
                    "reliable information to answer the question."
    )

    reasoning: str = Field(
        description="Explain whether the evidence is sufficient."
    )


# ==========================================
# 3. CHECK EVIDENCE SUFFICIENCY
# ==========================================

def check_evidence_sufficiency(question: str, context: str):

    evaluator = fallback_llm.with_structured_output(
        EvidenceGrade
    )

    prompt = f"""
You are an evidence sufficiency evaluator.

Determine whether the provided context contains
enough relevant information to answer the question.

Rules:
1. Consider the user's actual question.
2. Ignore unrelated information.
3. Do not assume missing facts.
4. Return yes only when enough useful evidence exists.
5. Return no when important information is missing.

QUESTION:
{question}

CONTEXT:
{context}
"""

    result = evaluator.invoke(prompt)

    print("\nEvidence Sufficiency:", result.evidence_sufficiency)
    print("Reasoning:", result.reasoning)

    return result


# ==========================================
# 4. GENERATE CAUTIOUS ANSWER
# ==========================================

def generate_cautious_answer(question: str, context: str):

    prompt = f"""
You are a careful AI assistant.

Answer the user's question using only the provided evidence.

Rules:
1. Do not invent information.
2. Do not make unsupported claims.
3. Clearly mention limitations where necessary.
4. Explain uncertainty honestly.

QUESTION:
{question}

AVAILABLE EVIDENCE:
{context}

CAUTIOUS ANSWER:
"""

    response = fallback_llm.invoke(prompt)

    return response.content.strip()


# ==========================================
# 5. PERFORM ADDITIONAL WEB SEARCH
# ==========================================

def perform_additional_search(question: str):

    print("\nPerforming additional internet search...")

    rewritten_query = rewrite_query(question)

    result = search_web(rewritten_query)

    return {
        "web_context": result["web_context"],
        "web_sources": result["web_sources"]
    }


# ==========================================
# 6. GENERATE ANSWER USING NEW EVIDENCE
# ==========================================

def generate_answer_with_new_evidence(
    question: str,
    old_context: str,
    web_context: str
):

    combined_context = f"""
PREVIOUS RETRIEVED CONTEXT:
{old_context}

ADDITIONAL INTERNET EVIDENCE:
{web_context}
"""

    prompt = f"""
You are an AI assistant.

Generate a new answer using the available evidence.

Rules:
1. Answer the user's question directly.
2. Use relevant evidence only.
3. Do not invent facts.
4. If evidence remains insufficient, explain the limitation.
5. Do not claim that unsupported information is verified.

QUESTION:
{question}

EVIDENCE:
{combined_context}

NEW ANSWER:
"""

    response = fallback_llm.invoke(prompt)

    return response.content.strip()
