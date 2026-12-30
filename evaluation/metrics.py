
from typing import Literal
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from src.config import OPENAI_API_KEY


# ==========================================
# INITIALIZE EVALUATION LLM
# ==========================================

evaluation_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=OPENAI_API_KEY
)


# ==========================================
# EVALUATION RESULT STRUCTURE
# ==========================================

class EvaluationResult(BaseModel):

    score: Literal["yes", "no"] = Field(
        description="Whether the evaluation criterion is satisfied."
    )

    reasoning: str = Field(
        description="Explanation for the evaluation score."
    )


structured_evaluator = evaluation_llm.with_structured_output(
    EvaluationResult
)


# ==========================================
# 1. FAITHFULNESS
# ==========================================

def evaluate_faithfulness(question, context, answer):

    prompt = f"""
You are an expert RAG evaluator.

Evaluate whether the generated answer is faithful
to the provided context.

Rules:
- Return yes if all factual claims are supported
  by the context.
- Return no if the answer contains unsupported
  or fabricated factual claims.
- Do not use outside knowledge.

Question:
{question}

Context:
{context}

Answer:
{answer}
"""

    return structured_evaluator.invoke(prompt)


# ==========================================
# 2. ANSWER RELEVANCY
# ==========================================

def evaluate_answer_relevancy(question, answer):

    prompt = f"""
You are an expert answer relevance evaluator.

Determine whether the answer directly and
sufficiently addresses the user's question.

Rules:
- Return yes if the answer addresses the question.
- Return no if it is unrelated, misleading,
  or does not answer the question.

Question:
{question}

Answer:
{answer}
"""

    return structured_evaluator.invoke(prompt)


# ==========================================
# 3. CONTEXTUAL RELEVANCY
# ==========================================

def evaluate_contextual_relevancy(question, context):

    prompt = f"""
You are an expert retrieval evaluator.

Determine whether the retrieved context contains
useful information for answering the question.

Rules:
- Return yes if the context contains useful
  information related to the question.
- Return no if the context is unrelated or
  does not help answer the question.

Question:
{question}

Retrieved Context:
{context}
"""

    return structured_evaluator.invoke(prompt)


# ==========================================
# 4. CONTEXTUAL PRECISION
# ==========================================

def evaluate_contextual_precision(question, context):

    prompt = f"""
You are an expert information retrieval evaluator.

Evaluate whether the retrieved context is focused
and contains relevant information for the question.

Rules:
- Return yes if most of the context is relevant
  and unnecessary information is limited.
- Return no if irrelevant information dominates
  or relevant information is difficult to identify.

Question:
{question}

Retrieved Context:
{context}
"""

    return structured_evaluator.invoke(prompt)


# ==========================================
# 5. ANSWER CORRECTNESS
# ==========================================

def evaluate_answer_correctness(
    question,
    answer,
    reference_answer
):

    prompt = f"""
You are an expert answer correctness evaluator.

Compare the generated answer with the reference answer.

Rules:
- Return yes if the generated answer conveys
  the correct essential information.
- Return no if it contains significant factual
  errors or misses the central answer.
- Different wording is acceptable.
- Do not require identical sentences.

Question:
{question}

Reference Answer:
{reference_answer}

Generated Answer:
{answer}
"""

    return structured_evaluator.invoke(prompt)


# ==========================================
# RUN ALL EVALUATION METRICS
# ==========================================

def evaluate_rag_response(
    question,
    context,
    answer,
    reference_answer
):

    print("\n========================================")
    print("RAG EVALUATION REPORT")
    print("========================================")

    results = {

        "faithfulness": evaluate_faithfulness(
            question,
            context,
            answer
        ),

        "answer_relevancy": evaluate_answer_relevancy(
            question,
            answer
        ),

        "contextual_relevancy": evaluate_contextual_relevancy(
            question,
            context
        ),

        "contextual_precision": evaluate_contextual_precision(
            question,
            context
        ),

        "answer_correctness": evaluate_answer_correctness(
            question,
            answer,
            reference_answer
        )
    }

    for metric, result in results.items():

        print(f"\n{metric.upper()}")

        print("Score:", result.score)

        print("Reasoning:", result.reasoning)

    passed = sum(
        1
        for result in results.values()
        if result.score == "yes"
    )

    print("\n========================================")
    print("TOTAL SCORE:", passed, "/ 5")
    print("========================================")

    return results
