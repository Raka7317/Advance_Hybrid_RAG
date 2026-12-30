
from typing import Literal

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

from src.config import OPENAI_API_KEY


# ==========================================
# 1. INITIALIZE GRADER LLM
# ==========================================

grader_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=OPENAI_API_KEY
)


# ==========================================
# 2. DOCUMENT GRADING STRUCTURE
# ==========================================

class DocumentGrade(BaseModel):

    binary_score: Literal["yes", "no"] = Field(
        description="Whether the document is relevant."
    )

    reasoning: str = Field(
        description="Reason for the relevance decision."
    )


# ==========================================
# 3. STRUCTURED OUTPUT
# ==========================================

structured_grader = grader_llm.with_structured_output(
    DocumentGrade
)


# ==========================================
# 4. GRADE ONE DOCUMENT
# ==========================================

def grade_document(question: str, document: str):

    prompt = f"""
    You are an expert document relevance grader.

    Evaluate whether the document contains information
    useful for answering the user's question.

    Return:

    yes: If the document contains relevant information.

    no: If the document is unrelated or does not provide
    useful information.

    User Question:
    {question}

    Retrieved Document:
    {document}
    """

    result = structured_grader.invoke(prompt)

    return result


# ==========================================
# 5. GRADE AND SEPARATE ALL DOCUMENTS
# ==========================================

def grade_and_separate_documents(question, documents):

    relevant_documents = []
    irrelevant_documents = []

    print("\nStarting document relevance grading...")

    for index, document in enumerate(documents, start=1):

        print(f"\nGrading Document {index}...")

        result = grade_document(
            question=question,
            document=document.page_content
        )

        print("Score:", result.binary_score)
        print("Reasoning:", result.reasoning)

        if result.binary_score == "yes":

            relevant_documents.append(document)

        else:

            irrelevant_documents.append(document)

    print("\n====================================")
    print("DOCUMENT GRADING SUMMARY")
    print("====================================")

    print("Total Documents:", len(documents))
    print("Relevant Documents:", len(relevant_documents))
    print("Irrelevant Documents:", len(irrelevant_documents))

    return relevant_documents, irrelevant_documents
