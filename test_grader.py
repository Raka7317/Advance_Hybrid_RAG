
from src.rag.grader import grade_document


question = "What is faithfulness in RAG?"


relevant_document = """
Faithfulness in RAG measures whether the generated answer
is supported by the retrieved context.
It helps identify hallucinations in generated responses.
"""


irrelevant_document = """
Python is a programming language.
It is widely used in web development,
data science and machine learning.
"""


print("=" * 60)
print("CORRECTIVE RAG - DOCUMENT GRADING TEST")
print("=" * 60)


print("\nTesting relevant document...")

result1 = grade_document(
    question,
    relevant_document
)

print("Score:", result1.binary_score)
print("Reasoning:", result1.reasoning)


print("\nTesting irrelevant document...")

result2 = grade_document(
    question,
    irrelevant_document
)

print("Score:", result2.binary_score)
print("Reasoning:", result2.reasoning)
