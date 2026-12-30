
from src.rag.self_rag_reviser import revise_answer


# ==========================================
# TEST ANSWER REVISION
# ==========================================

question = "What is faithfulness in RAG?"

context = """
Faithfulness measures whether an LLM-generated answer
is supported by the information provided in the
retrieved context.
"""

previous_answer = """
Faithfulness measures the speed of an LLM.
It also measures GPU processing performance.
"""

feedback = """
The answer is not faithful to the retrieved context.
The retrieved context discusses whether generated
answers are supported by retrieved information.
It does not discuss speed or GPU performance.
"""


# ==========================================
# REVISE ANSWER
# ==========================================

improved_answer = revise_answer(
    question=question,
    context=context,
    previous_answer=previous_answer,
    feedback=feedback
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n===================================")
print("SELF-RAG REVISION TEST")
print("===================================")

print("\nOriginal Answer:")
print(previous_answer)

print("\nImproved Answer:")
print(improved_answer)

print("\nTest completed successfully!")
