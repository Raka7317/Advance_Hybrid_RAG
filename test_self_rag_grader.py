
from src.rag.self_rag_grader import (
    evaluate_answer,
    is_answer_acceptable
)


question = "What is faithfulness in RAG?"

context = """
Faithfulness measures whether an LLM-generated answer
is supported by the information provided in the
retrieved context.
"""

# Test 1: Supported answer
answer = """
Faithfulness measures whether a generated answer
is supported by the retrieved information.
"""

result = evaluate_answer(
    question=question,
    context=context,
    answer=answer
)

print("\nAnswer Accepted:", is_answer_acceptable(result))


# Test 2: Unsupported answer
unsupported_answer = """
Faithfulness measures the speed of an LLM.
It also measures GPU processing performance.
"""

result = evaluate_answer(
    question=question,
    context=context,
    answer=unsupported_answer
)

print("\nAnswer Accepted:", is_answer_acceptable(result))
