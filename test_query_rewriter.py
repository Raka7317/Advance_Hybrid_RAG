
from src.rag.query_rewriter import rewrite_query


# ==========================================
# TEST QUERY REWRITING
# ==========================================

question = input("\nEnter your question: ")

rewritten_question = rewrite_query(question)


# ==========================================
# DISPLAY RESULT
# ==========================================

print("\n===================================")
print("QUERY REWRITING TEST")
print("===================================")

print("Original:", question)
print("Rewritten:", rewritten_question)

print("\nTest completed successfully!")
