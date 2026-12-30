
from src.rag.self_rag_fallback import (
    check_evidence_sufficiency,
    generate_cautious_answer,
    perform_additional_search,
    generate_answer_with_new_evidence
)


question = "What is faithfulness in RAG?"

context = """
Faithfulness measures whether an LLM-generated answer
is supported by the retrieved context.
"""


# ==========================================
# TEST 1: CHECK EVIDENCE
# ==========================================

print("\n========== EVIDENCE CHECK ==========")

result = check_evidence_sufficiency(
    question=question,
    context=context
)


# ==========================================
# TEST 2: SUFFICIENT EVIDENCE
# ==========================================

if result.evidence_sufficiency == "yes":

    print("\nEvidence is sufficient.")

    answer = generate_cautious_answer(
        question=question,
        context=context
    )

    print("\nCautious Answer:")
    print(answer)


# ==========================================
# TEST 3: INSUFFICIENT EVIDENCE
# ==========================================

else:

    print("\nEvidence is insufficient.")

    web_result = perform_additional_search(question)

    new_answer = generate_answer_with_new_evidence(
        question=question,
        old_context=context,
        web_context=web_result["web_context"]
    )

    print("\nNew Answer:")
    print(new_answer)

    print("\nAdditional Web Sources:")

    for source in web_result["web_sources"]:
        print(source["url"])


print("\nFallback test completed.")
