
from src.rag.self_rag_graph import build_self_rag_graph


# ==========================================
# INITIALIZE SELF-RAG
# ==========================================

graph = build_self_rag_graph()


# ==========================================
# INITIAL STATE
# ==========================================

initial_state = {

    "question": "What is faithfulness in RAG?",

    "context": """
    Faithfulness measures whether an LLM-generated answer
    is supported by the information provided in the
    retrieved context.
    """,

    "answer": """
    Faithfulness measures GPU performance
    and the speed of an LLM.
    """,

    "feedback": "",

    "accepted": False,

    "revision_count": 0,

    "max_revisions": 2,

    "evidence_sufficient": False,

    "web_context": "",

    "web_sources": [],

    "final_status": ""
}


# ==========================================
# EXECUTE SELF-RAG
# ==========================================

result = graph.invoke(initial_state)


# ==========================================
# DISPLAY FINAL RESULT
# ==========================================

print("\n========================================")
print("FINAL SELF-RAG RESULT")
print("========================================")

print("\nQuestion:")
print(result["question"])

print("\nFinal Answer:")
print(result["answer"])

print("\nAccepted:")
print(result["accepted"])

print("\nRevision Attempts:")
print(result["revision_count"])

print("\nFinal Status:")
print(result["final_status"])

print("\nWeb Sources:")

for source in result["web_sources"]:
    print(source)

print("\nSELF-RAG TEST COMPLETED")
