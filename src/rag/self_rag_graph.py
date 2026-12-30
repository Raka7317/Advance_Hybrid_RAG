
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from src.rag.self_rag_grader import (
    evaluate_answer,
    is_answer_acceptable
)

from src.rag.self_rag_reviser import revise_answer

from src.rag.self_rag_fallback import (
    check_evidence_sufficiency,
    generate_cautious_answer,
    perform_additional_search,
    generate_answer_with_new_evidence
)


# ==========================================
# 1. SELF-RAG STATE
# ==========================================

class SelfRAGState(TypedDict):

    question: str
    context: str
    answer: str
    feedback: str

    accepted: bool

    revision_count: int
    max_revisions: int

    evidence_sufficient: bool

    web_context: str
    web_sources: list

    final_status: str


# ==========================================
# 2. EVALUATE INITIAL ANSWER
# ==========================================

def evaluate_node(state: SelfRAGState):

    print("\nEvaluating generated answer...")

    result = evaluate_answer(
        question=state["question"],
        context=state["context"],
        answer=state["answer"]
    )

    accepted = is_answer_acceptable(result)

    return {
        "accepted": accepted,
        "feedback": result.feedback
    }


# ==========================================
# 3. REVISE ANSWER
# ==========================================

def revise_node(state: SelfRAGState):

    print("\nRevising answer...")

    improved_answer = revise_answer(
        question=state["question"],
        context=state["context"],
        previous_answer=state["answer"],
        feedback=state["feedback"]
    )

    return {
        "answer": improved_answer,
        "revision_count": state["revision_count"] + 1
    }


# ==========================================
# 4. CHECK EVIDENCE SUFFICIENCY
# ==========================================

def evidence_node(state: SelfRAGState):

    print("\nChecking evidence sufficiency...")

    result = check_evidence_sufficiency(
        question=state["question"],
        context=state["context"]
    )

    return {
        "evidence_sufficient": (
            result.evidence_sufficiency == "yes"
        )
    }


# ==========================================
# 5. GENERATE CAUTIOUS ANSWER
# ==========================================

def cautious_answer_node(state: SelfRAGState):

    print("\nGenerating cautious answer...")

    answer = generate_cautious_answer(
        question=state["question"],
        context=state["context"]
    )

    return {
        "answer": answer
    }


# ==========================================
# 6. PERFORM ADDITIONAL WEB SEARCH
# ==========================================

def additional_search_node(state: SelfRAGState):

    print("\nPerforming additional internet search...")

    result = perform_additional_search(
        state["question"]
    )

    return {
        "web_context": result["web_context"],
        "web_sources": result["web_sources"]
    }


# ==========================================
# 7. GENERATE ANSWER USING NEW EVIDENCE
# ==========================================

def new_evidence_answer_node(state: SelfRAGState):

    print("\nGenerating answer using additional evidence...")

    answer = generate_answer_with_new_evidence(
        question=state["question"],
        old_context=state["context"],
        web_context=state["web_context"]
    )

    return {
        "answer": answer,
        "context": (
            state["context"]
            + "\n\nADDITIONAL INTERNET EVIDENCE:\n"
            + state["web_context"]
        )
    }


# ==========================================
# 8. EVALUATE FALLBACK ANSWER
# ==========================================

def fallback_evaluate_node(state: SelfRAGState):

    print("\nEvaluating fallback answer...")

    result = evaluate_answer(
        question=state["question"],
        context=state["context"],
        answer=state["answer"]
    )

    accepted = is_answer_acceptable(result)

    return {
        "accepted": accepted,
        "feedback": result.feedback
    }


# ==========================================
# 9. HANDLE FINAL FAILURE
# ==========================================

def failure_node(state: SelfRAGState):

    print("\nSelf-RAG could not validate the answer.")

    safe_answer = (
        "I could not generate an answer that passed "
        "the relevance and evidence checks. "
        "The available information may be insufficient "
        "or the generated answer could not be verified. "
        "Please try rephrasing your question or providing "
        "additional information."
    )

    return {
        "answer": safe_answer,
        "final_status": "failed"
    }


# ==========================================
# 10. MARK SUCCESS
# ==========================================

def success_node(state: SelfRAGState):

    return {
        "final_status": "accepted"
    }


# ==========================================
# 11. ROUTING AFTER NORMAL EVALUATION
# ==========================================

def decide_after_evaluation(state: SelfRAGState):

    if state["accepted"]:

        return "success"

    elif state["revision_count"] < state["max_revisions"]:

        return "revise"

    else:

        return "check_evidence"


# ==========================================
# 12. ROUTING AFTER EVIDENCE CHECK
# ==========================================

def decide_after_evidence(state: SelfRAGState):

    if state["evidence_sufficient"]:

        return "cautious"

    else:

        return "web_search"


# ==========================================
# 13. ROUTING AFTER FALLBACK EVALUATION
# ==========================================

def decide_after_fallback(state: SelfRAGState):

    if state["accepted"]:

        return "success"

    else:

        return "failure"


# ==========================================
# 14. BUILD SELF-RAG GRAPH
# ==========================================

def build_self_rag_graph():

    workflow = StateGraph(SelfRAGState)

    # Register nodes
    workflow.add_node("evaluate", evaluate_node)
    workflow.add_node("revise", revise_node)

    workflow.add_node("check_evidence", evidence_node)
    workflow.add_node("cautious", cautious_answer_node)

    workflow.add_node("web_search", additional_search_node)
    workflow.add_node("new_evidence", new_evidence_answer_node)

    workflow.add_node("fallback_evaluate", fallback_evaluate_node)

    workflow.add_node("success", success_node)
    workflow.add_node("failure", failure_node)

    # Initial evaluation
    workflow.add_edge(START, "evaluate")

    # Normal evaluation routing
    workflow.add_conditional_edges(
        "evaluate",
        decide_after_evaluation,
        {
            "success": "success",
            "revise": "revise",
            "check_evidence": "check_evidence"
        }
    )

    # Revision loop
    workflow.add_edge("revise", "evaluate")

    # Evidence sufficiency routing
    workflow.add_conditional_edges(
        "check_evidence",
        decide_after_evidence,
        {
            "cautious": "cautious",
            "web_search": "web_search"
        }
    )

    # Both fallback paths lead to final evaluation
    workflow.add_edge("cautious", "fallback_evaluate")

    workflow.add_edge("web_search", "new_evidence")
    workflow.add_edge("new_evidence", "fallback_evaluate")

    # Final evaluation routing
    workflow.add_conditional_edges(
        "fallback_evaluate",
        decide_after_fallback,
        {
            "success": "success",
            "failure": "failure"
        }
    )

    workflow.add_edge("success", END)
    workflow.add_edge("failure", END)

    return workflow.compile()
