
from src.rag.retriever import retrieve_documents
from src.rag.grader import grade_and_separate_documents


# ==========================================
# TEST QUESTION
# ==========================================

question = input("\nEnter your question: ")


# ==========================================
# STEP 1: RETRIEVE DOCUMENTS
# ==========================================

print("\nRetrieving documents from ChromaDB...")

documents = retrieve_documents(
    question=question,
    k=3
)


# ==========================================
# STEP 2: GRADE DOCUMENTS
# ==========================================

relevant_documents, irrelevant_documents = (
    grade_and_separate_documents(
        question=question,
        documents=documents
    )
)


# ==========================================
# STEP 3: DISPLAY RELEVANT DOCUMENTS
# ==========================================

print("\n\n========== RELEVANT DOCUMENTS ==========")

for index, document in enumerate(relevant_documents, start=1):

    print(f"\nDocument {index}")
    print("Source:", document.metadata.get("source", "Unknown"))
    print("Content:", document.page_content[:500])


# ==========================================
# STEP 4: DISPLAY IRRELEVANT DOCUMENTS
# ==========================================

print("\n\n========== IRRELEVANT DOCUMENTS ==========")

for index, document in enumerate(irrelevant_documents, start=1):

    print(f"\nDocument {index}")
    print("Source:", document.metadata.get("source", "Unknown"))
    print("Content:", document.page_content[:500])


# ==========================================
# STEP 5: SUMMARY
# ==========================================

print("\n========== FINAL SUMMARY ==========")

print("Total Retrieved:", len(documents))
print("Relevant:", len(relevant_documents))
print("Irrelevant:", len(irrelevant_documents))
