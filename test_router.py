
from src.rag.router import route_documents


# ==========================================
# TEST 1: ALL DOCUMENTS RELEVANT
# ==========================================

print("\n\nTEST 1: ALL RELEVANT DOCUMENTS")

result = route_documents(
    relevant_documents=["Document 1", "Document 2", "Document 3"],
    irrelevant_documents=[]
)

print("Selected Route:", result)


# ==========================================
# TEST 2: SOME DOCUMENTS RELEVANT
# ==========================================

print("\n\nTEST 2: PARTIALLY RELEVANT DOCUMENTS")

result = route_documents(
    relevant_documents=["Document 1", "Document 3"],
    irrelevant_documents=["Document 2"]
)

print("Selected Route:", result)


# ==========================================
# TEST 3: ALL DOCUMENTS IRRELEVANT
# ==========================================

print("\n\nTEST 3: ALL IRRELEVANT DOCUMENTS")

result = route_documents(
    relevant_documents=[],
    irrelevant_documents=["Document 1", "Document 2", "Document 3"]
)

print("Selected Route:", result)


# ==========================================
# TEST 4: NO DOCUMENTS RETRIEVED
# ==========================================

print("\n\nTEST 4: NO DOCUMENTS RETRIEVED")

result = route_documents(
    relevant_documents=[],
    irrelevant_documents=[]
)

print("Selected Route:", result)
