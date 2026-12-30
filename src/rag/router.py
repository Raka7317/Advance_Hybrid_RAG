
# ==========================================
# THREE-WAY CORRECTIVE RAG ROUTER
# ==========================================

def route_documents(relevant_documents, irrelevant_documents):

    total_documents = (
        len(relevant_documents) +
        len(irrelevant_documents)
    )

    relevant_count = len(relevant_documents)

    print("\n======================================")
    print("CORRECTIVE RAG ROUTING")
    print("======================================")

    print("Total Documents:", total_documents)
    print("Relevant Documents:", relevant_count)
    print("Irrelevant Documents:", len(irrelevant_documents))

    # CASE 1: No documents retrieved
    if total_documents == 0:

        print("\nCondition: INCORRECT")
        print("Action: Search the internet.")

        return "incorrect"

    # CASE 2: All documents are relevant
    elif relevant_count == total_documents:

        print("\nCondition: CORRECT")
        print("Action: Use retrieved documents only.")

        return "correct"

    # CASE 3: Some documents are relevant
    elif relevant_count > 0:

        print("\nCondition: AMBIGUOUS")
        print("Action: Use relevant documents + internet search.")

        return "ambiguous"

    # CASE 4: All documents are irrelevant
    else:

        print("\nCondition: INCORRECT")
        print("Action: Use internet search.")

        return "incorrect"
