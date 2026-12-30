
from src.rag.web_search import search_web


# ==========================================
# TEST INTERNET SEARCH
# ==========================================

question = input("\nEnter your search question: ")

result = search_web(question)


# ==========================================
# DISPLAY WEB CONTEXT
# ==========================================

print("\n========================================")
print("WEB SEARCH CONTEXT")
print("========================================")

if result["web_context"]:

    print(result["web_context"])

else:

    print("No web information found.")


# ==========================================
# DISPLAY SOURCES
# ==========================================

print("\n========================================")
print("WEB SOURCES")
print("========================================")

for source in result["web_sources"]:

    print("\nTitle:", source["title"])
    print("URL:", source["url"])


print("\n========================================")
print("SEARCH TEST COMPLETED")
print("========================================")
