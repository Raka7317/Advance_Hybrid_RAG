
import os

from dotenv import load_dotenv
from langchain_tavily import TavilySearch


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not TAVILY_API_KEY:
    raise ValueError(
        "TAVILY_API_KEY is missing. Add it to your .env file."
    )


# ==========================================
# 2. INITIALIZE TAVILY SEARCH
# ==========================================

web_search_tool = TavilySearch(
    max_results=3,
    topic="general",
    search_depth="basic",
    include_answer=False,
    include_raw_content=False
)


# ==========================================
# 3. INTERNET SEARCH FUNCTION
# ==========================================

def search_web(question: str):

    print("\nStarting internet search...")
    print("Search Query:", question)

    try:

        response = web_search_tool.invoke({
            "query": question
        })

        results = response.get("results", [])

        web_documents = []
        web_sources = []

        for result in results:

            title = result.get("title", "Untitled")
            content = result.get("content", "")
            url = result.get("url", "")

            if not content:
                continue

            web_documents.append(
                f"""
                Title: {title}

                Content:
                {content}

                URL: {url}
                """
            )

            if url:
                web_sources.append({
                    "title": title,
                    "url": url
                })

        combined_context = "\n\n".join(web_documents)

        print("\nInternet Search Completed")
        print("Results Found:", len(web_documents))

        return {
            "web_context": combined_context,
            "web_sources": web_sources
        }

    except Exception as e:

        print("Web Search Error:", str(e))

        return {
            "web_context": "",
            "web_sources": []
        }
