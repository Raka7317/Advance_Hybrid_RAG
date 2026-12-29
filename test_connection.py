
from src.config import OPENAI_API_KEY

from langchain_openai import ChatOpenAI, OpenAIEmbeddings


print("Testing OpenAI connection...")

# 1. Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# 2. Send a test question
response = llm.invoke("What is RAG? Explain in one sentence.")

print("\nLLM Response:")
print(response.content)


# 3. Initialize embeddings
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# 4. Generate a test embedding
vector = embeddings.embed_query("What is Retrieval Augmented Generation?")

print("\nEmbedding Test:")
print("Embedding generated successfully!")
print("Vector dimensions:", len(vector))

print("\nOpenAI connection successful!")
