# Intelligent Hybrid RAG Assistant

An intelligent Retrieval-Augmented Generation (RAG) application that combines **Basic RAG, Corrective RAG (CRAG), and Self-RAG** with short-term memory, long-term memory, and real-time web search.

The system retrieves information from locally stored documents, evaluates document relevance, decides whether additional internet information is required, and evaluates generated answers before delivering them to the user.

Built using Python, LangGraph, LangChain, OpenAI, ChromaDB, FastAPI, Streamlit, and Tavily.

---

## Project Overview

Traditional RAG systems retrieve relevant documents and pass them directly to an LLM to generate an answer. However, retrieved documents may sometimes be irrelevant, incomplete, or insufficient to answer a question.

This project addresses these limitations by combining Corrective RAG and Self-RAG into a unified workflow.

The application includes:

- Document ingestion and preprocessing.
- Semantic search using vector embeddings.
- Persistent vector storage with ChromaDB.
- Basic Retrieval-Augmented Generation.
- Short-term conversational memory.
- Long-term user memory.
- Document relevance grading.
- Conditional routing using Corrective RAG.
- Internet search using Tavily.
- Query rewriting for improved search.
- Answer relevance and faithfulness evaluation.
- Automatic answer revision.
- Evidence sufficiency checking.
- Additional web search when evidence is insufficient.
- FastAPI backend.
- Streamlit frontend.
- Real-time response streaming.

---

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Frontend]
    B --> C[FastAPI Backend]
    C --> D[Unified LangGraph Workflow]

    D --> E[Document Retrieval]
    E --> F[ChromaDB]

    F --> G[Document Relevance Grading]
    G --> H{Corrective RAG Router}

    H -->|Correct| I[Relevant Local Documents]
    H -->|Ambiguous| J[Local Documents + Web Search]
    H -->|Incorrect| K[Web Search Only]

    I --> L[Answer Generation]
    J --> L
    K --> L

    L --> M[Self-RAG Evaluation]
    M --> N{Relevant and Faithful?}

    N -->|Yes| O[Final Answer]
    N -->|No| P[Answer Revision]

    P --> M
    M --> Q[Evidence Sufficiency Check]
    Q --> R[Additional Search or Cautious Answer]

    O --> S[Stream Response]
    S --> B

    D <--> T[Short-Term Memory]
    D <--> U[Long-Term Memory]
```

---

## Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| LLM | OpenAI GPT-4o-mini |
| Embedding Model | OpenAI text-embedding-3-small |
| LLM Framework | LangChain |
| Workflow Orchestration | LangGraph |
| Vector Database | ChromaDB |
| Short-Term Memory | LangGraph Checkpointer + SQLite |
| Long-Term Memory | LangGraph Store + SQLite |
| Web Search | Tavily |
| Backend | FastAPI |
| Frontend | Streamlit |
| Response Streaming | Server-Sent Events (SSE) |
| Database | SQLite |

---

## Project Workflow

### 1. Document Ingestion and Preprocessing

The application loads `.vtt` transcript files as its knowledge source.

The ingestion pipeline performs the following operations:

1. Loads transcript files from the raw data directory.
2. Extracts and cleans transcript text.
3. Splits documents into smaller text chunks.
4. Preserves document metadata and source information.
5. Prepares the chunks for embedding generation.

**Initial dataset:**
- 8 VTT transcript files.
- 739 processed document chunks.

### 2. Embedding Generation and Vector Storage

The project uses OpenAI's `text-embedding-3-small` embedding model to convert document chunks into vector representations.

These embeddings are stored persistently in ChromaDB.

Implemented functionality:

- Embedding generation.
- Vector storage.
- Persistent database storage.
- Document metadata preservation.
- Semantic similarity search.

### 3. Basic RAG Implementation

The Basic RAG workflow retrieves relevant document chunks from ChromaDB and passes them to GPT-4o-mini.

The LLM uses the retrieved context to generate an answer to the user's question.

The workflow includes:

- User query processing.
- Document retrieval.
- Context construction.
- LLM-based answer generation.
- Source information retrieval.

### 4. Short-Term Memory

Short-term memory maintains conversational context across multiple messages.

Implemented using LangGraph Checkpointer with SQLite persistence.

Features:

- Stores conversation state.
- Maintains message history.
- Uses conversation/thread IDs.
- Supports loading previous conversations.
- Preserves conversational context across requests.

### 5. Long-Term Memory

Long-term memory allows the assistant to retain useful information from previous interactions.

Implemented using LangGraph Store and SQLite.

Features:

- Extracts useful, non-sensitive information from conversations.
- Stores memories using user-specific namespaces.
- Retrieves previously stored memories.
- Supplies relevant memories during answer generation.
- Implements basic duplicate prevention.

Database: `long_term_memory.sqlite`

### 6. FastAPI Backend

FastAPI provides the backend interface between the frontend and the LangGraph workflow.

Implemented API functionality includes:

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Application information |
| `/health` | GET | Backend health check |
| `/chat/` | POST | Process chat requests |
| `/chat/stream` | POST | Stream generated responses |
| `/history/{thread_id}` | GET | Retrieve conversation history |
| `/conversations/{user_id}` | GET | Retrieve user conversations |
| `/memories/{user_id}` | GET | Retrieve long-term memories |

The backend also manages graph initialization, persistent memory connections, and streaming responses.

### 7. Streamlit Frontend

A ChatGPT-style interface was developed using Streamlit.

Frontend features:

- Interactive chat interface.
- Left sidebar for conversations.
- Create new conversations.
- View recent conversations.
- Load previous conversations.
- Display conversation history.
- Real-time streamed answers.
- Long-term memory viewer.
- Backend health status.
- User-specific conversation management.

The frontend communicates with FastAPI through HTTP requests and streaming connections.

### 8. Corrective RAG (CRAG)

Corrective RAG improves retrieval reliability by evaluating the relevance of retrieved documents before generating an answer.

The application uses an LLM-based document grader to classify retrieved documents into:

- Relevant documents.
- Irrelevant documents.

Based on the grading results, the router selects one of three conditions.

#### Condition 1: Correct

When all retrieved documents are relevant:

- Uses relevant local documents.
- Does not trigger additional internet search.
- Generates an answer using local context.

#### Condition 2: Ambiguous

When some documents are relevant and others are irrelevant:

- Keeps relevant local documents.
- Removes irrelevant documents from the generation context.
- Rewrites the search query.
- Performs additional internet search using Tavily.
- Combines local and internet information.

#### Condition 3: Incorrect

When all retrieved documents are irrelevant, or no documents are retrieved:

- Does not use irrelevant local documents.
- Rewrites the original query.
- Searches the internet using Tavily.
- Generates an answer using web search information.

**Corrective RAG routing:**

```mermaid
flowchart TD
    A[Retrieved Documents] --> B[Document Relevance Grader]
    B --> C{Evaluate Documents}

    C -->|All Relevant| D[Correct]
    C -->|Some Relevant| E[Ambiguous]
    C -->|None Relevant| F[Incorrect]

    D --> G[Use Local Documents]
    E --> H[Local Documents + Internet Search]
    F --> I[Internet Search Only]

    G --> J[Answer Generation]
    H --> J
    I --> J
```

### 9. Internet Search and Query Rewriting

Tavily is integrated to retrieve additional information from the internet when local documents are insufficient.

A query rewriting module improves search queries before sending them to Tavily.

Implemented functionality:

- Search query optimization.
- Tavily internet search.
- Web content extraction.
- Search result title and URL collection.
- Integration of web results into the generation context.

### 10. Self-RAG Implementation

Self-RAG evaluates generated answers to determine whether they are relevant to the user's question and supported by the available context.

Two primary evaluation criteria are used:

**Answer Relevance**

Determines whether the generated answer directly addresses the user's question.

**Faithfulness**

Determines whether the factual claims in the generated answer are supported by the retrieved context.

The Self-RAG workflow follows these steps:

1. Evaluates the generated answer.
2. Checks answer relevance.
3. Checks faithfulness.
4. Generates feedback when the answer fails evaluation.
5. Revises the answer using the original question and available evidence.
6. Evaluates the revised answer again.
7. Limits the number of revision attempts.
8. Checks evidence sufficiency if revision attempts are exhausted.
9. Generates a cautious answer when evidence is sufficient.
10. Performs additional web search when evidence is insufficient.
11. Evaluates the fallback answer.
12. Returns a safe failure response if the final evaluation fails.

### 11. Unified Corrective RAG + Self-RAG

Both architectures are integrated into a single LangGraph workflow.

The combined system works as follows:

1. Retrieves documents from ChromaDB.
2. Grades the retrieved documents.
3. Retrieves relevant long-term memories.
4. Selects the Corrective RAG route.
5. Uses local documents, internet information, or both.
6. Generates an initial answer.
7. Evaluates the answer using Self-RAG.
8. Revises answers that fail evaluation.
9. Checks evidence sufficiency when necessary.
10. Performs additional web search if required.
11. Streams the final validated answer.
12. Updates long-term memory.

The final answer is streamed after Self-RAG validation rather than immediately streaming the initial generated answer.

---

## Project Structure

```text
intelligent-rag-project/
│
├── data/
│   ├── raw/
│   │   └── *.vtt
│   └── processed/
│
├── vectorstore/
│
├── src/
│   ├── ingestion/
│   │
│   ├── rag/
│   │   ├── retriever.py
│   │   ├── generator.py
│   │   ├── graph.py
│   │   ├── grader.py
│   │   ├── router.py
│   │   ├── web_search.py
│   │   ├── query_rewriter.py
│   │   ├── self_rag_grader.py
│   │   ├── self_rag_reviser.py
│   │   ├── self_rag_fallback.py
│   │   └── self_rag_graph.py
│   │
│   ├── memory/
│   │   └── long_term_memory.py
│   │
│   ├── api/
│   │   ├── main.py
│   │   ├── conversation_db.py
│   │   ├── schemas/
│   │   └── routers/
│   │
│   └── config.py
│
├── frontend/
│   └── app.py
│
├── evaluation/
│
├── tests/
│
├── outputs/
│
├── .env
├── .gitignore
├── requirements.txt
├── main.py
└── README.md
```

*Note: The structure above represents the main project modules. Additional test scripts and configuration files may also be present.*

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd intelligent-rag-project
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

Add your API keys:

```env
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Do not commit your `.env` file or expose your API keys on GitHub.

### 5. Add Knowledge Documents

Place your `.vtt` transcript files inside:

```text
data/raw/
```

### 6. Run Document Ingestion

Run the project's ingestion scripts to process transcript files, generate embeddings, and store the documents in ChromaDB.

Use the ingestion scripts provided in the repository.

---

## Running the Application

The application uses two separate terminals.

### Terminal 1: Start FastAPI

```bash
uvicorn src.api.main:app --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

FastAPI Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

### Terminal 2: Start Streamlit

Activate the virtual environment if needed, then run:

```bash
streamlit run frontend/app.py
```

Frontend URL:

```text
http://localhost:8501
```

---

## Current Implementation Status

| Component | Status |
|---|---|
| Project setup | Completed |
| Document ingestion | Completed |
| Text preprocessing and chunking | Completed |
| Embedding generation | Completed |
| ChromaDB integration | Completed |
| Semantic document retrieval | Completed |
| Basic RAG | Completed |
| Short-term memory | Completed |
| Long-term memory | Completed |
| FastAPI backend | Completed |
| Streamlit frontend | Completed |
| Response streaming | Implemented |
| Corrective RAG | Implemented |
| Tavily web search | Implemented |
| Query rewriting | Implemented |
| Self-RAG | Implemented and independently tested |
| Unified Corrective RAG + Self-RAG | Integrated and tested through frontend |

---

## Future Work

The following phase will focus on systematic evaluation and benchmarking of the application.

Planned improvements include:

- Creating a golden evaluation dataset.
- Retrieval quality evaluation.
- Answer quality evaluation.
- Corrective RAG routing evaluation.
- Self-RAG evaluation.
- Response latency measurement.
- Token usage and API cost tracking.
- Reliability and scalability testing.
- Comparison of Basic RAG, Corrective RAG, and the combined architecture.
- Final evaluation reports and visualizations.

---

## Acknowledgements

This project uses the following open-source frameworks and services:

- [LangChain](https://www.langchain.com/)
- [LangGraph](https://www.langchain.com/langgraph)
- [ChromaDB](https://www.trychroma.com/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Streamlit](https://streamlit.io/)
- [OpenAI](https://openai.com/)
- [Tavily](https://tavily.com/)

---

## License

This project is available for educational and research purposes. Add a suitable open-source license, such as MIT, if you want to permit reuse and redistribution.

---

**Project:** Intelligent Hybrid RAG Assistant  
**Architecture:** Basic RAG + Corrective RAG + Self-RAG  
**Status:** Core application implemented; evaluation and benchmarking are planned.
