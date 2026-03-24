# 🔍 Hybrid-Agentic RAG System

A sophisticated, multi-agent Retrieval-Augmented Generation (RAG) pipeline designed for high-accuracy, verifiable document analysis. This system isn't just a simple PDF-chat; it uses a multi-stage, agentic process to optimize retrieval, filter context, and ensure grounded answers.

---

## ✨ Key Features

-   **🤖 Multi-Agent Orchestration**: Specialized agents for query routing, re-ranking, and answer generation.
-   **🔎 Hybrid Retrieval**: Combines **Semantic Search** (Vector Store) and **Keyword Search** (BM25) to find both conceptual and exact-match information.
-   **⚖️ Dynamic Query Routing**: An agent classifies the user intent (Factual, Semantic, or Analytical) and adjusts retrieval weights on-the-fly.
-   **🎯 Cross-Encoder Re-Ranking**: Uses a secondary model to re-score retrieval candidates, significantly reducing noise and improving LLM focus.
-   **📜 Citation-Enforced Generation**: Answers are strictly grounded in the provided documents with automatic source attribution.
-   **📊 Visual Metrics Dashboard**: Built-in Streamlit dashboard to monitor RAG performance (Faithfulness, Relevancy, Latency) using the **RAGAS framework**.

---

## 🏗️ Architecture

```mermaid
graph TD
    UserQuery[User Query] --> Router[Query Router Agent]
    Router -->|Determines Weights| Hybrid[Hybrid Retriever]
    
    subgraph Retrieval
        Hybrid --> BM25[BM25 Index]
        Hybrid --> Vector[Vector Store - ChromaDB]
    end
    
    BM25 --> Candidates[Candidate Snippets]
    Vector --> Candidates
    
    Candidates --> Reranker[Re-Ranking Agent - Cross-Encoder]
    Reranker -->|Top K Results| Generator[Answer Generator Agent]
    
    Generator -->|With Citations| Evaluation[Evaluation Agent - RAGAS]
    Evaluation -->|Metrics Log| Dashboard[Streamlit Dashboard]
    Evaluation -->|Final Answer| UserResult[Answer + Sources]
```

---

## 🛠️ Tech Stack

-   **LLM Engine:** [Ollama](https://ollama.com/) (Local-first execution)
-   **Vector Database:** [ChromaDB](https://www.trychroma.com/)
-   **Search Algorithms:** Rank-BM25 + Cosine Similarity
-   **Models:** 
    -   LLM: `Phi-3` / `Llama-3.1`
    -   Embeddings: `all-MiniLM-L6-v2`
    -   Reranker: `ms-marco-MiniLM-L-6-v2`
-   **Frameworks:** RAGAS, Pydantic, Streamlit, Loguru

---

## 🚀 Quick Start

### 1. Prerequisites
-   Python 3.10+
-   [Ollama](https://ollama.com/) installed and running.
-   Pull the required models:
    ```bash
    ollama pull phi3
    ```

### 2. Installation
Clone the repository and install dependencies:
```bash
git clone <your-repo-url>
cd RAG_SYSTEM
python -m venv venv
source venv/bin/activate  # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 3. Usage

#### 📥 Ingest Documents
Process PDFs, Markdown, or Web URLs:
```bash
python main.py ingest --sources "path/to/docs" "https://example.com"
```

#### ❓ Query the System
Ask questions in the terminal:
```bash
python main.py query --question "What is the return policy?"
```

#### 📊 Launch Dashboard
Monitor performance visually:
```bash
python main.py dashboard
```

---

## 📈 Evaluation Metrics
The system tracks several key performance indicators (KPIs) via **RAGAS**:
-   **Faithfulness**: Does the answer only contain information found in the context?
-   **Answer Relevancy**: Is the answer helpful and relevant to the user's question?
-   **P@k (Precision at k)**: How many of the top retrieved snippets were actually useful?

---

## 📄 License
MIT License - See [LICENSE](LICENSE) for details. (Optional)
