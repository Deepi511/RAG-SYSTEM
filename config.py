# config.py — Central configuration for the RAG system

from pydantic import BaseModel
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
DOCS_DIR = DATA_DIR / "documents"
METRICS_LOG = DATA_DIR / "metrics_log.json"

# ─── Ollama ───────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "phi3"
OLLAMA_TIMEOUT = 120

# ─── Embeddings ───────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# ─── ChromaDB ─────────────────────────────────────────────────────────────────
CHROMA_COLLECTION_NAME = "rag_documents"

# ─── BM25 ─────────────────────────────────────────────────────────────────────
BM25_TOP_K = 20          # candidates from BM25
VECTOR_TOP_K = 20        # candidates from vector search

# ─── Hybrid Scoring ───────────────────────────────────────────────────────────
HYBRID_ALPHA = 0.5       # weight for BM25
HYBRID_BETA = 0.5        # weight for vector search

# ─── Re-Ranking ───────────────────────────────────────────────────────────────
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_TOP_K = 5         # final top-k docs passed to generation

# ─── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE = 512         # characters per chunk
CHUNK_OVERLAP = 64       # overlap between chunks

# ─── Generation ───────────────────────────────────────────────────────────────
MAX_TOKENS = 1024
TEMPERATURE = 0.1

# ─── Query Router ─────────────────────────────────────────────────────────────
# Adjusts hybrid weights per query type
QUERY_TYPE_WEIGHTS = {
    "factual":    {"alpha": 0.6, "beta": 0.4},   # lean BM25 (exact match)
    "semantic":   {"alpha": 0.3, "beta": 0.7},   # lean vector (meaning)
    "analytical": {"alpha": 0.5, "beta": 0.5},   # balanced
    "unknown":    {"alpha": 0.5, "beta": 0.5},
}


class QueryConfig(BaseModel):
    """Runtime config per query — can be mutated by Query Router Agent."""
    alpha: float = HYBRID_ALPHA
    beta: float = HYBRID_BETA
    bm25_top_k: int = BM25_TOP_K
    vector_top_k: int = VECTOR_TOP_K
    rerank_top_k: int = RERANK_TOP_K
    query_type: str = "unknown"