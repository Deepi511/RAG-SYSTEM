# retrieval/hybrid_retriever.py
# Combines BM25 sparse + ChromaDB dense retrieval with configurable alpha/beta weights.

from __future__ import annotations
from typing import List, Tuple, Dict
from collections import defaultdict

from loguru import logger

from ingestion.document_loader import Document
from retrieval.bm25_retriever import BM25Retriever
from retrieval.vector_store import VectorStore
from config import QueryConfig


class HybridRetriever:
    """
    Fuses BM25 and vector search scores:

        final_score = alpha * bm25_score + beta * vector_score

    Both scores are pre-normalized to [0,1] before fusion.
    Deduplication is by doc_id (union of both result sets).

    Usage:
        retriever = HybridRetriever(bm25, vector_store)
        results = retriever.search("my query", config)
    """

    def __init__(self, bm25: BM25Retriever, vector_store: VectorStore):
        self.bm25 = bm25
        self.vector_store = vector_store

    def search(
        self,
        query: str,
        config: QueryConfig,
    ) -> List[Tuple[Document, float, Dict]]:
        """
        Perform hybrid retrieval.

        Args:
            query: User query string.
            config: Runtime config (alpha, beta, top_k values).

        Returns:
            List of (Document, hybrid_score, score_breakdown) tuples,
            sorted by hybrid_score descending.
            score_breakdown = {"bm25": float, "vector": float, "hybrid": float}
        """
        alpha = config.alpha
        beta = config.beta

        # ── Sparse ──────────────────────────────────────────────────────────
        bm25_results: Dict[str, Tuple[Document, float]] = {}
        for doc, score in self.bm25.search(query, top_k=config.bm25_top_k):
            bm25_results[doc.doc_id] = (doc, score)

        # ── Dense ────────────────────────────────────────────────────────────
        vector_results: Dict[str, Tuple[Document, float]] = {}
        for doc, score in self.vector_store.search(query, top_k=config.vector_top_k):
            vector_results[doc.doc_id] = (doc, score)

        # ── Fusion ───────────────────────────────────────────────────────────
        all_ids = set(bm25_results.keys()) | set(vector_results.keys())
        fused: List[Tuple[Document, float, Dict]] = []

        for doc_id in all_ids:
            bm25_score = bm25_results[doc_id][1] if doc_id in bm25_results else 0.0
            vector_score = vector_results[doc_id][1] if doc_id in vector_results else 0.0
            hybrid_score = alpha * bm25_score + beta * vector_score

            doc = (
                bm25_results[doc_id][0]
                if doc_id in bm25_results
                else vector_results[doc_id][0]
            )
            fused.append((
                doc,
                hybrid_score,
                {"bm25": round(bm25_score, 4), "vector": round(vector_score, 4), "hybrid": round(hybrid_score, 4)},
            ))

        fused.sort(key=lambda x: x[1], reverse=True)

        logger.info(
            f"Hybrid retrieval → BM25: {len(bm25_results)} | "
            f"Vector: {len(vector_results)} | "
            f"Union: {len(fused)} | α={alpha}, β={beta}"
        )
        return fused

    def add_documents(self, documents: List[Document]) -> None:
        """Index documents into both BM25 and vector store."""
        self.vector_store.add_documents(documents)
        self.bm25.index(documents, append=True)

    def index_documents(self, documents: List[Document]) -> None:
        """Full re-index (replaces existing)."""
        self.vector_store.clear()
        self.vector_store.add_documents(documents)
        self.bm25.index(documents, append=False)

    def delete_source(self, source: str) -> int:
        """Delete a source from both indexes."""
        count = sum(doc.source == source for doc in self.bm25.documents)
        if count:
            self.vector_store.delete_source(source)
            self.bm25.delete_source(source)
        return count

    def list_sources(self) -> List[dict]:
        """Return indexed sources and their chunk counts."""
        sources: Dict[str, dict] = {}
        for doc in self.bm25.documents:
            item = sources.setdefault(doc.source, {
                "source": doc.source,
                "source_type": doc.source_type,
                "chunks": 0,
            })
            item["chunks"] += 1
        return sorted(sources.values(), key=lambda item: item["source"].lower())
