# agents/reranker_agent.py
# Cross-encoder re-ranking agent. Takes candidate documents and re-scores
# each (query, document) pair jointly for higher precision.

from __future__ import annotations
from typing import List, Tuple, Dict

from loguru import logger

from ingestion.document_loader import Document
from config import CROSS_ENCODER_MODEL, CROSS_ENCODER_REVISION, RERANK_TOP_K


class ReRankerAgent:
    """
    Uses a cross-encoder to re-rank candidate documents.

    Unlike bi-encoders (which embed query and doc independently),
    cross-encoders take (query, doc) as a single input → higher precision.

    Model: cross-encoder/ms-marco-MiniLM-L-6-v2
    - ~90MB, runs on CPU
    - Trained on MS MARCO passage ranking
    """

    def __init__(self, model_name: str = CROSS_ENCODER_MODEL):
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading cross-encoder: {model_name}")
        revision = CROSS_ENCODER_REVISION if model_name == CROSS_ENCODER_MODEL else None
        self.model = CrossEncoder(model_name, max_length=512, revision=revision)
        logger.success("Re-Ranker Agent ready.")

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Document, float, Dict]],
        top_k: int = RERANK_TOP_K,
    ) -> List[Tuple[Document, float, Dict]]:
        """
        Re-rank candidate documents using cross-encoder scoring.

        Args:
            query: Original user query.
            candidates: Output from HybridRetriever — list of (doc, hybrid_score, breakdown).
            top_k: Number of top documents to return after re-ranking.

        Returns:
            Top-k list of (Document, cross_encoder_score, score_breakdown).
            score_breakdown now includes "rerank_score".
        """
        if not candidates:
            logger.warning("No candidates to re-rank.")
            return []

        # Build (query, doc_text) pairs for cross-encoder
        pairs = [(query, doc.text) for doc, _, _ in candidates]

        logger.info(f"Re-ranking {len(pairs)} candidates with cross-encoder...")
        scores = self.model.predict(pairs, show_progress_bar=False)

        # Attach cross-encoder scores
        scored = []
        for (doc, hybrid_score, breakdown), ce_score in zip(candidates, scores):
            breakdown = {**breakdown, "rerank_score": round(float(ce_score), 4)}
            scored.append((doc, float(ce_score), breakdown))

        # Sort by cross-encoder score descending
        scored.sort(key=lambda x: x[1], reverse=True)
        top_k_results = scored[:top_k]

        logger.success(
            f"Re-ranking complete. Top-{top_k} selected. "
            f"Best score: {top_k_results[0][1]:.4f}" if top_k_results else "No results."
        )
        return top_k_results

    def format_context(self, reranked: List[Tuple[Document, float, Dict]]) -> str:
        """
        Format re-ranked documents into a numbered context string for the LLM.

        Returns:
            Multi-line string like:
            [Doc 1] (source: foo.pdf, score: 0.92)
            <text>

            [Doc 2] ...
        """
        parts = []
        for i, (doc, score, breakdown) in enumerate(reranked, 1):
            source = doc.source
            parts.append(
                f"[Doc {i}] (source: {source}, relevance: {score:.3f})\n{doc.text}"
            )
        return "\n\n".join(parts)
