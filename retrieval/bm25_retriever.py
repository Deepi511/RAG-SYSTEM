# retrieval/bm25_retriever.py
# BM25 sparse retriever using rank-bm25.

from __future__ import annotations
import re
import pickle
from pathlib import Path
from typing import List, Tuple

from rank_bm25 import BM25Okapi
from loguru import logger

from ingestion.document_loader import Document
from config import BM25_TOP_K, DATA_DIR

BM25_INDEX_PATH = DATA_DIR / "bm25_index.pkl"


def _tokenize(text: str) -> List[str]:
    """Lowercase + split on non-alphanumeric, filter short tokens."""
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1]


class BM25Retriever:
    """
    Sparse BM25 retriever. Persists the index to disk so re-indexing is
    only needed when documents change.

    Usage:
        bm25 = BM25Retriever()
        bm25.index(documents)
        results = bm25.search("keyword query", top_k=20)
    """

    def __init__(self, index_path: Path = BM25_INDEX_PATH):
        self.index_path = Path(index_path)
        self.documents: List[Document] = []
        self.bm25: BM25Okapi | None = None
        self._load_index()

    # ─── Persistence ──────────────────────────────────────────────────────────

    def _save_index(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.index_path.with_suffix(".tmp")
        with open(temp_path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "documents": self.documents}, f)
        temp_path.replace(self.index_path)
        logger.debug(f"BM25 index saved to {self.index_path}")

    def _load_index(self) -> None:
        if self.index_path.exists():
            with open(self.index_path, "rb") as f:
                data = pickle.load(f)
            self.bm25 = data["bm25"]
            self.documents = data["documents"]
            logger.success(f"BM25 index loaded: {len(self.documents)} documents.")
        else:
            logger.info("No existing BM25 index found. Run .index() to build one.")

    # ─── Indexing ─────────────────────────────────────────────────────────────

    def index(self, documents: List[Document], append: bool = False) -> None:
        """
        Build or rebuild the BM25 index.

        Args:
            documents: List of Document objects to index.
            append: If True, merge with existing documents; otherwise replace.
        """
        if append and self.documents:
            # deduplicate by doc_id
            existing_ids = {d.doc_id for d in self.documents}
            new_docs = [d for d in documents if d.doc_id not in existing_ids]
            self.documents = self.documents + new_docs
            logger.info(f"Appended {len(new_docs)} new documents. Total: {len(self.documents)}")
        else:
            self.documents = documents

        if not self.documents:
            logger.warning("No documents to index.")
            return

        tokenized_corpus = [_tokenize(d.text) for d in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self._save_index()
        logger.success(f"BM25 index built with {len(self.documents)} documents.")

    # ─── Search ───────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = BM25_TOP_K) -> List[Tuple[Document, float]]:
        """
        Search the BM25 index.

        Returns:
            List of (Document, normalized_bm25_score) tuples, sorted descending.
            Scores are min-max normalized to [0, 1].
        """
        if self.bm25 is None or not self.documents:
            logger.warning("BM25 index is empty. Call .index() first.")
            return []

        tokens = _tokenize(query)
        scores = self.bm25.get_scores(tokens)

        # Min-max normalize scores to [0, 1]
        max_score = float(scores.max()) if scores.max() > 0 else 1.0
        min_score = float(scores.min())
        denom = max_score - min_score if (max_score - min_score) > 0 else 1.0

        top_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            normalized = (float(scores[idx]) - min_score) / denom
            if scores[idx] > 0:  # skip zero-score docs
                results.append((self.documents[idx], normalized))

        return results

    def clear(self) -> None:
        """Clear index from memory and disk."""
        self.documents = []
        self.bm25 = None
        if self.index_path.exists():
            self.index_path.unlink()
        logger.warning("BM25 index cleared.")

    def delete_source(self, source: str) -> int:
        """Remove every chunk belonging to a source and rebuild the index."""
        remaining = [doc for doc in self.documents if doc.source != source]
        removed = len(self.documents) - len(remaining)
        if not removed:
            return 0
        if remaining:
            self.index(remaining, append=False)
        else:
            self.clear()
        return removed
