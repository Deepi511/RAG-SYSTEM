# retrieval/vector_store.py
# ChromaDB-backed vector store with sentence-transformers embeddings.

from __future__ import annotations
from typing import List, Tuple, Optional
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from loguru import logger

from ingestion.document_loader import Document
from config import (
    CHROMA_DIR, CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL, EMBEDDING_REVISION, VECTOR_TOP_K,
)


class VectorStore:
    """
    Wraps ChromaDB for persistent vector storage and semantic search.

    Usage:
        store = VectorStore()
        store.add_documents(docs)
        results = store.search("what is retrieval augmented generation?", top_k=10)
    """

    def __init__(
        self,
        persist_dir: str | Path = CHROMA_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
    ):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info(f"Loading embedding model: {embedding_model}")
        revision = EMBEDDING_REVISION if embedding_model == EMBEDDING_MODEL else None
        self.embedder = SentenceTransformer(embedding_model, revision=revision)
        logger.success(f"VectorStore ready. Collection '{collection_name}' has {self.collection.count()} docs.")

    # ─── Indexing ─────────────────────────────────────────────────────────────

    def add_documents(self, documents: List[Document], batch_size: int = 64) -> None:
        """Embed and upsert documents into ChromaDB by document ID."""
        if not documents:
            logger.warning("No documents to add.")
            return

        logger.info(f"Indexing {len(documents)} documents in batches of {batch_size}...")

        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            texts = [d.text for d in batch]
            embeddings = self.embedder.encode(texts, show_progress_bar=False).tolist()

            self.collection.upsert(
                ids=[d.doc_id for d in batch],
                documents=texts,
                embeddings=embeddings,
                metadatas=[{**d.metadata, "source": d.source, "source_type": d.source_type} for d in batch],
            )
            logger.debug(f"  Upserted batch {i // batch_size + 1}")

        logger.success(f"Indexed {len(documents)} documents. Total in store: {self.collection.count()}")

    def clear(self) -> None:
        """Delete all documents from the collection."""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning("Vector store cleared.")

    # ─── Search ───────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = VECTOR_TOP_K,
        where: Optional[dict] = None,
    ) -> List[Tuple[Document, float]]:
        """
        Semantic search over the vector store.

        Returns:
            List of (Document, cosine_similarity_score) tuples, sorted descending.
        """
        if self.collection.count() == 0 or top_k <= 0:
            return []

        query_embedding = self.embedder.encode([query], show_progress_bar=False).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, self.collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        docs_and_scores: List[Tuple[Document, float]] = []
        ids = results["ids"][0]
        texts = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]   # cosine distance (0=identical, 2=opposite)

        for doc_id, text, meta, dist in zip(ids, texts, metadatas, distances):
            similarity = 1 - (dist / 2)       # convert cosine distance → similarity [0,1]
            doc = Document(
                doc_id=doc_id,
                text=text,
                source=meta.get("source", ""),
                source_type=meta.get("source_type", ""),
                metadata=meta,
            )
            docs_and_scores.append((doc, float(similarity)))

        docs_and_scores.sort(key=lambda x: x[1], reverse=True)
        return docs_and_scores

    def count(self) -> int:
        return self.collection.count()

    def delete_source(self, source: str) -> None:
        """Remove all chunks for one source from the vector collection."""
        self.collection.delete(where={"source": source})
