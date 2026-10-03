# rag_pipeline.py
# Orchestrates all agents in the RAG pipeline.

from __future__ import annotations
import time
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass

from loguru import logger

from config import QueryConfig
from ingestion.document_loader import Document, load_documents
from retrieval.bm25_retriever import BM25Retriever
from retrieval.vector_store import VectorStore
from retrieval.hybrid_retriever import HybridRetriever
from agents.query_router_agent import QueryRouterAgent
from agents.reranker_agent import ReRankerAgent
from agents.answer_generator_agent import AnswerGeneratorAgent, GeneratedAnswer
from agents.evaluation_agent import EvaluationAgent, EvaluationResult
from utils.llm_client import create_llm_client


@dataclass
class PipelineResult:
    """Complete output of one query through the RAG pipeline."""
    query: str
    answer: GeneratedAnswer
    evaluation: EvaluationResult
    config: QueryConfig
    pipeline_latency: float
    metrics_enabled: bool = False

    def print_summary(self):
        print("\n" + "═" * 70)
        print(f"  QUERY : {self.query}")
        print("═" * 70)
        print(f"\n  ANSWER:\n\n{self.answer.answer}")
        print(f"\n  SOURCES:")
        for i, src in enumerate(self.answer.sources, 1):
            print(f"    [Doc {i}] {src['source']}")
            print(f"           \"{src['snippet']}\"")
        print(f"\n  METRICS:")
        r = self.evaluation.retrieval
        g = self.evaluation.generation
        o = self.evaluation.operational
        if self.metrics_enabled:
            print(f"    Retrieval  → P@k={r.precision_at_k:.3f} | Recall={r.recall_at_k:.3f} | MRR={r.mrr:.3f}")
            print(f"    Generation → Faithfulness={g.faithfulness:.3f} | Relevancy={g.answer_relevancy:.3f}")
        print(f"    Ops        → Latency={o.latency_seconds:.2f}s | Tokens≈{o.token_usage}")
        print(f"    Query Type → {self.config.query_type} | α={self.config.alpha}, β={self.config.beta}")
        print("═" * 70 + "\n")


class RAGPipeline:
    """
    Master orchestrator for the full RAG pipeline:

        User Query
             ↓
        Query Router Agent          → classifies query, adjusts weights
             ↓
        Hybrid Retriever            → BM25 + Vector search
             ↓
        Re-Ranking Agent            → Cross-encoder re-scoring
             ↓
        Answer Generator Agent      → Citation-enforced generation
             ↓
        Evaluation Agent            → RAGAS + custom metrics
             ↓
        PipelineResult              → Answer + Sources + Metrics

    Usage:
        pipeline = RAGPipeline()
        pipeline.ingest(["my_doc.pdf", "https://example.com"])
        result = pipeline.query("What is the refund policy?")
        result.print_summary()
    """

    def __init__(self, evaluate: bool = False, cache_dir: Path | None = None):
        logger.info("Initializing RAG Pipeline...")

        # ── LLM ───────────────────────────────────────────────────────────────
        self.llm = create_llm_client()

        # ── Retrieval ─────────────────────────────────────────────────────────
        self.vector_store = VectorStore(persist_dir=cache_dir / "chroma_db") if cache_dir else VectorStore()
        self.bm25 = BM25Retriever(index_path=cache_dir / "bm25_index.pkl") if cache_dir else BM25Retriever()
        self.hybrid_retriever = HybridRetriever(self.bm25, self.vector_store)

        # ── Agents ────────────────────────────────────────────────────────────
        self.router = QueryRouterAgent(self.llm)
        self.reranker = ReRankerAgent()
        self.generator = AnswerGeneratorAgent(self.llm, check_citations=True)
        self.evaluator = EvaluationAgent(use_ragas=True) if evaluate else None

        self._evaluate = evaluate
        logger.success("RAG Pipeline ready!")

    # ─── Ingestion ────────────────────────────────────────────────────────────

    def ingest(self, sources: List[str], chunk_size: int = 512, overlap: int = 64) -> int:
        """
        Load and index documents from files/URLs.

        Args:
            sources: List of file paths (.pdf, .md, .txt) or http URLs.
            chunk_size: Characters per chunk.
            overlap: Overlap between chunks.

        Returns:
            Number of document chunks indexed.
        """
        logger.info(f"Ingesting {len(sources)} source(s)...")
        documents = load_documents(sources, chunk_size=chunk_size, overlap=overlap)

        if not documents:
            logger.warning("No documents loaded. Check your source paths.")
            return 0

        # Replace previous versions of these sources so changed files and URLs
        # do not leave stale chunks in the indexes.
        for source in {doc.source for doc in documents}:
            self.hybrid_retriever.delete_source(source)
        self.hybrid_retriever.add_documents(documents)
        logger.success(f"Ingested and indexed {len(documents)} document chunks.")
        return len(documents)

    def ingest_documents(self, documents: List[Document]) -> None:
        """Directly index pre-loaded Document objects."""
        self.hybrid_retriever.add_documents(documents)

    def list_sources(self) -> List[dict]:
        """List indexed sources with chunk counts."""
        return self.hybrid_retriever.list_sources()

    def delete_source(self, source: str) -> int:
        """Remove a source from both retrieval indexes."""
        return self.hybrid_retriever.delete_source(source)

    # ─── Query ────────────────────────────────────────────────────────────────

    def query(self, user_query: str) -> PipelineResult:
        """
        Run a user query through the full RAG pipeline.

        Args:
            user_query: Natural language question.

        Returns:
            PipelineResult with answer, sources, and evaluation metrics.
        """
        t_start = time.time()

        # ── Step 1: Query Router ───────────────────────────────────────────────
        logger.info("─" * 50)
        logger.info(f"[1/5] Query Router: '{user_query[:60]}'")
        config = self.router.route(user_query)

        # ── Step 2: Hybrid Retrieval ───────────────────────────────────────────
        logger.info("[2/5] Hybrid Retrieval (BM25 + Vector)...")
        candidates = self.hybrid_retriever.search(user_query, config)

        # ── Step 3: Re-Ranking ────────────────────────────────────────────────
        logger.info("[3/5] Re-Ranking with cross-encoder...")
        reranked = self.reranker.rerank(
            user_query, candidates, top_k=config.rerank_top_k
        )

        # ── Step 4: Answer Generation ─────────────────────────────────────────
        logger.info("[4/5] Generating answer with citations...")
        answer_obj = self.generator.generate(
            user_query, reranked, query_type=config.query_type
        )

        # ── Step 5: Evaluation ────────────────────────────────────────────────
        latency = time.time() - t_start
        if self._evaluate and self.evaluator:
            logger.info("[5/5] Running evaluation...")
            eval_result = self.evaluator.evaluate(answer_obj, latency_seconds=latency)
        else:
            from agents.evaluation_agent import EvaluationResult, OperationalMetrics
            eval_result = EvaluationResult(
                query=user_query,
                operational=OperationalMetrics(
                    latency_seconds=round(latency, 3),
                    token_usage=answer_obj.token_estimate,
                    query_type=config.query_type,
                ),
            )

        return PipelineResult(
            query=user_query,
            answer=answer_obj,
            evaluation=eval_result,
            config=config,
            pipeline_latency=round(latency, 3),
            metrics_enabled=self._evaluate,
        )

    def get_metrics_summary(self) -> dict:
        """Return aggregated metrics across all queries."""
        if self.evaluator:
            return self.evaluator.aggregate_metrics()
        return {}
