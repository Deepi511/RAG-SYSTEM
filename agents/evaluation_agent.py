# agents/evaluation_agent.py
# Evaluation Agent: computes retrieval + generation metrics using RAGAS + custom scorers.

from __future__ import annotations
import time
import json
from dataclasses import dataclass, field, asdict
from typing import List, Optional
from pathlib import Path

from loguru import logger

from agents.answer_generator_agent import GeneratedAnswer
from config import METRICS_LOG, RERANK_TOP_K


# ─── Metrics Data Model ───────────────────────────────────────────────────────

@dataclass
class RetrievalMetrics:
    """Retrieval quality metrics."""
    precision_at_k: float = 0.0          # fraction of top-k docs that are relevant
    recall_at_k: float = 0.0             # fraction of relevant docs retrieved
    mrr: float = 0.0                     # mean reciprocal rank
    num_docs_retrieved: int = 0

@dataclass
class GenerationMetrics:
    """Generation quality metrics (RAGAS-based)."""
    faithfulness: float = 0.0            # 0-1: is answer grounded in context?
    answer_relevancy: float = 0.0        # 0-1: does answer address the question?
    context_utilization: float = 0.0     # 0-1: how much of context is used?
    citation_compliance: bool = True

@dataclass
class OperationalMetrics:
    """Latency, cost, and token metrics."""
    latency_seconds: float = 0.0
    token_usage: int = 0
    estimated_cost_usd: float = 0.0      # Ollama is free; placeholder for cloud models
    query_type: str = "unknown"

@dataclass
class EvaluationResult:
    """Aggregated evaluation result for one query."""
    query: str
    retrieval: RetrievalMetrics = field(default_factory=RetrievalMetrics)
    generation: GenerationMetrics = field(default_factory=GenerationMetrics)
    operational: OperationalMetrics = field(default_factory=OperationalMetrics)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "retrieval": asdict(self.retrieval),
            "generation": asdict(self.generation),
            "operational": asdict(self.operational),
            "timestamp": self.timestamp,
        }


# ─── Agent ────────────────────────────────────────────────────────────────────

class EvaluationAgent:
    """
    Agent 5: Evaluation Agent

    Computes:
    - Retrieval Metrics: Precision@k, Recall@k, MRR
    - Generation Metrics: Faithfulness, Answer Relevancy, Context Utilization (RAGAS)
    - Operational Metrics: Latency, Token Usage

    RAGAS notes:
    - Full RAGAS requires an LLM judge. We use Ollama-compatible setup.
    - For quick eval without ground truth, we use RAGAS reference-free metrics.
    """

    def __init__(
        self,
        use_ragas: bool = True,
        metrics_log_path: Path = METRICS_LOG,
        ollama_base_url: str = "http://localhost:11434",
        ollama_model: str = "llama3.1:8b",
    ):
        self.use_ragas = use_ragas
        self.metrics_log_path = Path(metrics_log_path)
        self.metrics_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model
        self._ragas_ready = False

        if use_ragas:
            self._init_ragas()

    def _init_ragas(self) -> None:
        """Initialize RAGAS with Ollama as the LLM judge."""
        try:
            from ragas.metrics import faithfulness, answer_relevancy
            from ragas.llms import LangchainLLMWrapper
            from langchain_community.llms import Ollama as LangchainOllama
            from langchain_community.embeddings import OllamaEmbeddings

            llm = LangchainOllama(
                base_url=self.ollama_base_url,
                model=self.ollama_model,
                temperature=0.0,
            )
            embeddings = OllamaEmbeddings(
                base_url=self.ollama_base_url,
                model=self.ollama_model,
            )
            wrapped_llm = LangchainLLMWrapper(llm)

            self.ragas_faithfulness = faithfulness
            self.ragas_answer_relevancy = answer_relevancy
            self.ragas_faithfulness.llm = wrapped_llm
            self.ragas_answer_relevancy.llm = wrapped_llm
            self.ragas_answer_relevancy.embeddings = embeddings

            self._ragas_ready = True
            logger.success("RAGAS initialized with Ollama LLM judge.")
        except ImportError as e:
            logger.warning(f"RAGAS import failed: {e}. Falling back to heuristic metrics.")
            self._ragas_ready = False
        except Exception as e:
            logger.warning(f"RAGAS init error: {e}. Falling back to heuristic metrics.")
            self._ragas_ready = False

    # ─── Retrieval Metrics ────────────────────────────────────────────────────

    def _compute_retrieval_metrics(
        self,
        retrieved_docs,
        relevance_threshold: float = 0.3,
    ) -> RetrievalMetrics:
        """
        Compute Precision@k, Recall@k, MRR using rerank scores as relevance proxy.
        (Without labeled ground truth, we use score threshold as a relevance signal.)
        """
        if not retrieved_docs:
            return RetrievalMetrics()

        scores = [score for _, score in retrieved_docs]
        k = len(scores)

        # Binary relevance: score above threshold = relevant
        relevant = [1 if s >= relevance_threshold else 0 for s in scores]
        num_relevant = sum(relevant)

        precision_at_k = num_relevant / k if k > 0 else 0.0
        # Without full corpus, recall approximation: relevant / (relevant + marginally relevant)
        recall_at_k = num_relevant / max(num_relevant + 1, 1)

        # MRR: reciprocal rank of first relevant doc
        mrr = 0.0
        for rank, rel in enumerate(relevant, 1):
            if rel:
                mrr = 1.0 / rank
                break

        return RetrievalMetrics(
            precision_at_k=round(precision_at_k, 4),
            recall_at_k=round(recall_at_k, 4),
            mrr=round(mrr, 4),
            num_docs_retrieved=k,
        )

    # ─── Generation Metrics ───────────────────────────────────────────────────

    def _compute_ragas_metrics(self, answer_obj: GeneratedAnswer) -> GenerationMetrics:
        """Run RAGAS faithfulness + answer relevancy."""
        try:
            from datasets import Dataset
            import asyncio

            contexts = [doc.text for doc, _ in answer_obj.context_docs]
            data = {
                "question": [answer_obj.query],
                "answer": [answer_obj.answer],
                "contexts": [contexts],
            }
            dataset = Dataset.from_dict(data)

            # RAGAS async evaluation
            loop = asyncio.new_event_loop()

            async def _eval():
                f_score = await self.ragas_faithfulness.ascore(dataset[0])
                a_score = await self.ragas_answer_relevancy.ascore(dataset[0])
                return f_score, a_score

            f_score, a_score = loop.run_until_complete(_eval())
            loop.close()

            # Context utilization: fraction of context words appearing in answer
            all_context = " ".join(contexts).lower().split()
            answer_words = set(answer_obj.answer.lower().split())
            context_set = set(all_context)
            overlap = len(answer_words & context_set)
            ctx_util = overlap / max(len(context_set), 1)

            return GenerationMetrics(
                faithfulness=round(float(f_score) if f_score else 0.0, 4),
                answer_relevancy=round(float(a_score) if a_score else 0.0, 4),
                context_utilization=round(min(ctx_util * 3, 1.0), 4),  # scale up
                citation_compliance=answer_obj.citation_compliant,
            )
        except Exception as e:
            logger.warning(f"RAGAS scoring failed: {e}. Using heuristic fallback.")
            return self._heuristic_generation_metrics(answer_obj)

    def _heuristic_generation_metrics(self, answer_obj: GeneratedAnswer) -> GenerationMetrics:
        """
        Fallback heuristic metrics (no external LLM judge needed).
        - Faithfulness: fraction of answer sentences that reference [Doc N]
        - Answer Relevancy: query word overlap with answer
        - Context Utilization: overlap between context and answer words
        """
        import re

        answer = answer_obj.answer
        sentences = [s.strip() for s in re.split(r"[.!?]", answer) if s.strip()]

        # Faithfulness: sentences with citations / total sentences
        cited = sum(1 for s in sentences if re.search(r"\[Doc \d+\]", s))
        faithfulness = cited / max(len(sentences), 1) if answer_obj.is_sufficient else 1.0

        # Answer relevancy: query term overlap
        query_words = set(answer_obj.query.lower().split())
        answer_words = set(answer.lower().split())
        relevancy = len(query_words & answer_words) / max(len(query_words), 1)
        relevancy = min(relevancy * 2, 1.0)  # scale

        # Context utilization
        if answer_obj.context_docs:
            contexts = " ".join(d.text for d, _ in answer_obj.context_docs).lower().split()
            ctx_set = set(contexts)
            overlap = len(answer_words & ctx_set)
            ctx_util = min((overlap / max(len(ctx_set), 1)) * 10, 1.0)
        else:
            ctx_util = 0.0

        return GenerationMetrics(
            faithfulness=round(faithfulness, 4),
            answer_relevancy=round(relevancy, 4),
            context_utilization=round(ctx_util, 4),
            citation_compliance=answer_obj.citation_compliant,
        )

    # ─── Main Evaluation ──────────────────────────────────────────────────────

    def evaluate(
        self,
        answer_obj: GeneratedAnswer,
        latency_seconds: float = 0.0,
    ) -> EvaluationResult:
        """
        Full evaluation pipeline for a single query.

        Args:
            answer_obj: GeneratedAnswer from AnswerGeneratorAgent.
            latency_seconds: Total wall-clock time for the query.

        Returns:
            EvaluationResult with all metric categories populated.
        """
        logger.info(f"Evaluating query: '{answer_obj.query[:60]}...'")

        # Retrieval
        retrieval_metrics = self._compute_retrieval_metrics(answer_obj.context_docs)

        # Generation
        if self._ragas_ready and answer_obj.is_sufficient:
            generation_metrics = self._compute_ragas_metrics(answer_obj)
        else:
            generation_metrics = self._heuristic_generation_metrics(answer_obj)

        # Operational
        operational_metrics = OperationalMetrics(
            latency_seconds=round(latency_seconds, 3),
            token_usage=answer_obj.token_estimate,
            estimated_cost_usd=0.0,  # Ollama = free
            query_type=answer_obj.query_type,
        )

        result = EvaluationResult(
            query=answer_obj.query,
            retrieval=retrieval_metrics,
            generation=generation_metrics,
            operational=operational_metrics,
        )

        self._log_metrics(result)

        logger.success(
            f"Eval → Faithfulness={generation_metrics.faithfulness:.3f} | "
            f"Relevancy={generation_metrics.answer_relevancy:.3f} | "
            f"P@k={retrieval_metrics.precision_at_k:.3f} | "
            f"Latency={latency_seconds:.2f}s"
        )
        return result

    # ─── Logging ──────────────────────────────────────────────────────────────

    def _log_metrics(self, result: EvaluationResult) -> None:
        """Append metrics to the JSON log file."""
        logs = []
        if self.metrics_log_path.exists():
            try:
                with open(self.metrics_log_path) as f:
                    logs = json.load(f)
            except Exception:
                logs = []
        logs.append(result.to_dict())
        with open(self.metrics_log_path, "w") as f:
            json.dump(logs, f, indent=2)

    def load_metrics_history(self) -> List[dict]:
        """Load all logged metrics."""
        if not self.metrics_log_path.exists():
            return []
        try:
            with open(self.metrics_log_path) as f:
                return json.load(f)
        except Exception:
            return []

    def aggregate_metrics(self) -> dict:
        """Compute averages across all logged queries."""
        history = self.load_metrics_history()
        if not history:
            return {}

        def avg(key_path):
            vals = []
            for h in history:
                obj = h
                for k in key_path:
                    obj = obj.get(k, {})
                if isinstance(obj, (int, float)):
                    vals.append(obj)
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        return {
            "total_queries": len(history),
            "retrieval": {
                "avg_precision_at_k": avg(["retrieval", "precision_at_k"]),
                "avg_recall_at_k": avg(["retrieval", "recall_at_k"]),
                "avg_mrr": avg(["retrieval", "mrr"]),
            },
            "generation": {
                "avg_faithfulness": avg(["generation", "faithfulness"]),
                "avg_answer_relevancy": avg(["generation", "answer_relevancy"]),
                "avg_context_utilization": avg(["generation", "context_utilization"]),
            },
            "operational": {
                "avg_latency_seconds": avg(["operational", "latency_seconds"]),
                "avg_token_usage": avg(["operational", "token_usage"]),
                "total_tokens": sum(
                    h.get("operational", {}).get("token_usage", 0) for h in history
                ),
            },
        }