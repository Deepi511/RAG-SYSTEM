# agents/query_router_agent.py
# Classifies the user query and adjusts hybrid retrieval weights accordingly.

from __future__ import annotations
from loguru import logger

from utils.ollama_client import OllamaClient
from config import QUERY_TYPE_WEIGHTS, QueryConfig


ROUTER_SYSTEM_PROMPT = """You are a query classifier for a RAG (Retrieval-Augmented Generation) system.

Classify the user query into exactly ONE of these categories:

- factual    → Looking for a specific fact, number, date, name, or exact term
               (e.g., "What is the capital of France?", "What is the price?")
- semantic   → Conceptual, thematic, or paraphrased question needing understanding
               (e.g., "How does photosynthesis work?", "Explain the benefits of...")
- analytical → Multi-step reasoning, comparison, evaluation
               (e.g., "Compare X and Y", "What are the pros and cons?", "Why did...")
- unknown    → Cannot classify

Respond with ONLY the category name. Nothing else. No explanation.
Examples:
Query: "What year was the company founded?" → factual
Query: "Why is climate change accelerating?" → analytical
Query: "How does BERT understand context?" → semantic
"""


class QueryRouterAgent:
    """
    Agent 1: Query Router

    - Classifies query type using the LLM
    - Adjusts hybrid alpha/beta weights per query type
    - Returns a populated QueryConfig for the rest of the pipeline

    Query types and their retrieval strategy:
        factual    → lean BM25 (exact keyword match matters more)
        semantic   → lean vector (meaning matters more)
        analytical → balanced hybrid
        unknown    → balanced hybrid (default)
    """

    def __init__(self, llm: OllamaClient):
        self.llm = llm

    def route(self, query: str) -> QueryConfig:
        """
        Classify the query and return a runtime QueryConfig.

        Args:
            query: Raw user query string.

        Returns:
            QueryConfig with adjusted alpha, beta, and query_type set.
        """
        try:
            messages = [{"role": "user", "content": f"Query: {query}"}]
            response = self.llm.chat(
                messages=messages,
                system=ROUTER_SYSTEM_PROMPT,
                temperature=0.0,  # deterministic classification
                max_tokens=10,
            )
            query_type = response.strip().lower()

            if query_type not in QUERY_TYPE_WEIGHTS:
                logger.warning(f"Unexpected query type '{query_type}', defaulting to 'unknown'.")
                query_type = "unknown"

        except Exception as e:
            logger.error(f"Query Router failed: {e}. Defaulting to 'unknown'.")
            query_type = "unknown"

        weights = QUERY_TYPE_WEIGHTS[query_type]
        config = QueryConfig(
            alpha=weights["alpha"],
            beta=weights["beta"],
            query_type=query_type,
        )

        logger.info(
            f"Query Router → type='{query_type}' | "
            f"α(BM25)={config.alpha}, β(vector)={config.beta}"
        )
        return config