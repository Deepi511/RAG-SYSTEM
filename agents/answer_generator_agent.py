# agents/answer_generator_agent.py
# Generates grounded answers with mandatory citation enforcement.

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict

from loguru import logger

from utils.ollama_client import OllamaClient
from ingestion.document_loader import Document


# ─── Prompts ──────────────────────────────────────────────────────────────────

ANSWER_SYSTEM_PROMPT = """You are a precise, factual assistant that answers questions strictly based on provided documents.

CITATION RULES (mandatory):
1. Every factual claim MUST be followed by its source citation like [Doc 1], [Doc 2], etc.
2. You may cite multiple documents for the same claim: [Doc 1][Doc 3]
3. Do NOT add information from your own training knowledge.
4. If the answer cannot be found in the provided documents, respond exactly with:
   "INSUFFICIENT INFORMATION: The provided documents do not contain enough information to answer this question."
5. Be concise and direct. Do not repeat the question.
6. Structure your answer in clear paragraphs. Use bullet points only if listing items.

EXAMPLE FORMAT:
The company was founded in 1994 [Doc 2]. It currently operates in 45 countries [Doc 1][Doc 4].
Revenue grew by 23% last year [Doc 3].
"""

CITATION_CHECK_SYSTEM_PROMPT = """You are a citation auditor for a RAG system.

Check the following answer for citation compliance:
1. Does every factual claim have a [Doc N] citation?
2. Are there any claims without citations?

If compliant, respond: "COMPLIANT"
If not compliant, respond: "NON_COMPLIANT: <brief reason>"

Be strict. Any factual statement without a [Doc N] tag is a violation.
"""


# ─── Data Model ───────────────────────────────────────────────────────────────

@dataclass
class GeneratedAnswer:
    """Complete answer package from the generation agent."""
    query: str
    answer: str
    sources: List[Dict]                          # [{doc_id, source, text_snippet, score}]
    context_docs: List[Tuple[Document, float]]   # raw (doc, score) for eval
    is_sufficient: bool = True                   # False if "INSUFFICIENT INFORMATION"
    citation_compliant: bool = True
    token_estimate: int = 0
    query_type: str = "unknown"
    metadata: dict = field(default_factory=dict)

    def formatted_sources(self) -> str:
        lines = []
        for i, src in enumerate(self.sources, 1):
            lines.append(f"  [Doc {i}] {src['source']} — \"{src['snippet']}\"")
        return "\n".join(lines)

    def __str__(self):
        suffix = "\n\nSources:\n" + self.formatted_sources() if self.sources else ""
        return f"{self.answer}{suffix}"


# ─── Agent ────────────────────────────────────────────────────────────────────

class AnswerGeneratorAgent:
    """
    Agent 4: Answer Generator

    - Builds a structured prompt with numbered document context
    - Enforces citation rules via system prompt
    - Optionally runs a secondary citation compliance check
    - Returns a GeneratedAnswer dataclass
    """

    def __init__(self, llm: OllamaClient, check_citations: bool = True):
        self.llm = llm
        self.check_citations = check_citations

    def _build_context(self, reranked: List[Tuple[Document, float, Dict]]) -> Tuple[str, List[Dict]]:
        """Build numbered context block and source metadata."""
        context_parts = []
        sources = []

        for i, (doc, score, breakdown) in enumerate(reranked, 1):
            context_parts.append(
                f"[Doc {i}]\nSource: {doc.source}\n\n{doc.text}"
            )
            sources.append({
                "doc_id": doc.doc_id,
                "source": doc.source,
                "source_type": doc.source_type,
                "snippet": doc.text[:150].replace("\n", " ") + "...",
                "rerank_score": score,
                "score_breakdown": breakdown,
            })

        context = "\n\n" + "─" * 60 + "\n\n".join(context_parts)
        return context, sources

    def _check_citation_compliance(self, answer: str) -> bool:
        """Use LLM to verify all claims are cited."""
        try:
            prompt = f"Answer to audit:\n\n{answer}"
            result = self.llm.chat(
                messages=[{"role": "user", "content": prompt}],
                system=CITATION_CHECK_SYSTEM_PROMPT,
                temperature=0.0,
                max_tokens=50,
            )
            compliant = result.strip().startswith("COMPLIANT")
            if not compliant:
                logger.warning(f"Citation check: {result.strip()}")
            return compliant
        except Exception as e:
            logger.warning(f"Citation check failed: {e}")
            return True  # Don't block on check failure

    def generate(
        self,
        query: str,
        reranked_docs: List[Tuple[Document, float, Dict]],
        query_type: str = "unknown",
    ) -> GeneratedAnswer:
        """
        Generate a cited answer from re-ranked documents.

        Args:
            query: User query.
            reranked_docs: Output from ReRankerAgent.rerank().
            query_type: From QueryRouterAgent (for metadata).

        Returns:
            GeneratedAnswer with answer text, sources, and compliance info.
        """
        if not reranked_docs:
            return GeneratedAnswer(
                query=query,
                answer="INSUFFICIENT INFORMATION: No relevant documents were retrieved.",
                sources=[],
                context_docs=[],
                is_sufficient=False,
                citation_compliant=True,
                query_type=query_type,
            )

        context, sources = self._build_context(reranked_docs)

        user_message = f"""DOCUMENTS:
{context}

─────────────────────────────────────────────────────────────
QUESTION: {query}

Answer based ONLY on the documents above. Remember to cite [Doc N] for every claim.
"""
        logger.info(f"Generating answer for query: '{query[:80]}...' with {len(reranked_docs)} docs")

        answer = self.llm.chat(
            messages=[{"role": "user", "content": user_message}],
            system=ANSWER_SYSTEM_PROMPT,
            temperature=0.1,
        )

        # ── Sufficiency check ─────────────────────────────────────────────────
        is_sufficient = "INSUFFICIENT INFORMATION" not in answer

        # ── Citation compliance check ─────────────────────────────────────────
        citation_compliant = True
        if self.check_citations and is_sufficient:
            citation_compliant = self._check_citation_compliance(answer)

        token_estimate = self.llm.count_tokens(user_message + answer)

        logger.success(
            f"Answer generated. Sufficient={is_sufficient}, "
            f"CitationCompliant={citation_compliant}, ~{token_estimate} tokens"
        )

        return GeneratedAnswer(
            query=query,
            answer=answer,
            sources=sources,
            context_docs=[(doc, score) for doc, score, _ in reranked_docs],
            is_sufficient=is_sufficient,
            citation_compliant=citation_compliant,
            token_estimate=token_estimate,
            query_type=query_type,
        )