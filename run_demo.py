#!/usr/bin/env python3
"""Non-interactive demo runner for the RAG system.

Run with: python run_demo.py
This ingests sample documents and runs a few queries without waiting for input.
"""
from ingestion.document_loader import Document
import uuid
from rag_pipeline import RAGPipeline


def main():
    print("\n🎬 Running non-interactive RAG System Demo...\n")

    sample_docs = [
        Document(
            doc_id=str(uuid.uuid4()),
            text=("Our return policy allows customers to return any product within 30 days of purchase. "
                  "Items must be in original condition with tags attached. Refunds are processed within "
                  "5-7 business days back to the original payment method."),
            source="policy.txt",
            source_type="text",
            metadata={"section": "returns"},
        ),
        Document(
            doc_id=str(uuid.uuid4()),
            text=("We offer free standard shipping on all orders over $50. Express shipping (2-3 days) "
                  "costs $12.99. Overnight shipping is available for $24.99. International shipping "
                  "is available to 45 countries with rates starting at $15."),
            source="policy.txt",
            source_type="text",
            metadata={"section": "shipping"},
        ),
        Document(
            doc_id=str(uuid.uuid4()),
            text=("Customer support is available Monday through Friday, 9 AM to 6 PM EST. "
                  "You can reach us via email at support@example.com or call 1-800-555-0100. "
                  "Our average response time is under 2 hours."),
            source="policy.txt",
            source_type="text",
            metadata={"section": "support"},
        ),
        Document(
            doc_id=str(uuid.uuid4()),
            text=("We accept all major credit cards (Visa, Mastercard, Amex, Discover), PayPal, "
                  "Apple Pay, and Google Pay. All transactions are secured with 256-bit SSL encryption. "
                  "We never store your full card number."),
            source="policy.txt",
            source_type="text",
            metadata={"section": "payments"},
        ),
    ]

    pipeline = RAGPipeline(evaluate=False)
    pipeline.ingest_documents(sample_docs)

    questions = [
        "How long do I have to return a product?",
        "Is there free shipping available?",
        "How can I contact customer support?",
        "What payment methods do you accept?",
    ]

    for q in questions:
        print(f"\n--- QUERY: {q}\n")
        result = pipeline.query(q)
        result.print_summary()

    summary = pipeline.get_metrics_summary()
    if summary:
        print("\n📊 Session Summary:")
        print(f"  Total queries  : {summary.get('total_queries', 0)}")
        gen = summary.get('generation', {})
        ops = summary.get('operational', {})
        print(f"  Avg Faithfulness  : {gen.get('avg_faithfulness', 0):.3f}")
        print(f"  Avg Relevancy     : {gen.get('avg_answer_relevancy', 0):.3f}")
        print(f"  Avg Latency       : {ops.get('avg_latency_seconds', 0):.2f}s")
        print(f"  Total Tokens Used : {ops.get('total_tokens', 0)}")


if __name__ == '__main__':
    main()
