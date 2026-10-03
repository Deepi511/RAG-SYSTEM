#!/usr/bin/env python3
# main.py — CLI entry point for the RAG system.
#
# Usage:
#   python main.py ingest  --sources doc.pdf https://example.com
#   python main.py query   --question "What is the refund policy?"
#   python main.py demo                   # runs a self-contained demo
#   python main.py dashboard              # launches Streamlit dashboard

import argparse
import sys
from pathlib import Path

from loguru import logger
from rag_pipeline import RAGPipeline


def cmd_ingest(args):
    pipeline = RAGPipeline(evaluate=False)
    n = pipeline.ingest(args.sources)
    print(f"\n✅ Indexed {n} document chunks.")


def cmd_query(args):
    pipeline = RAGPipeline(evaluate=False)
    result = pipeline.query(args.question)
    result.print_summary()


def cmd_interactive(args):
    """Interactive Q&A session."""
    print("\n🔍 RAG System — Interactive Mode")
    print("Type your question and press Enter. Type 'quit' to exit.\n")

    pipeline = RAGPipeline(evaluate=False)

    if args.sources:
        print(f"Ingesting {len(args.sources)} source(s)...")
        pipeline.ingest(args.sources)
        print("✅ Done.\n")

    while True:
        try:
            query = input("❓ Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not query or query.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        result = pipeline.query(query)
        result.print_summary()


def cmd_demo(args):
    """
    Self-contained demo using a sample text document.
    Doesn't require pre-indexed data.
    """
    from ingestion.document_loader import Document
    import uuid

    print("\n🎬 Running RAG System Demo...\n")

    # Create sample documents
    sample_docs = [
        Document(
            doc_id=str(uuid.uuid4()),
            text="Our return policy allows customers to return any product within 30 days of purchase. "
                 "Items must be in original condition with tags attached. Refunds are processed within "
                 "5-7 business days back to the original payment method.",
            source="policy.txt",
            source_type="text",
            metadata={"section": "returns"},
        ),
        Document(
            doc_id=str(uuid.uuid4()),
            text="We offer free standard shipping on all orders over $50. Express shipping (2-3 days) "
                 "costs $12.99. Overnight shipping is available for $24.99. International shipping "
                 "is available to 45 countries with rates starting at $15.",
            source="policy.txt",
            source_type="text",
            metadata={"section": "shipping"},
        ),
        Document(
            doc_id=str(uuid.uuid4()),
            text="Customer support is available Monday through Friday, 9 AM to 6 PM EST. "
                 "You can reach us via email at support@example.com or call 1-800-555-0100. "
                 "Our average response time is under 2 hours.",
            source="policy.txt",
            source_type="text",
            metadata={"section": "support"},
        ),
        Document(
            doc_id=str(uuid.uuid4()),
            text="We accept all major credit cards (Visa, Mastercard, Amex, Discover), PayPal, "
                 "Apple Pay, and Google Pay. All transactions are secured with 256-bit SSL encryption. "
                 "We never store your full card number.",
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
        result = pipeline.query(q)
        result.print_summary()
        input("Press Enter for next query...")

    # Summary metrics
    summary = pipeline.get_metrics_summary()
    if summary:
        print("\n📊 Session Summary:")
        print(f"  Total queries  : {summary.get('total_queries', 0)}")
        print(f"  Avg Faithfulness  : {summary['generation']['avg_faithfulness']:.3f}")
        print(f"  Avg Relevancy     : {summary['generation']['avg_answer_relevancy']:.3f}")
        print(f"  Avg Latency       : {summary['operational']['avg_latency_seconds']:.2f}s")
        print(f"  Total Tokens Used : {summary['operational']['total_tokens']}")


def cmd_dashboard(args):
    import subprocess
    dashboard_path = Path(__file__).parent / "dashboard" / "app.py"
    print(f"\n🚀 Launching dashboard at http://localhost:8501\n")
    subprocess.run(["streamlit", "run", str(dashboard_path)], check=True)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="🔍 RAG System — Multi-Agent Hybrid Retrieval",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py demo
  python main.py ingest --sources paper.pdf notes.md https://example.com
  python main.py query  --question "What is the refund policy?"
  python main.py interactive --sources paper.pdf
  python main.py dashboard
        """,
    )
    sub = parser.add_subparsers(dest="command")

    # ingest
    p_ingest = sub.add_parser("ingest", help="Index documents into the RAG system")
    p_ingest.add_argument("--sources", nargs="+", required=True, help="Paths or URLs to ingest")

    # query
    p_query = sub.add_parser("query", help="Run a single query")
    p_query.add_argument("--question", "-q", required=True, help="The question to ask")

    # interactive
    p_inter = sub.add_parser("interactive", help="Interactive Q&A session")
    p_inter.add_argument("--sources", nargs="*", default=[], help="Optional sources to ingest first")

    # demo
    sub.add_parser("demo", help="Run a self-contained demo with sample documents")

    # dashboard
    sub.add_parser("dashboard", help="Launch Streamlit metrics dashboard")

    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "query":
        cmd_query(args)
    elif args.command == "interactive":
        cmd_interactive(args)
    elif args.command == "demo":
        cmd_demo(args)
    elif args.command == "dashboard":
        cmd_dashboard(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
