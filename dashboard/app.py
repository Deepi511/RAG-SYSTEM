# dashboard/app.py
# Streamlit metrics dashboard for the RAG system.
# Run with: streamlit run dashboard/app.py

from __future__ import annotations
import sys
import json
import time
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from config import METRICS_LOG

# ─── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RAG System Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #666;
        font-size: 0.95rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f8f9ff 0%, #f0f2ff 100%);
        border: 1px solid #e0e4ff;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #4c6ef5;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #888;
        margin-top: 0.2rem;
    }
    .status-good { color: #22c55e; font-weight: 600; }
    .status-warn { color: #f59e0b; font-weight: 600; }
    .status-bad  { color: #ef4444; font-weight: 600; }
    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #333;
        border-left: 4px solid #667eea;
        padding-left: 0.8rem;
        margin: 1.5rem 0 1rem;
    }
    .query-box {
        background: #f8f9ff;
        border: 1px solid #e0e4ff;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 0.8rem;
    }
    div[data-testid="stMetric"] {
        background: #f8f9ff;
        border: 1px solid #e0e4ff;
        border-radius: 10px;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data Loading ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=10)
def load_metrics() -> list[dict]:
    log_path = Path(METRICS_LOG)
    if not log_path.exists():
        return []
    try:
        with open(log_path) as f:
            return json.load(f)
    except Exception:
        return []


def to_df(history: list[dict]) -> pd.DataFrame:
    rows = []
    for h in history:
        rows.append({
            "query": h.get("query", "")[:60],
            "timestamp": h.get("timestamp", 0),
            "precision_at_k": h["retrieval"].get("precision_at_k", 0),
            "recall_at_k": h["retrieval"].get("recall_at_k", 0),
            "mrr": h["retrieval"].get("mrr", 0),
            "faithfulness": h["generation"].get("faithfulness", 0),
            "answer_relevancy": h["generation"].get("answer_relevancy", 0),
            "context_utilization": h["generation"].get("context_utilization", 0),
            "latency": h["operational"].get("latency_seconds", 0),
            "tokens": h["operational"].get("token_usage", 0),
            "query_type": h["operational"].get("query_type", "unknown"),
            "citation_ok": h["generation"].get("citation_compliance", True),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["time"] = pd.to_datetime(df["timestamp"], unit="s")
        df["query_num"] = range(1, len(df) + 1)
    return df


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ RAG System")
    st.markdown("---")

    # Live Query Section
    st.markdown("#### 🔍 Run a Query")

    query_input = st.text_area("Enter your question:", height=100, placeholder="What is the refund policy?")

    if st.button("🚀 Submit Query", type="primary", use_container_width=True):
        if query_input.strip():
            with st.spinner("Running pipeline..."):
                try:
                    sys.path.insert(0, str(Path(__file__).parent.parent))
                    from rag_pipeline import RAGPipeline
                    if "pipeline" not in st.session_state:
                        st.session_state.pipeline = RAGPipeline()
                    result = st.session_state.pipeline.query(query_input.strip())
                    st.session_state.last_result = result
                    st.success("Done!")
                except Exception as e:
                    st.error(f"Pipeline error: {e}")
        else:
            st.warning("Please enter a question.")

    st.markdown("---")

    # Ingest Section
    st.markdown("#### 📄 Ingest Documents")
    uploaded = st.file_uploader("Upload PDF/TXT/MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    url_input = st.text_input("Or enter a URL:")

    if st.button("📥 Ingest", use_container_width=True):
        sources = []
        if uploaded:
            import tempfile, os
            for f in uploaded:
                suffix = Path(f.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(f.read())
                    sources.append(tmp.name)
        if url_input.strip():
            sources.append(url_input.strip())

        if sources:
            try:
                from rag_pipeline import RAGPipeline
                if "pipeline" not in st.session_state:
                    st.session_state.pipeline = RAGPipeline()
                n = st.session_state.pipeline.ingest(sources)
                st.success(f"Ingested {n} chunks!")
            except Exception as e:
                st.error(f"Ingestion error: {e}")
        else:
            st.warning("Provide files or a URL.")

    st.markdown("---")
    if st.button("🔄 Refresh Metrics", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ─── Main Content ─────────────────────────────────────────────────────────────

st.markdown('<div class="main-header">🔍 RAG System Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Multi-Agent • Hybrid Retrieval • Cross-Encoder Re-Ranking • RAGAS Evaluation</div>', unsafe_allow_html=True)

# ── Last Query Result ─────────────────────────────────────────────────────────

if "last_result" in st.session_state:
    result = st.session_state.last_result
    st.markdown('<div class="section-title">📋 Latest Query Result</div>', unsafe_allow_html=True)

    with st.expander("📝 Answer & Sources", expanded=True):
        st.markdown(f"**Query:** {result.query}")
        st.markdown("**Answer:**")
        st.markdown(f"> {result.answer.answer}")

        if result.answer.sources:
            st.markdown("**Sources:**")
            for i, src in enumerate(result.answer.sources, 1):
                st.markdown(f"- `[Doc {i}]` **{src['source']}** — _{src['snippet']}_")

    # Quick metrics row
    r = result.evaluation.retrieval
    g = result.evaluation.generation
    o = result.evaluation.operational
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Query Type", result.config.query_type.upper())
    c2.metric("Faithfulness", f"{g.faithfulness:.2f}")
    c3.metric("P@k", f"{r.precision_at_k:.2f}")
    c4.metric("Latency", f"{o.latency_seconds:.2f}s")
    c5.metric("Citations ✓", "✅" if g.citation_compliance else "❌")

    st.divider()

# ── Historical Metrics ────────────────────────────────────────────────────────

history = load_metrics()
df = to_df(history)

if df.empty:
    st.info("📊 No query metrics logged yet. Submit a query using the sidebar to get started!")
    st.stop()

# ── KPI Cards ─────────────────────────────────────────────────────────────────

st.markdown('<div class="section-title">📊 Overall Performance (All Queries)</div>', unsafe_allow_html=True)

avg_faith = df["faithfulness"].mean()
avg_rel = df["answer_relevancy"].mean()
avg_prec = df["precision_at_k"].mean()
avg_mrr = df["mrr"].mean()
avg_latency = df["latency"].mean()
citation_rate = df["citation_ok"].mean() * 100

k1, k2, k3, k4, k5, k6 = st.columns(6)

def color_metric(val, good=0.7, warn=0.4):
    if val >= good: return "status-good"
    elif val >= warn: return "status-warn"
    return "status-bad"

k1.metric("Total Queries", len(df), help="Number of queries evaluated")
k2.metric("Avg Faithfulness", f"{avg_faith:.3f}", help="RAGAS/heuristic faithfulness score (0–1)")
k3.metric("Avg Relevancy", f"{avg_rel:.3f}", help="Answer relevancy to the query (0–1)")
k4.metric("Avg Precision@k", f"{avg_prec:.3f}", help="Fraction of retrieved docs that are relevant")
k5.metric("Avg MRR", f"{avg_mrr:.3f}", help="Mean Reciprocal Rank of first relevant doc")
k6.metric("Citation Rate", f"{citation_rate:.0f}%", help="% queries with citation-compliant answers")

st.divider()

# ── Charts Row 1: Generation Metrics ─────────────────────────────────────────

st.markdown('<div class="section-title">🤖 Generation Metrics Over Time</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["query_num"], y=df["faithfulness"],
        name="Faithfulness", line=dict(color="#667eea", width=2.5),
        mode="lines+markers", marker=dict(size=7),
    ))
    fig.add_trace(go.Scatter(
        x=df["query_num"], y=df["answer_relevancy"],
        name="Answer Relevancy", line=dict(color="#f093fb", width=2.5),
        mode="lines+markers", marker=dict(size=7),
    ))
    fig.add_trace(go.Scatter(
        x=df["query_num"], y=df["context_utilization"],
        name="Context Utilization", line=dict(color="#4facfe", width=2.5),
        mode="lines+markers", marker=dict(size=7),
    ))
    fig.add_hline(y=0.7, line_dash="dot", line_color="#22c55e", annotation_text="Good threshold")
    fig.update_layout(
        title="Generation Quality Scores",
        xaxis_title="Query #", yaxis_title="Score (0–1)",
        yaxis=dict(range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=350, margin=dict(t=60, b=40),
        plot_bgcolor="#fafbff", paper_bgcolor="white",
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    # Radar chart of average metrics
    categories = ["Faithfulness", "Answer Relevancy", "Context Util", "Precision@k", "Recall@k", "MRR"]
    values = [
        df["faithfulness"].mean(),
        df["answer_relevancy"].mean(),
        df["context_utilization"].mean(),
        df["precision_at_k"].mean(),
        df["recall_at_k"].mean(),
        df["mrr"].mean(),
    ]
    fig_radar = go.Figure(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill="toself",
        line_color="#667eea",
        fillcolor="rgba(102,126,234,0.2)",
        name="Avg Performance",
    ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title="Performance Radar (Averages)",
        height=350, margin=dict(t=60, b=40),
        paper_bgcolor="white",
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# ── Charts Row 2: Retrieval Metrics ──────────────────────────────────────────

st.markdown('<div class="section-title">🔎 Retrieval Metrics</div>', unsafe_allow_html=True)

col3, col4 = st.columns(2)

with col3:
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=df["query_num"], y=df["precision_at_k"],
        name="Precision@k", marker_color="#667eea", opacity=0.85,
    ))
    fig2.add_trace(go.Bar(
        x=df["query_num"], y=df["recall_at_k"],
        name="Recall@k", marker_color="#f093fb", opacity=0.85,
    ))
    fig2.add_trace(go.Bar(
        x=df["query_num"], y=df["mrr"],
        name="MRR", marker_color="#4facfe", opacity=0.85,
    ))
    fig2.update_layout(
        title="Retrieval Metrics per Query",
        xaxis_title="Query #", yaxis_title="Score",
        yaxis=dict(range=[0, 1.05]),
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=320, margin=dict(t=60, b=40),
        plot_bgcolor="#fafbff", paper_bgcolor="white",
    )
    st.plotly_chart(fig2, use_container_width=True)

with col4:
    # Query type distribution
    type_counts = df["query_type"].value_counts().reset_index()
    type_counts.columns = ["type", "count"]
    color_map = {"factual": "#667eea", "semantic": "#f093fb", "analytical": "#4facfe", "unknown": "#94a3b8"}
    fig3 = px.pie(
        type_counts, values="count", names="type",
        title="Query Type Distribution",
        color="type", color_discrete_map=color_map,
        hole=0.45,
    )
    fig3.update_traces(textposition="outside", textinfo="percent+label")
    fig3.update_layout(height=320, margin=dict(t=60, b=40), paper_bgcolor="white")
    st.plotly_chart(fig3, use_container_width=True)

# ── Charts Row 3: Operational ─────────────────────────────────────────────────

st.markdown('<div class="section-title">⚡ Operational Metrics</div>', unsafe_allow_html=True)

col5, col6 = st.columns(2)

with col5:
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(
        x=df["query_num"], y=df["latency"],
        name="Latency (s)", mode="lines+markers",
        line=dict(color="#f59e0b", width=2.5),
        marker=dict(size=8),
        fill="tozeroy", fillcolor="rgba(245,158,11,0.1)",
    ))
    avg_lat = df["latency"].mean()
    fig4.add_hline(
        y=avg_lat, line_dash="dash", line_color="#f59e0b",
        annotation_text=f"Avg: {avg_lat:.2f}s",
    )
    fig4.update_layout(
        title="Pipeline Latency per Query",
        xaxis_title="Query #", yaxis_title="Seconds",
        height=300, margin=dict(t=60, b=40),
        plot_bgcolor="#fafbff", paper_bgcolor="white",
    )
    st.plotly_chart(fig4, use_container_width=True)

with col6:
    fig5 = go.Figure()
    fig5.add_trace(go.Bar(
        x=df["query_num"], y=df["tokens"],
        marker=dict(
            color=df["tokens"],
            colorscale="Purples",
            showscale=True,
            colorbar=dict(title="Tokens"),
        ),
        name="Token Usage",
    ))
    fig5.update_layout(
        title="Token Usage per Query",
        xaxis_title="Query #", yaxis_title="Approx Tokens",
        height=300, margin=dict(t=60, b=40),
        plot_bgcolor="#fafbff", paper_bgcolor="white",
    )
    st.plotly_chart(fig5, use_container_width=True)

# ── Query History Table ───────────────────────────────────────────────────────

st.markdown('<div class="section-title">📋 Query History</div>', unsafe_allow_html=True)

display_df = df[[
    "query_num", "query", "query_type", "faithfulness",
    "answer_relevancy", "precision_at_k", "mrr", "latency", "tokens", "citation_ok"
]].rename(columns={
    "query_num": "#",
    "query_type": "Type",
    "faithfulness": "Faith.",
    "answer_relevancy": "Relevancy",
    "precision_at_k": "P@k",
    "mrr": "MRR",
    "latency": "Latency(s)",
    "tokens": "Tokens",
    "citation_ok": "Citations✓",
})

st.dataframe(
    display_df.style.background_gradient(
        subset=["Faith.", "Relevancy", "P@k", "MRR"], cmap="Blues"
    ).format({
        "Faith.": "{:.3f}",
        "Relevancy": "{:.3f}",
        "P@k": "{:.3f}",
        "MRR": "{:.3f}",
        "Latency(s)": "{:.2f}",
    }),
    use_container_width=True,
    height=300,
)

# ── Footer ────────────────────────────────────────────────────────────────────

st.divider()
st.markdown(
    "<center style='color:#aaa; font-size:0.8rem;'>"
    "RAG System · Ollama llama3.1:8b · ChromaDB · BM25 + Vector Hybrid · Cross-Encoder Re-Ranking · RAGAS"
    "</center>",
    unsafe_allow_html=True,
)