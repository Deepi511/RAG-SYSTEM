"""Local Streamlit workspace. Run: streamlit run dashboard/app.py."""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import LLM_PROVIDER, GROQ_MODEL, OLLAMA_MODEL
from utils.llm_status import get_llm_status
from ingestion.storage import MAX_UPLOAD_BYTES, remove_managed_file, store_upload


st.set_page_config(page_title="Atlas | Document Q&A", page_icon="📚", layout="wide")
st.markdown("""<style>
    .stApp { background: #f6f8fc; color: #14213d; }
    .block-container { max-width: 1180px; padding-top: 2rem; }
    [data-testid="stSidebar"] { background: #101b35; }
    [data-testid="stSidebar"] * { color: #eaf0ff; }
    [data-testid="stSidebar"] button { color: #14213d; }
    h1, h2, h3 { color: #14213d; letter-spacing: -.025em; }
    .hero { padding: 1.4rem 1.6rem; border-radius: 20px; background: linear-gradient(120deg,#172a55,#3156a6); color: white; margin-bottom: 1.4rem; }
    .hero h1 { color: white; margin: 0; font-size: 2rem; }
    .hero p { color: #dbe7ff; margin: .45rem 0 0; }
    .eyebrow { text-transform: uppercase; letter-spacing: .13em; font-size: .72rem; font-weight: 700; color: #a9c6ff; }
    div[data-testid="stMetric"], div[data-testid="stChatMessage"] { background: white; border: 1px solid #e5eaf4; border-radius: 14px; }
    </style>""", unsafe_allow_html=True)


def pipeline():
    if "pipeline" not in st.session_state:
        from rag_pipeline import RAGPipeline
        st.session_state.pipeline = RAGPipeline(evaluate=False)
    return st.session_state.pipeline


def llm_status() -> bool:
    return get_llm_status()["model_available"]


def display_source(source: str) -> str:
    if source.startswith(("http://", "https://")):
        parsed = urlparse(source)
        return f"{parsed.netloc}{parsed.path or '/'}"
    return Path(source).name


st.markdown(
    "<div class='hero'><div class='eyebrow'>Local document intelligence</div>"
    "<h1>Ask your documents</h1>"
    "<p>Upload reference material, ask a question, and inspect the passages behind each answer.</p></div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 📚 Atlas")
    st.caption("Your local document workspace")
    if llm_status():
        model = GROQ_MODEL if LLM_PROVIDER == "groq" else OLLAMA_MODEL
        st.success(f"{LLM_PROVIDER.title()} ready · {model}")
    else:
        st.warning("Check GROQ_API_KEY and GROQ_MODEL in .env." if LLM_PROVIDER == "groq"
                   else f"Start Ollama and pull {OLLAMA_MODEL} to ask questions.")
    st.divider()
    st.markdown("### Quick start")
    st.markdown("1. Add documents in **Library**.\n2. Ask a question in **Chat**.\n3. Open a source to check the answer.")
    if st.button("Reload local indexes", use_container_width=True):
        st.session_state.pop("pipeline", None)
        st.rerun()
    st.caption("PDF · Markdown · Text · Web pages")

chat_tab, library_tab, activity_tab = st.tabs(["💬 Chat", "📂 Library", "📈 Activity"])

with library_tab:
    st.subheader("Document library")
    st.caption("Re-adding a source replaces its previous indexed version.")
    left, right = st.columns([2, 1])
    with left:
        uploads = st.file_uploader("Upload documents", type=["pdf", "md", "txt"], accept_multiple_files=True)
    with right:
        url = st.text_input("Add a public web page", placeholder="https://example.com/guide")
    if st.button("Add to library", type="primary", disabled=not uploads and not url.strip()):
        try:
            active_pipeline = pipeline()
            sources = []
            for item in uploads or []:
                if item.size > MAX_UPLOAD_BYTES:
                    raise ValueError(f"{item.name} exceeds the 20 MB upload limit.")
                sources.append(store_upload(item.name, item.getvalue()))
            if url.strip():
                parsed = urlparse(url.strip())
                if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                    raise ValueError("Enter a complete http or https URL.")
                sources.append(url.strip())
            sources = list(dict.fromkeys(sources))
            with st.spinner("Extracting and indexing content…"):
                chunks = active_pipeline.ingest(sources)
            if chunks:
                st.success(f"Indexed {chunks} chunks from {len(sources)} source(s).")
            else:
                st.warning("No text was extracted. Scanned PDFs need OCR before indexing.")
        except Exception as exc:
            st.error(f"Could not add source: {exc}")
    try:
        with st.spinner("Opening library…"):
            items = pipeline().list_sources()
    except Exception as exc:
        items = []
        st.error(f"Could not open the document index: {exc}")
    st.markdown(f"### Indexed sources ({len(items)})")
    if not items:
        st.info("Your library is empty. Upload a document or add a web page to begin.")
    for item in items:
        with st.container(border=True):
            name_col, action_col = st.columns([5, 1])
            name_col.markdown(f"**{display_source(item['source'])}**")
            name_col.caption(f"{item['source_type'].upper()} · {item['chunks']} chunks · {item['source']}")
            if action_col.button("Remove", key=f"remove:{item['source']}"):
                try:
                    pipeline().delete_source(item["source"])
                    remove_managed_file(item["source"])
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not remove source: {exc}")

with chat_tab:
    try:
        source_count = len(pipeline().list_sources())
    except Exception:
        source_count = 0
    st.caption(f"Searching {source_count} indexed source(s). Answers include numbered source references.")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if not st.session_state.messages:
        st.info("Start with a question about your library, such as “Summarize the return policy.”")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("citation_check") is False:
                st.warning("Citation check did not pass. Verify this answer against the source passages.")
            for i, source in enumerate(message.get("sources", []), 1):
                with st.expander(f"[Doc {i}] {display_source(source['source'])}"):
                    page = source.get("metadata", {}).get("page")
                    st.caption(f"{source['source']}" + (f" · page {page}" if page else ""))
                    st.write(source.get("text", source["snippet"]))
    question = st.chat_input("Ask a question about your documents")
    if question:
        if not source_count:
            st.warning("Add a source in the Library tab first.")
        elif not llm_status():
            st.warning("The configured LLM is unavailable. Check your provider settings in .env.")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            try:
                with st.spinner("Finding evidence and writing an answer…"):
                    result = pipeline().query(question)
                st.session_state.messages.append({
                    "role": "assistant", "content": result.answer.answer,
                    "sources": result.answer.sources,
                    "citation_check": result.answer.citation_compliant,
                })
                st.session_state.setdefault("activity", []).append({
                    "question": question,
                    "latency_s": result.pipeline_latency,
                    "sources": len(result.answer.sources),
                    "citation_check": result.answer.citation_compliant,
                    "answered": result.answer.is_sufficient,
                    "query_type": result.config.query_type,
                })
                st.rerun()
            except Exception as exc:
                st.error(f"Could not answer the question: {exc}")

with activity_tab:
    st.subheader("Session activity")
    st.caption("Operational results from this browser session. Citation checks do not prove that a claim is supported by its source.")
    activity = st.session_state.get("activity", [])
    if not activity:
        st.info("Ask a question to see activity here.")
    else:
        a, b, c = st.columns(3)
        a.metric("Questions", len(activity))
        b.metric("Average response", f"{sum(row['latency_s'] for row in activity) / len(activity):.1f}s")
        c.metric("Citations checked", f"{sum(row['citation_check'] for row in activity)}/{len(activity)}")
        st.dataframe(activity[::-1], use_container_width=True, hide_index=True)
