# ingestion/document_loader.py
# Handles PDF, Markdown/Text, and Web URL ingestion with chunking.

from __future__ import annotations
import re
import hashlib
import requests
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

from loguru import logger

# ─── Data Model ───────────────────────────────────────────────────────────────

@dataclass
class Document:
    """Atomic unit of text in the RAG system."""
    doc_id: str
    text: str
    source: str                        # filepath or URL
    source_type: str                   # "pdf" | "markdown" | "text" | "web"
    metadata: dict = field(default_factory=dict)

    def __repr__(self):
        snippet = self.text[:80].replace("\n", " ")
        return f"Document(id={self.doc_id[:8]}, source={self.source!r}, text={snippet!r}...)"


# ─── Chunker ──────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> List[str]:
    """
    Split text into overlapping chunks by character count.
    Tries to break at sentence boundaries when possible.
    """
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than chunk_size")
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Try to snap to sentence boundary within last 100 chars
        if end < len(text):
            boundary = text.rfind(". ", max(start + 1, end - 100), end)
            if boundary != -1 and boundary + 1 > start + overlap:
                end = boundary + 1  # include the period

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap  # slide window with overlap

    return chunks


def _document_id(source: str, section: str, text: str) -> str:
    """Stable IDs make repeated ingestion of unchanged content idempotent."""
    key = f"{source}\0{section}\0{text}".encode("utf-8")
    return hashlib.sha256(key).hexdigest()


# ─── PDF Loader ───────────────────────────────────────────────────────────────

def load_pdf(filepath: str | Path, chunk_size: int = 512, overlap: int = 64) -> List[Document]:
    """Extract text from a PDF and return chunked Documents."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("Install pypdf: pip install pypdf")

    path = Path(filepath)
    reader = PdfReader(str(path))
    documents = []
    for page_num, page in enumerate(reader.pages, 1):
        for i, chunk in enumerate(chunk_text(page.extract_text() or "", chunk_size, overlap)):
            documents.append(Document(
                doc_id=_document_id(str(path), f"page:{page_num}:chunk:{i}", chunk),
                text=chunk,
                source=str(path),
                source_type="pdf",
                metadata={"filename": path.name, "page": page_num, "chunk_index": i},
            ))

    logger.info(f"PDF '{path.name}': {len(reader.pages)} pages → {len(documents)} chunks")
    return documents


# ─── Markdown / Plain Text Loader ─────────────────────────────────────────────

def load_text_file(filepath: str | Path, chunk_size: int = 512, overlap: int = 64) -> List[Document]:
    """Load .md or .txt files."""
    path = Path(filepath)
    raw = path.read_text(encoding="utf-8", errors="replace")

    # Strip markdown syntax for cleaner chunking
    if path.suffix.lower() == ".md":
        import markdown
        from html.parser import HTMLParser

        class _MLStripper(HTMLParser):
            def __init__(self):
                super().__init__()
                self.fed = []
            def handle_data(self, d):
                self.fed.append(d)
            def get_data(self):
                return " ".join(self.fed)

        html = markdown.markdown(raw)
        stripper = _MLStripper()
        stripper.feed(html)
        raw = stripper.get_data()

    chunks = chunk_text(raw, chunk_size, overlap)
    source_type = "markdown" if path.suffix.lower() == ".md" else "text"
    documents = [
        Document(
            doc_id=_document_id(str(path), f"chunk:{i}", chunk),
            text=chunk,
            source=str(path),
            source_type=source_type,
            metadata={"filename": path.name, "chunk_index": i},
        )
        for i, chunk in enumerate(chunks)
    ]
    logger.info(f"File '{path.name}': {len(documents)} chunks")
    return documents


# ─── Web URL Loader ───────────────────────────────────────────────────────────

def load_url(url: str, chunk_size: int = 512, overlap: int = 64) -> List[Document]:
    """
    Fetch a URL and extract its main text content using trafilatura.
    Falls back to BeautifulSoup if trafilatura returns nothing.
    """
    try:
        import trafilatura
        downloaded = trafilatura.fetch_url(url)
        text = trafilatura.extract(downloaded, include_comments=False, include_tables=True)
    except Exception:
        text = None

    if not text:
        # Fallback: BeautifulSoup
        try:
            from bs4 import BeautifulSoup
            resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator=" ", strip=True)
        except Exception as e:
            logger.error(f"Failed to load URL {url}: {e}")
            return []

    if not text:
        logger.warning(f"No text extracted from {url}")
        return []

    chunks = chunk_text(text, chunk_size, overlap)
    documents = [
        Document(
            doc_id=_document_id(url, f"chunk:{i}", chunk),
            text=chunk,
            source=url,
            source_type="web",
            metadata={"url": url, "chunk_index": i},
        )
        for i, chunk in enumerate(chunks)
    ]
    logger.info(f"URL '{url}': {len(documents)} chunks")
    return documents


# ─── Unified Loader ───────────────────────────────────────────────────────────

def load_documents(
    sources: List[str],
    chunk_size: int = 512,
    overlap: int = 64,
) -> List[Document]:
    """
    Unified entry point. Accepts a mixed list of filepaths and URLs.

    Args:
        sources: List of file paths (PDF/.md/.txt) or http(s) URLs.
        chunk_size: Characters per chunk.
        overlap: Overlap between chunks.

    Returns:
        Flat list of Document objects ready for indexing.
    """
    all_docs: List[Document] = []

    for src in sources:
        src = src.strip()
        if src.startswith("http://") or src.startswith("https://"):
            all_docs.extend(load_url(src, chunk_size, overlap))
        else:
            path = Path(src)
            if not path.exists():
                logger.warning(f"File not found, skipping: {src}")
                continue
            ext = path.suffix.lower()
            if ext == ".pdf":
                all_docs.extend(load_pdf(path, chunk_size, overlap))
            elif ext in (".md", ".txt"):
                all_docs.extend(load_text_file(path, chunk_size, overlap))
            else:
                logger.warning(f"Unsupported file type '{ext}', skipping: {src}")

    logger.success(f"Total documents loaded: {len(all_docs)}")
    return all_docs
