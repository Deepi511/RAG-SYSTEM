"""Authenticated document API backed by Supabase Auth, Postgres, and Storage."""
from __future__ import annotations

import hashlib
import os
import threading
from typing import TYPE_CHECKING
from urllib.parse import quote, urlparse

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import BASE_DIR, DATA_DIR
from api.auth import router as auth_router, require_user
from ingestion.storage import MAX_UPLOAD_BYTES
from ingestion.supabase_store import SupabaseDocumentStore
from utils.llm_status import get_llm_status

if TYPE_CHECKING:
    from rag_pipeline import RAGPipeline

app = FastAPI(title="Atlas Document Q&A", version="1.0.0")
app.include_router(auth_router)
_lock = threading.RLock()
_pipelines: dict[str, RAGPipeline] = {}


def require_api_key(x_api_key: str | None = Header(default=None), user=Depends(require_user)) -> None:
    configured = os.getenv("RAG_API_KEY")
    if configured and x_api_key != configured:
        raise HTTPException(401, "Invalid API key")


def get_store(request: Request, user=Depends(require_user)) -> SupabaseDocumentStore:
    return SupabaseDocumentStore(user["id"], request.state.supabase_access_token)


def get_pipeline(user_id: str) -> RAGPipeline:
    with _lock:
        if user_id not in _pipelines:
            try:
                from rag_pipeline import RAGPipeline
                namespace = hashlib.sha256(str(user_id).encode()).hexdigest()
                pipeline = RAGPipeline(evaluate=False, cache_dir=DATA_DIR / "user_indexes" / namespace)
                # Supabase is authoritative. Rebuild cleanly on the first query
                # after a restart, avoiding partially written/stale local caches.
                pipeline.vector_store.clear()
                pipeline.bm25.documents = []
                pipeline.bm25.bm25 = None
                pipeline.bm25._save_index()
                _pipelines[user_id] = pipeline
            except Exception as exc:
                raise HTTPException(503, f"Pipeline unavailable: {exc}") from exc
        return _pipelines[user_id]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class WebSource(BaseModel):
    url: str = Field(min_length=8, max_length=2048)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", **get_llm_status()}


@app.get("/sources", dependencies=[Depends(require_api_key)])
def sources(store=Depends(get_store)) -> list[dict]:
    return [{"source": row["source"], "source_type": row["source_type"],
             "filename": row["filename"], "chunks": row["chunk_count"]}
            for row in store.list_records()]


@app.get("/sources/content", dependencies=[Depends(require_api_key)])
def source_content(source: str, offset: int = Query(default=0, ge=0),
                   limit: int = Query(default=20, ge=1, le=50), store=Depends(get_store)) -> dict:
    record = store.get_record(source)
    chunks = store.chunks(record)
    return {"source": source, "total": len(chunks), "chunks": [
        {"doc_id": doc.doc_id, "text": doc.text, "metadata": doc.metadata}
        for doc in chunks[offset:offset + limit]
    ]}


@app.get("/sources/download", dependencies=[Depends(require_api_key)])
def download_source(source: str, store=Depends(get_store)) -> Response:
    filename, content = store.download(source)
    return Response(content, media_type="application/octet-stream", headers={
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename, safe='')}",
        "Cache-Control": "no-store",
    })


@app.post("/query", dependencies=[Depends(require_api_key)])
def query(payload: Question, store=Depends(get_store)) -> dict:
    if not payload.question.strip():
        raise HTTPException(422, "Question cannot be blank")
    with _lock:
        try:
            pipeline = get_pipeline(store.user_id)
            store.sync(pipeline)
            result = pipeline.query(payload.question.strip())
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, f"Query failed: {exc}") from exc
    return {
        "answer": result.answer.answer, "sources": result.answer.sources,
        "sufficient": result.answer.is_sufficient, "citation_check": result.answer.citation_compliant,
        "query_type": result.config.query_type, "latency_seconds": result.pipeline_latency,
    }


@app.post("/sources/upload", dependencies=[Depends(require_api_key)])
def upload(file: UploadFile = File(...), store=Depends(get_store)) -> dict:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File exceeds the 20 MB limit")
    with _lock:
        record = store.save_upload(file.filename or "", data)
    return {"source": record["source"], "chunks": len(record["chunks"])}


@app.post("/sources/url", dependencies=[Depends(require_api_key)])
def add_url(payload: WebSource, store=Depends(get_store)) -> dict:
    parsed = urlparse(payload.url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(422, "Enter a complete http or https URL")
    with _lock:
        record = store.save_url(payload.url.strip())
    return {"source": record["source"], "chunks": len(record["chunks"])}


@app.delete("/sources", dependencies=[Depends(require_api_key)])
def delete_source(source: str, store=Depends(get_store)) -> dict:
    with _lock:
        removed = store.delete(source)
        if store.user_id in _pipelines:
            _pipelines[store.user_id].delete_source(source)
    return {"source": source, "removed_chunks": removed}


frontend_dist = BASE_DIR / "frontend" / "dist"
if frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
