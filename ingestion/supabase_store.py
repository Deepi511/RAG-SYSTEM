"""Private Supabase document records and original uploaded files."""

from __future__ import annotations

import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlparse
from uuid import NAMESPACE_URL, uuid4, uuid5

import requests
from fastapi import HTTPException
from loguru import logger

from config import SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY
from ingestion.document_loader import Document, load_documents
from ingestion.storage import ALLOWED_SUFFIXES, MAX_UPLOAD_BYTES

BUCKET = "atlas-documents"
SUMMARY_FIELDS = "id,user_id,source,filename,source_type,storage_path,original_url,byte_size,revision,chunk_count,created_at,updated_at"


class SupabaseDocumentStore:
    def __init__(self, user_id: str, access_token: str):
        self.user_id = str(user_id)
        self.access_token = access_token

    def _request(self, method, path, *, params=None, payload=None, data=None, headers=None, binary=False):
        if not SUPABASE_URL or not SUPABASE_PUBLISHABLE_KEY:
            raise HTTPException(503, "Configure SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY in .env.")
        request_headers = {"apikey": SUPABASE_PUBLISHABLE_KEY,
                           "Authorization": f"Bearer {self.access_token}", **(headers or {})}
        try:
            with requests.request(method, f"{SUPABASE_URL}/{path}", params=params, json=payload,
                                  data=data, headers=request_headers, timeout=60, allow_redirects=False) as response:
                if not 200 <= response.status_code < 300:
                    if response.status_code == 401:
                        raise HTTPException(401, "Your session has expired. Please log in again.")
                    if response.status_code == 403:
                        raise HTTPException(403, "You do not have permission to access this document.")
                    if response.status_code == 413:
                        raise HTTPException(413, "File exceeds the Supabase storage limit.")
                    raise HTTPException(503, "Supabase document storage failed. Apply supabase/schema.sql and check your Storage policies.")
                if binary:
                    return response.content
                if response.status_code == 204 or not response.content:
                    return None
                return response.json()
        except (requests.RequestException, ValueError):
            raise HTTPException(503, "Cannot read or write Supabase documents. Please try again.") from None

    def list_records(self):
        # Paginate explicitly; Supabase commonly limits a response to 1000 rows.
        rows, offset = [], 0
        while True:
            batch = self._request("GET", "rest/v1/atlas_documents", params={
                "select": SUMMARY_FIELDS, "user_id": f"eq.{self.user_id}",
                "order": "created_at.asc,id.asc", "limit": "500", "offset": str(offset),
            })
            rows.extend(batch)
            if len(batch) < 500:
                return rows
            offset += 500

    def get_record(self, source):
        rows = self._request("GET", "rest/v1/atlas_documents", params={
            "select": "*", "user_id": f"eq.{self.user_id}", "source": f"eq.{source}", "limit": "1",
        })
        if not rows:
            raise HTTPException(404, "Source not found")
        return rows[0]

    def chunks(self, record):
        return [Document(
            doc_id=str(uuid5(NAMESPACE_URL, f"{self.user_id}|{record['id']}|{record['revision']}|{index}")),
            text=chunk["text"], source=record["source"], source_type=record["source_type"],
            metadata={**chunk.get("metadata", {}), "cloud_revision": record["revision"], "user_id": self.user_id},
        ) for index, chunk in enumerate(record["chunks"])]

    def save_upload(self, filename, data):
        original = filename.replace("\\", "/").rsplit("/", 1)[-1]
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", original).strip("._")
        suffix = Path(safe).suffix.lower()
        if not safe or suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(415, "Upload a PDF, Markdown, or text file.")
        if not data:
            raise HTTPException(422, "File is empty.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File exceeds the 20 MB limit")
        # Parsing uses a temporary file only; the original persists in Storage.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / safe
            path.write_bytes(data)
            docs = load_documents([str(path)])
        if not docs:
            raise HTTPException(422, "No text could be extracted from this file.")
        doc_id = str(uuid5(NAMESPACE_URL, f"{self.user_id}|file|{original}"))
        source = f"file/{doc_id}/{safe}"
        revision = str(uuid4())
        storage_path = f"{self.user_id}/{doc_id}/{revision}/{safe}"
        content_type = {".pdf": "application/pdf", ".md": "text/markdown", ".txt": "text/plain"}[suffix]
        self._request("POST", f"storage/v1/object/{BUCKET}/{quote(storage_path, safe='/')}",
                      data=data, headers={"Content-Type": content_type, "x-upsert": "false"})
        record = self._record(doc_id, source, original, docs[0].source_type, docs, revision,
                              storage_path=storage_path, byte_size=len(data))
        try:
            self._save(record)
        except Exception:
            self._cleanup_file(storage_path)
            raise
        return record

    def save_url(self, url):
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise HTTPException(422, "Enter a complete http or https URL")
        docs = load_documents([url])
        if not docs:
            raise HTTPException(422, "No text could be extracted from that page")
        record = self._record(str(uuid5(NAMESPACE_URL, f"{self.user_id}|web|{url}")), url,
                              url, "web", docs, str(uuid4()), original_url=url)
        self._save(record)
        return record

    def _record(self, doc_id, source, filename, source_type, docs, revision, **extra):
        # Keep extraction metadata, never temporary local file paths.
        chunks = [{"text": doc.text, "metadata": {**doc.metadata, "filename": filename}} for doc in docs]
        return {"id": doc_id, "user_id": self.user_id, "source": source, "filename": filename,
                "source_type": source_type, "revision": revision, "chunks": chunks,
                "updated_at": datetime.now(timezone.utc).isoformat(), **extra}

    def _save(self, record):
        existing = None
        try:
            existing = self.get_record(record["source"])
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
        self._request("POST", "rest/v1/atlas_documents", params={"on_conflict": "id"}, payload=record,
                      headers={"Prefer": "resolution=merge-duplicates,return=minimal"})
        if existing and existing.get("storage_path") and existing["storage_path"] != record.get("storage_path"):
            self._cleanup_file(existing["storage_path"])

    def _cleanup_file(self, storage_path):
        try:
            self._request("DELETE", f"storage/v1/object/{BUCKET}", payload={"prefixes": [storage_path]})
        except HTTPException:
            logger.warning("A superseded or uncommitted Supabase file needs cleanup in Storage.")

    def delete(self, source):
        record = self.get_record(source)
        if record.get("storage_path"):
            self._request("DELETE", f"storage/v1/object/{BUCKET}", payload={"prefixes": [record["storage_path"]]})
        self._request("DELETE", "rest/v1/atlas_documents", params={
            "id": f"eq.{record['id']}", "user_id": f"eq.{self.user_id}",
        })
        return record["chunk_count"]

    def download(self, source):
        record = self.get_record(source)
        if not record.get("storage_path"):
            raise HTTPException(404, "This web source has no uploaded file.")
        content = self._request("GET", f"storage/v1/object/authenticated/{BUCKET}/{quote(record['storage_path'], safe='/')}", binary=True)
        return record["filename"], content

    def sync(self, pipeline):
        records = self.list_records()
        allowed = {record["source"] for record in records}
        for source in pipeline.list_sources():
            if source["source"] not in allowed:
                pipeline.delete_source(source["source"])
        cached = {}
        for doc in pipeline.bm25.documents:
            cached.setdefault(doc.source, []).append(doc)
        for record in records:
            docs = cached.get(record["source"], [])
            if len(docs) == record["chunk_count"] and all(
                doc.metadata.get("cloud_revision") == record["revision"] for doc in docs
            ):
                continue
            complete = self.get_record(record["source"])
            pipeline.delete_source(record["source"])
            pipeline.ingest_documents(self.chunks(complete))
