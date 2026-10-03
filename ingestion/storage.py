"""Safe storage for files uploaded through the UI or API."""

from __future__ import annotations

import hashlib
import re
import tempfile
from pathlib import Path

from config import DOCS_DIR


MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_SUFFIXES = {".pdf", ".md", ".txt"}


def store_upload(filename: str, content: bytes) -> str:
    """Store an upload atomically and return its local source path."""
    original = Path(filename).name
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", original).strip("._")
    suffix = Path(safe_name).suffix.lower()
    if not safe_name or suffix not in ALLOWED_SUFFIXES:
        raise ValueError("Upload a PDF, Markdown, or text file.")
    if not content:
        raise ValueError("The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("File exceeds the 20 MB upload limit.")

    digest = hashlib.sha256(original.encode("utf-8")).hexdigest()[:8]
    target = DOCS_DIR / f"{Path(safe_name).stem}-{digest}{suffix}"
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=DOCS_DIR, suffix=".tmp", delete=False) as temp:
        temp.write(content)
        temp_path = Path(temp.name)
    try:
        temp_path.replace(target)
    finally:
        temp_path.unlink(missing_ok=True)
    return str(target)


def remove_managed_file(source: str) -> None:
    """Only delete files stored directly in the application upload folder."""
    path = Path(source)
    if path.exists() and path.resolve().parent == DOCS_DIR.resolve():
        path.unlink()
