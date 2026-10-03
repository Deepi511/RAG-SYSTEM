"""API contract checks without loading the embedding or language models."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from api.app import app, get_store
from api.auth import require_user
from ingestion.document_loader import Document


class ApiChecks(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        app.dependency_overrides[require_user] = lambda: {"id": 1, "email": "test@example.com"}
        self.store = Mock()
        self.store.user_id = "user-1"
        app.dependency_overrides[get_store] = lambda: self.store

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_health_reports_ollama_model_status(self):
        response = Mock()
        response.json.return_value = {"models": [{"name": "phi3:latest"}]}
        with patch("utils.llm_status.LLM_PROVIDER", "ollama"), \
             patch("utils.llm_status.OLLAMA_MODEL", "phi3"), \
             patch("utils.llm_status.requests.get", return_value=response):
            response.__enter__ = Mock(return_value=response)
            response.__exit__ = Mock(return_value=False)
            result = self.client.get("/health")
        self.assertEqual(result.status_code, 200)
        self.assertTrue(result.json()["model_available"])

    def test_source_preview_is_paginated(self):
        documents = [
            Document(str(i), f"Passage {i}", "notes.txt", "text", {"chunk_index": i})
            for i in range(3)
        ]
        self.store.chunks.return_value = documents
        result = self.client.get("/sources/content", params={"source": "notes.txt", "offset": 1, "limit": 1})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["total"], 3)
        self.assertEqual(result.json()["chunks"][0]["text"], "Passage 1")

    def test_web_source_validation_and_ingestion(self):
        self.store.save_url.return_value = {"source": "https://example.com/guide", "chunks": [{}] * 4}
        bad = self.client.post("/sources/url", json={"url": "file:///secret.txt"})
        good = self.client.post("/sources/url", json={"url": "https://example.com/guide"})
        self.assertEqual(bad.status_code, 422)
        self.assertEqual(good.status_code, 200)
        self.assertEqual(good.json()["chunks"], 4)
        self.store.save_url.assert_called_once_with("https://example.com/guide")


if __name__ == "__main__":
    unittest.main()
