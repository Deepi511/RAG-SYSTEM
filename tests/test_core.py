"""Focused checks for ingestion and answer citation behavior."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from agents.answer_generator_agent import AnswerGeneratorAgent
from ingestion.document_loader import Document, chunk_text, load_text_file
from utils.ollama_client import OllamaClient


class FakeLLM:
    def __init__(self, answer: str, audit: str = "COMPLIANT"):
        self.responses = [answer, audit]

    def chat(self, **_kwargs):
        return self.responses.pop(0)

    def count_tokens(self, text: str) -> int:
        return len(text) // 4


class IngestionChecks(unittest.TestCase):
    def test_final_chunk_is_emitted_once(self):
        self.assertEqual(chunk_text("short text", chunk_size=32, overlap=8), ["short text"])
        chunks = chunk_text("x" * 201, chunk_size=32, overlap=8)
        self.assertLess(len(chunks), 20)
        self.assertEqual(chunks[-1], "x" * 9)

    def test_source_ids_are_stable_for_unchanged_content(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "notes.txt"
            path.write_text("First sentence. Second sentence.", encoding="utf-8")
            first = load_text_file(path, chunk_size=100)
            second = load_text_file(path, chunk_size=100)
            self.assertEqual([doc.doc_id for doc in first], [doc.doc_id for doc in second])
            path.write_text("The text changed.", encoding="utf-8")
            changed = load_text_file(path, chunk_size=100)
            self.assertNotEqual(first[0].doc_id, changed[0].doc_id)


class CitationChecks(unittest.TestCase):
    def setUp(self):
        self.candidate = [(
            Document("id-1", "Returns are accepted within 30 days.", "policy.txt", "text"),
            0.9,
            {},
        )]

    def test_valid_reference_and_audit_pass(self):
        agent = AnswerGeneratorAgent(FakeLLM("Returns take 30 days [Doc 1]."))
        result = agent.generate("What is the return period?", self.candidate)
        self.assertTrue(result.citation_compliant)
        self.assertEqual(result.sources[0]["text"], self.candidate[0][0].text)

    def test_unknown_document_reference_fails(self):
        agent = AnswerGeneratorAgent(FakeLLM("Returns take 30 days [Doc 2]."))
        result = agent.generate("What is the return period?", self.candidate)
        self.assertFalse(result.citation_compliant)

    def test_empty_model_answer_is_reported_as_failure(self):
        for answer in ("", "  \n", None):
            with self.subTest(answer=answer):
                agent = AnswerGeneratorAgent(FakeLLM(answer))
                with self.assertRaisesRegex(RuntimeError, "empty answer"):
                    agent.generate("What is the return period?", self.candidate)


class OllamaChecks(unittest.TestCase):
    def test_system_instructions_are_chat_messages(self):
        client = object.__new__(OllamaClient)
        client.base_url = "http://localhost:11434"
        client.model = "phi3"
        client.timeout = 5
        response = Mock()
        response.json.return_value = {"message": {"content": "OK"}}
        with patch("utils.ollama_client.requests.post", return_value=response) as post:
            self.assertEqual(client.chat([{"role": "user", "content": "Hello"}], system="Follow rules"), "OK")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["messages"][0], {"role": "system", "content": "Follow rules"})
        self.assertNotIn("system", payload)

    def test_ollama_error_explains_model_failure(self):
        client = object.__new__(OllamaClient)
        client.base_url = "http://localhost:11434"
        client.model = "phi3"
        client.timeout = 5
        response = Mock()
        response.raise_for_status.side_effect = requests.HTTPError("500 Server Error")
        response.json.return_value = {"error": "model requires more system memory"}
        with patch("utils.ollama_client.requests.post", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "requires more system memory"):
                client.chat([{"role": "user", "content": "Hello"}])


if __name__ == "__main__":
    unittest.main()
