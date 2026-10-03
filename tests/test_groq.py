"""Groq integration checks without credentials or network calls."""

import unittest
from unittest.mock import MagicMock, patch

import requests

from utils.groq_client import GroqClient
from utils.llm_client import create_llm_client
from utils.llm_status import get_llm_status


class GroqChecks(unittest.TestCase):
    def response(self, data):
        response = MagicMock()
        response.__enter__.return_value = response
        response.json.return_value = data
        return response

    def test_missing_key_explains_configuration(self):
        with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
            GroqClient(api_key="")

    def test_provider_selects_groq_without_ollama(self):
        with patch("utils.llm_client.LLM_PROVIDER", "groq"), \
             patch("utils.llm_client.GroqClient") as groq, \
             patch("utils.llm_client.OllamaClient") as ollama:
            self.assertIs(create_llm_client(), groq.return_value)
            ollama.assert_not_called()

    def test_chat_sends_bearer_key_and_system_prompt(self):
        response = self.response({"choices": [{"message": {"content": " OK "}}]})
        client = GroqClient(api_key="test-secret", model="test-model")
        with patch("utils.groq_client.requests.post", return_value=response) as post:
            self.assertEqual(client.chat([{"role": "user", "content": "Hello"}],
                                         system="Follow rules", max_tokens=42), "OK")
        self.assertEqual(post.call_args.args[0], "https://api.groq.com/openai/v1/chat/completions")
        kwargs = post.call_args.kwargs
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-secret")
        self.assertEqual(kwargs["json"]["messages"][0]["role"], "system")
        self.assertEqual(kwargs["json"]["max_completion_tokens"], 42)
        self.assertNotIn("options", kwargs["json"])

    def test_stream_reads_sse_and_stops_at_done(self):
        response = self.response({})
        response.iter_lines.return_value = [
            b": keepalive", b"",
            b'data: {"choices":[{"delta":{"content":"Hi"}}]}',
            b'data: {"choices":[{"delta":{}}]}', b"data: [DONE]", b"data: invalid",
        ]
        with patch("utils.groq_client.requests.post", return_value=response):
            self.assertEqual(list(GroqClient(api_key="test-secret").stream([])), ["Hi"])
        response.__exit__.assert_called_once()

    def test_api_error_is_actionable_and_redacts_key(self):
        response = self.response({"error": {"message": "Invalid key test-secret"}})
        response.status_code = 401
        response.raise_for_status.side_effect = requests.HTTPError()
        with patch("utils.groq_client.requests.post", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "HTTP 401") as caught:
                GroqClient(api_key="test-secret").chat([])
        self.assertNotIn("test-secret", str(caught.exception))

    def test_groq_health_checks_configured_model(self):
        response = self.response({"data": [{"id": "test-model"}]})
        with patch("utils.llm_status.LLM_PROVIDER", "groq"), \
             patch("utils.llm_status.GROQ_API_KEY", "test-secret"), \
             patch("utils.llm_status.GROQ_MODEL", "test-model"), \
             patch("utils.llm_status.requests.get", return_value=response):
            status = get_llm_status()
        self.assertTrue(status["llm_connected"])
        self.assertTrue(status["model_available"])
        self.assertFalse(status["ollama_connected"])
        self.assertNotIn("test-secret", str(status))


if __name__ == "__main__":
    unittest.main()
