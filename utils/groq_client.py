"""Groq Cloud chat client with the same interface as the local Ollama client."""

from __future__ import annotations

import json
import requests

from config import GROQ_API_KEY, GROQ_BASE_URL, GROQ_MODEL, GROQ_TIMEOUT, MAX_TOKENS, TEMPERATURE


class GroqClient:
    def __init__(self, api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL,
                 model=GROQ_MODEL, timeout=GROQ_TIMEOUT):
        if not api_key or not api_key.strip():
            raise ValueError("Set GROQ_API_KEY in the project root .env to use Groq.")
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _request(self, messages, system, temperature, max_tokens, stream=False):
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": ([{"role": "system", "content": system}] if system else []) + messages,
                "temperature": temperature,
                "max_completion_tokens": max_tokens,
                "stream": stream,
            },
            timeout=self.timeout,
            stream=stream,
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            try:
                detail = response.json().get("error", {}).get("message", "Request failed")
            except (ValueError, AttributeError):
                detail = "Request failed"
            # Avoid exposing the credential even if an upstream error echoes it.
            detail = str(detail).replace(self.api_key, "[redacted]")
            response.close()
            raise RuntimeError(f"Groq model '{self.model}' failed (HTTP {response.status_code}): {detail}") from exc
        return response

    def chat(self, messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS, system=None):
        with self._request(messages, system, temperature, max_tokens) as response:
            return response.json()["choices"][0]["message"]["content"].strip()

    def stream(self, messages, system=None, temperature=TEMPERATURE):
        with self._request(messages, system, temperature, MAX_TOKENS, stream=True) as response:
            for line in response.iter_lines():
                if not line or not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                for choice in chunk.get("choices", []):
                    token = choice.get("delta", {}).get("content")
                    if token:
                        yield token

    def count_tokens(self, text: str) -> int:
        return len(text) // 4
