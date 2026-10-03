# utils/ollama_client.py
# Thin wrapper around the Ollama REST API for chat completions.

from __future__ import annotations
from typing import List, Dict, Optional, Generator
import json

import requests
from loguru import logger

from config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT, MAX_TOKENS, TEMPERATURE


class OllamaClient:
    """
    Simple Ollama API client supporting:
    - Single completions (chat)
    - Streaming completions
    - Health check
    """

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = OLLAMA_MODEL,
        timeout: int = OLLAMA_TIMEOUT,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._check_connection()

    def _check_connection(self) -> None:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", [])]
            if not any(self.model.split(":")[0] in m for m in models):
                logger.warning(
                    f"Model '{self.model}' not found in Ollama. "
                    f"Available: {models}. Run: ollama pull {self.model}"
                )
            else:
                logger.success(f"Ollama connected. Model '{self.model}' available.")
        except requests.exceptions.ConnectionError:
            logger.error(
                f"Cannot connect to Ollama at {self.base_url}. "
                "Make sure Ollama is running: `ollama serve`"
            )

    def _raise_for_status(self, response: requests.Response) -> None:
        """Include Ollama's useful error detail in failures shown to callers."""
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            try:
                detail = response.json().get("error", "")
            except (ValueError, AttributeError):
                detail = ""
            if detail:
                if "more system memory" in detail.lower():
                    detail += " Free memory or configure a smaller OLLAMA_MODEL."
                raise RuntimeError(f"Ollama model '{self.model}' could not run: {detail}") from exc
            raise

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = TEMPERATURE,
        max_tokens: int = MAX_TOKENS,
        system: Optional[str] = None,
    ) -> str:
        """
        Send a chat completion request.

        Args:
            messages: List of {"role": "user"|"assistant", "content": str}
            temperature: Sampling temperature.
            max_tokens: Max tokens to generate.
            system: Optional system prompt.

        Returns:
            Assistant reply as a string.
        """
        payload = {
            "model": self.model,
            "messages": ([{"role": "system", "content": system}] if system else []) + messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            self._raise_for_status(resp)
            return resp.json()["message"]["content"].strip()
        except requests.exceptions.Timeout:
            logger.error("Ollama request timed out.")
            raise
        except Exception as e:
            logger.error(f"Ollama chat error: {e}")
            raise

    def stream(
        self,
        messages: List[Dict[str, str]],
        system: Optional[str] = None,
        temperature: float = TEMPERATURE,
    ) -> Generator[str, None, None]:
        """
        Stream chat completion tokens as they arrive.

        Yields:
            Token strings one at a time.
        """
        payload = {
            "model": self.model,
            "messages": ([{"role": "system", "content": system}] if system else []) + messages,
            "stream": True,
            "options": {"temperature": temperature},
        }

        with requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            stream=True,
            timeout=self.timeout,
        ) as resp:
            self._raise_for_status(resp)
            for line in resp.iter_lines():
                if line:
                    chunk = json.loads(line)
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        break

    def count_tokens(self, text: str) -> int:
        """Rough token count (4 chars ≈ 1 token)."""
        return len(text) // 4
