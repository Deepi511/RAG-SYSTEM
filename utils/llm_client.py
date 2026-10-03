"""Select the configured chat provider for all pipeline agents."""

from config import LLM_PROVIDER
from utils.groq_client import GroqClient
from utils.ollama_client import OllamaClient


def create_llm_client() -> OllamaClient | GroqClient:
    if LLM_PROVIDER == "groq":
        return GroqClient()
    if LLM_PROVIDER == "ollama":
        return OllamaClient()
    raise ValueError("LLM_PROVIDER must be 'ollama' or 'groq'.")
