"""Check model availability without initializing retrieval models."""

import requests

from config import LLM_PROVIDER, GROQ_API_KEY, GROQ_BASE_URL, GROQ_MODEL, OLLAMA_BASE_URL, OLLAMA_MODEL


def get_llm_status() -> dict:
    groq = LLM_PROVIDER == "groq"
    model = GROQ_MODEL if groq else OLLAMA_MODEL
    connected = available = False
    if LLM_PROVIDER == "ollama" or (groq and GROQ_API_KEY):
        try:
            url = f"{GROQ_BASE_URL.rstrip('/')}/models" if groq else f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags"
            headers = {"Authorization": f"Bearer {GROQ_API_KEY}"} if groq else {}
            with requests.get(url, headers=headers, timeout=5 if groq else 2) as response:
                response.raise_for_status()
                connected = True
                data = response.json()
                if groq:
                    available = any(item.get("id") == model for item in data.get("data", []))
                else:
                    available = any(
                        item.get("name", "").split(":")[0] == model.split(":")[0]
                        for item in data.get("models", [])
                    )
        except (requests.RequestException, ValueError):
            pass
    return {
        "provider": LLM_PROVIDER,
        "model": model,
        "llm_connected": connected,
        "ollama_connected": connected if not groq else False,
        "model_available": available,
    }
