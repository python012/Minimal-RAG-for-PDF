"""Model provider factory for embeddings and chat LLM.

Supports two providers:
  - "dashscope" (default): DashScope embeddings (text-embedding-v4) + Qwen (qwen-plus)
  - "ollama": Local Ollama models

Environment variables:
  General:
    - MODEL_PROVIDER=dashscope|ollama

  DashScope:
    - DASHSCOPE_API_KEY
    - DASHSCOPE_EMBEDDING_MODEL (default: text-embedding-v4)
    - DASHSCOPE_CHAT_MODEL (default: qwen-plus)

  Ollama:
    - OLLAMA_BASE_URL (default: http://localhost:11434)
    - OLLAMA_EMBEDDING_MODEL (e.g., qwen3-embedding:8b)
    - OLLAMA_CHAT_MODEL (e.g., qwen3:14b)
"""

import os
from typing import Any

from langchain_community.embeddings.dashscope import DashScopeEmbeddings
from langchain_community.llms.tongyi import Tongyi


class SafeDashScopeEmbeddings(DashScopeEmbeddings):
    """Ensure embed_query returns a single embedding vector.

    Some versions may return different shapes or only support embed_documents.
    This wrapper guarantees consistent `embed_query(text) -> List[float]` behavior.
    """

    def embed_query(self, text: str):
        return super().embed_documents([text])[0]


class SafeTongyi(Tongyi):
    """Wrap Tongyi LLM to handle None responses gracefully.

    Sometimes DashScope API returns None instead of valid text.
    This wrapper ensures invoke() always returns a valid string.
    """

    def invoke(self, prompt: str, stop: list[str] | None = None, **kwargs) -> str:
        """Override invoke to handle None responses."""
        try:
            result = super().invoke(prompt, stop=stop, **kwargs)
            return result if result is not None else ""
        except Exception:
            # If invoke fails, return empty string instead of crashing
            return ""


def _require_env(name: str) -> str:
    """Get required environment variable or raise ValueError."""
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def get_embedding() -> Any:
    """Return LangChain Embeddings based on provider."""
    provider = os.getenv("MODEL_PROVIDER", "dashscope").lower()

    if provider == "dashscope":
        model = os.getenv("DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v4")
        _require_env("DASHSCOPE_API_KEY")
        return SafeDashScopeEmbeddings(model=model)

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_EMBEDDING_MODEL")
        if not model:
            raise ValueError("OLLAMA_EMBEDDING_MODEL is required when MODEL_PROVIDER=ollama")
        return OllamaEmbeddings(base_url=base_url, model=model)

    raise ValueError(f"Unknown MODEL_PROVIDER: {provider}")


def get_llm() -> Any:
    """Return LangChain chat LLM based on provider."""
    provider = os.getenv("MODEL_PROVIDER", "dashscope").lower()

    if provider == "dashscope":
        _require_env("DASHSCOPE_API_KEY")
        model = os.getenv("DASHSCOPE_CHAT_MODEL", "qwen-plus")
        return SafeTongyi(model=model, top_p=0.8)

    if provider == "ollama":
        from langchain_ollama import Ollama

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_CHAT_MODEL")
        if not model:
            raise ValueError("OLLAMA_CHAT_MODEL is required when MODEL_PROVIDER=ollama")
        return Ollama(base_url=base_url, model=model)

    raise ValueError(f"Unknown MODEL_PROVIDER: {provider}")
