"""LLM provider adapters: Protocol + Ollama and OpenAI-compatible implementations."""

from ira.adapters.llm.base import LLMProvider, LLMResponse, LLMToolCall
from ira.adapters.llm.ollama import OllamaProvider
from ira.adapters.llm.openai_compat import OpenAICompatProvider

__all__ = [
    "LLMProvider",
    "LLMResponse",
    "LLMToolCall",
    "OllamaProvider",
    "OpenAICompatProvider",
]
