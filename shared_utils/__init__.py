"""
Shared utilities for all LLM Research projects.
These are identical files that can be shared across projects.
"""

__all__ = ["EmbeddingEncoder", "OllamaClient", "CoTReasoningEngine", "OllamaExplanationGenerator"]


def __getattr__(name):
    """Lazy imports to avoid dependency issues."""
    if name == "EmbeddingEncoder":
        from .encoder import EmbeddingEncoder
        return EmbeddingEncoder
    elif name == "OllamaClient":
        from .ollama_llm import OllamaClient
        return OllamaClient
    elif name == "CoTReasoningEngine":
        from .ollama_llm import CoTReasoningEngine
        return CoTReasoningEngine
    elif name == "OllamaExplanationGenerator":
        from .ollama_llm import OllamaExplanationGenerator
        return OllamaExplanationGenerator
    raise AttributeError(f"module 'shared_utils' has no attribute '{name}'")
