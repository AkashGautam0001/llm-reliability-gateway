"""LLM Reliability Gateway: one OpenAI-compatible API over multiple LLM providers."""

from importlib.metadata import version

__version__ = version("llm-reliability-gateway")

__all__ = ["__version__"]
