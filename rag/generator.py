"""
Answer generators for the RAG pipeline.

Class hierarchy
---------------
  BaseGenerator           (ABC)
  ├── AnthropicGenerator  – Claude via the Anthropic SDK, with prompt caching
  └── OpenAIGenerator     – any OpenAI-compatible endpoint (OpenAI, Ollama,
                            vLLM, LM Studio, Together, Groq, …)

Generator = AnthropicGenerator   (backward-compat alias)
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


_SYSTEM_INSTRUCTIONS = """\
You are a helpful assistant that answers questions strictly based on the
provided context excerpts. Follow these rules:

1. Answer only from the context. If the answer is not there, say so clearly.
2. Cite the source name and chunk number for every claim, e.g. (source.txt §2).
3. Be concise and factual. Do not add information from outside the context.
4. If multiple excerpts support the answer, synthesise them cohesively.
"""


# ---------------------------------------------------------------------------
# Result dataclass (shared by all generators)
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    answer: str
    model: str
    input_tokens: int
    output_tokens: int
    cache_creation_tokens: int   # non-zero only for Anthropic
    cache_read_tokens: int       # non-zero only for Anthropic
    context_chunks: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __str__(self) -> str:
        return self.answer


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseGenerator(ABC):
    @abstractmethod
    def generate(
        self,
        query: str,
        context: str,
        context_chunks: list[dict[str, Any]] | None = None,
    ) -> GenerationResult: ...


# ---------------------------------------------------------------------------
# Anthropic (Claude) — prompt caching on system + context blocks
# ---------------------------------------------------------------------------

class AnthropicGenerator(BaseGenerator):
    DEFAULT_MODEL = "claude-sonnet-4-6"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 1024,
    ) -> None:
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])
        self.model = model
        self.max_tokens = max_tokens

    def generate(
        self,
        query: str,
        context: str,
        context_chunks: list[dict[str, Any]] | None = None,
    ) -> GenerationResult:
        """
        Caching strategy
        ----------------
        Both the static system instructions and the retrieved context are
        marked cache_control=ephemeral.  The first request writes the cache;
        subsequent requests within 5 minutes read from it.
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Context excerpts:\n\n{context}",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {
                        "type": "text",
                        "text": f"\nQuestion: {query}",
                    },
                ],
            }
        ]

        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[
                {
                    "type": "text",
                    "text": _SYSTEM_INSTRUCTIONS,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=messages,
        )

        usage = response.usage
        return GenerationResult(
            answer=response.content[0].text,
            model=response.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_creation_tokens=getattr(usage, "cache_creation_input_tokens", 0),
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0),
            context_chunks=context_chunks or [],
        )


# ---------------------------------------------------------------------------
# OpenAI-compatible — works with any endpoint that speaks the OpenAI API
# ---------------------------------------------------------------------------

class OpenAIGenerator(BaseGenerator):
    DEFAULT_MODEL = "gpt-4o-mini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 1024,
        base_url: str | None = None,
    ) -> None:
        """
        Parameters
        ----------
        api_key:   API key (falls back to OPENAI_API_KEY env var).
        model:     Model name as accepted by the endpoint.
        max_tokens: Maximum tokens to generate.
        base_url:  Override the API base URL for compatible endpoints, e.g.
                     - Ollama:    "http://localhost:11434/v1"
                     - LM Studio: "http://localhost:1234/v1"
                     - vLLM:      "http://localhost:8000/v1"
                     - Together:  "https://api.together.xyz/v1"
                     - Groq:      "https://api.groq.com/openai/v1"
        """
        from openai import OpenAI
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "ollama")
        kwargs: dict[str, Any] = {"api_key": resolved_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model = model
        self.max_tokens = max_tokens

    def generate(
        self,
        query: str,
        context: str,
        context_chunks: list[dict[str, Any]] | None = None,
    ) -> GenerationResult:
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": _SYSTEM_INSTRUCTIONS},
                {
                    "role": "user",
                    "content": f"Context excerpts:\n\n{context}\n\nQuestion: {query}",
                },
            ],
        )

        usage = response.usage
        return GenerationResult(
            answer=response.choices[0].message.content or "",
            model=response.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            cache_creation_tokens=0,
            cache_read_tokens=0,
            context_chunks=context_chunks or [],
        )


# Backward-compat alias
Generator = AnthropicGenerator
