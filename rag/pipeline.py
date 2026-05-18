"""
RAGPipeline: top-level orchestration.

Usage — Anthropic (default)
---------------------------
    pipeline = RAGPipeline(db_path="rag.db")

Usage — OpenAI-compatible endpoint
-----------------------------------
    from rag.generator import OpenAIGenerator

    pipeline = RAGPipeline(
        generator=OpenAIGenerator(
            model="llama3",
            base_url="http://localhost:11434/v1",
        )
    )

    result = pipeline.query("What is X?")
    print(result.answer)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .embeddings import EmbeddingModel, get_model
from .generator import AnthropicGenerator, BaseGenerator, GenerationResult
from .ingest import chunk_text, load_directory, load_file
from .retriever import Retriever
from .store import VectorStore


class RAGPipeline:
    def __init__(
        self,
        db_path: str | Path = ":memory:",
        embed_model_name: str = EmbeddingModel.DEFAULT_MODEL,
        top_k: int = 5,
        chunk_size: int = 256,
        chunk_overlap: int = 32,
        # Pass a pre-built generator, or leave None to auto-build AnthropicGenerator
        generator: BaseGenerator | None = None,
        # Convenience params used only when generator=None (Anthropic defaults)
        anthropic_api_key: str | None = None,
        llm_model: str = AnthropicGenerator.DEFAULT_MODEL,
        max_tokens: int = 1024,
    ) -> None:
        self.store = VectorStore(db_path)
        self.embed_model = get_model(embed_model_name)
        self.retriever = Retriever(self.store, self.embed_model, top_k=top_k)
        self.generator: BaseGenerator = generator or AnthropicGenerator(
            api_key=anthropic_api_key,
            model=llm_model,
            max_tokens=max_tokens,
        )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def _embed_and_store(self, chunks: list[dict[str, Any]]) -> list[str]:
        if not chunks:
            return []
        texts = [c["text"] for c in chunks]
        embeddings = self.embed_model.encode_documents(texts)
        records = [
            {**chunk, "embedding": embeddings[i]}
            for i, chunk in enumerate(chunks)
        ]
        return self.store.add_batch(records)

    def index_text(
        self,
        text: str,
        source: str = "inline",
        metadata: dict[str, Any] | None = None,
    ) -> list[str]:
        chunks = chunk_text(
            text,
            source=source,
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
            metadata=metadata,
        )
        return self._embed_and_store(chunks)

    def index_file(self, path: str | Path) -> list[str]:
        chunks = load_file(path, chunk_size=self.chunk_size, overlap=self.chunk_overlap)
        return self._embed_and_store(chunks)

    def index_directory(
        self,
        directory: str | Path,
        extensions: tuple[str, ...] = (".txt", ".md"),
    ) -> list[str]:
        chunks = load_directory(
            directory,
            extensions=extensions,
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
        )
        return self._embed_and_store(chunks)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        top_k: int | None = None,
        source_filter: str | None = None,
        score_threshold: float = 0.0,
    ) -> GenerationResult:
        results = self.retriever.retrieve(
            question,
            top_k=top_k,
            source_filter=source_filter,
            score_threshold=score_threshold,
        )
        context = self.retriever.format_context(results)
        return self.generator.generate(question, context, context_chunks=results)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        return {
            "total_chunks": self.store.count(),
            "sources": self.store.sources(),
        }

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "RAGPipeline":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
