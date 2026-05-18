"""
Retriever: wraps VectorStore + EmbeddingModel into a single query interface.
"""

from __future__ import annotations

from typing import Any

from .embeddings import EmbeddingModel, get_model
from .store import VectorStore


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        model: EmbeddingModel | None = None,
        top_k: int = 5,
    ) -> None:
        self.store = store
        self.model = model or get_model()
        self.top_k = top_k

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        source_filter: str | None = None,
        score_threshold: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Embed *query* and return the top-k most similar chunks."""
        q_vec = self.model.encode_query(query)
        results = self.store.search(
            q_vec,
            top_k=top_k or self.top_k,
            source_filter=source_filter,
        )
        if score_threshold > 0.0:
            results = [r for r in results if r["score"] >= score_threshold]
        return results

    def format_context(self, results: list[dict[str, Any]]) -> str:
        """Build a context string from retrieval results for the LLM prompt."""
        parts: list[str] = []
        for i, r in enumerate(results, 1):
            header = f"[{i}] Source: {r['source']} (chunk {r['chunk_index']}, score {r['score']:.3f})"
            parts.append(f"{header}\n{r['text']}")
        return "\n\n".join(parts)
