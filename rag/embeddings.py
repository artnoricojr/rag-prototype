"""
Embedding model wrapper.

Uses sentence-transformers all-MiniLM-L6-v2 by default (384 dims, local).
Model is loaded once and reused across calls.
"""

from __future__ import annotations

from typing import Union

import numpy as np

_SINGLETON: dict[str, "EmbeddingModel"] = {}


class EmbeddingModel:
    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        from sentence_transformers import SentenceTransformer  # lazy import

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self.dim: int = self._model.get_sentence_embedding_dimension()

    # ------------------------------------------------------------------

    def encode(self, texts: Union[str, list[str]]) -> np.ndarray:
        """Return L2-normalised embeddings as float32 array (n, dim)."""
        single = isinstance(texts, str)
        batch = [texts] if single else texts
        vecs = self._model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        arr = np.array(vecs, dtype=np.float32)
        return arr[0] if single else arr

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode(query)

    def encode_documents(self, docs: list[str]) -> np.ndarray:
        return self.encode(docs)


def get_model(model_name: str = EmbeddingModel.DEFAULT_MODEL) -> EmbeddingModel:
    """Return (or create) a module-level singleton for the given model."""
    if model_name not in _SINGLETON:
        _SINGLETON[model_name] = EmbeddingModel(model_name)
    return _SINGLETON[model_name]
