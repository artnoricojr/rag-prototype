"""
Document loading and chunking.

Supported inputs
----------------
  - Plain text strings
  - .txt files
  - .md files

Chunking strategy: sliding window with configurable size and overlap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _sliding_chunks(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Split *text* into word-based chunks with overlap."""
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_text(
    text: str,
    source: str = "",
    chunk_size: int = 256,
    overlap: int = 32,
    metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return a list of chunk dicts ready for embedding + storage."""
    raw_chunks = _sliding_chunks(text.strip(), chunk_size, overlap)
    return [
        {
            "text": chunk,
            "source": source,
            "chunk_index": i,
            "metadata": {**(metadata or {}), "char_count": len(chunk)},
        }
        for i, chunk in enumerate(raw_chunks)
    ]


def load_file(
    path: str | Path,
    chunk_size: int = 256,
    overlap: int = 32,
    extra_metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Load a .txt or .md file and return chunks."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)

    text = p.read_text(encoding="utf-8")
    return chunk_text(
        text,
        source=p.name,
        chunk_size=chunk_size,
        overlap=overlap,
        metadata={"path": str(p), **(extra_metadata or {})},
    )


def load_directory(
    directory: str | Path,
    extensions: tuple[str, ...] = (".txt", ".md"),
    chunk_size: int = 256,
    overlap: int = 32,
) -> list[dict[str, Any]]:
    """Recursively load all matching files under *directory*."""
    d = Path(directory)
    all_chunks: list[dict[str, Any]] = []
    for p in sorted(d.rglob("*")):
        if p.suffix in extensions and p.is_file():
            all_chunks.extend(load_file(p, chunk_size=chunk_size, overlap=overlap))
    return all_chunks
