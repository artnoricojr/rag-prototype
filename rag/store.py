"""
DuckDB vector store with VSS (HNSW) index.

Schema
------
documents
  id          VARCHAR PRIMARY KEY
  source      VARCHAR          -- filename / URL
  chunk_index INTEGER          -- position within source
  text        VARCHAR          -- raw chunk text
  embedding   FLOAT[384]       -- sentence-transformers all-MiniLM-L6-v2
  metadata    JSON             -- arbitrary key/value bag
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import duckdb
import numpy as np


_DDL = """
INSTALL vss;
LOAD vss;

CREATE TABLE IF NOT EXISTS documents (
    id          VARCHAR PRIMARY KEY,
    source      VARCHAR,
    chunk_index INTEGER,
    text        VARCHAR,
    embedding   FLOAT[384],
    metadata    JSON
);
"""

_HNSW = """
CREATE INDEX IF NOT EXISTS hnsw_embedding
    ON documents USING HNSW (embedding)
    WITH (metric = 'cosine');
"""


class VectorStore:
    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self.con = duckdb.connect(self.db_path)
        self._init()

    def _init(self) -> None:
        self.con.execute("INSTALL vss;")
        self.con.execute("LOAD vss;")
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id          VARCHAR PRIMARY KEY,
                source      VARCHAR,
                chunk_index INTEGER,
                text        VARCHAR,
                embedding   FLOAT[384],
                metadata    JSON
            );
        """)
        # HNSW index is created lazily after first insert (requires rows)
        self._index_created = self._index_exists()

    def _index_exists(self) -> bool:
        result = self.con.execute(
            "SELECT COUNT(*) FROM duckdb_indexes() WHERE index_name = 'hnsw_embedding'"
        ).fetchone()
        return result[0] > 0  # type: ignore[index]

    def _ensure_index(self) -> None:
        if not self._index_created:
            row_count = self.con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]  # type: ignore[index]
            if row_count > 0:
                self.con.execute(_HNSW)
                self._index_created = True

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add(
        self,
        text: str,
        embedding: np.ndarray,
        source: str = "",
        chunk_index: int = 0,
        metadata: dict[str, Any] | None = None,
        doc_id: str | None = None,
    ) -> str:
        doc_id = doc_id or str(uuid.uuid4())
        vec = embedding.astype(np.float32).tolist()
        self.con.execute(
            """
            INSERT OR REPLACE INTO documents
                (id, source, chunk_index, text, embedding, metadata)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [doc_id, source, chunk_index, text, vec, json.dumps(metadata or {})],
        )
        # Rebuild index flag so next search triggers creation
        self._index_created = False
        return doc_id

    def add_batch(self, records: list[dict[str, Any]]) -> list[str]:
        ids = []
        for rec in records:
            ids.append(
                self.add(
                    text=rec["text"],
                    embedding=rec["embedding"],
                    source=rec.get("source", ""),
                    chunk_index=rec.get("chunk_index", 0),
                    metadata=rec.get("metadata"),
                    doc_id=rec.get("id"),
                )
            )
        return ids

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        self._ensure_index()
        vec = query_embedding.astype(np.float32).tolist()

        where = "WHERE source = ?" if source_filter else ""
        params: list[Any] = [vec, top_k]
        if source_filter:
            params = [vec, source_filter, top_k]

        sql = f"""
            SELECT
                id,
                source,
                chunk_index,
                text,
                metadata,
                array_cosine_similarity(embedding, ?::FLOAT[384]) AS score
            FROM documents
            {where}
            ORDER BY score DESC
            LIMIT ?
        """
        rows = self.con.execute(sql, params).fetchall()
        cols = ["id", "source", "chunk_index", "text", "metadata", "score"]
        results = []
        for row in rows:
            d = dict(zip(cols, row))
            d["metadata"] = json.loads(d["metadata"]) if d["metadata"] else {}
            results.append(d)
        return results

    def count(self) -> int:
        return self.con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]  # type: ignore[index]

    def sources(self) -> list[str]:
        rows = self.con.execute(
            "SELECT DISTINCT source FROM documents ORDER BY source"
        ).fetchall()
        return [r[0] for r in rows]

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
