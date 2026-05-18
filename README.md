# DuckDB RAG Prototype

A minimal, fully-local RAG pipeline using DuckDB VSS (HNSW) for vector search
and Claude for generation.

## Stack

| Component | Technology |
|-----------|-----------|
| Vector DB | DuckDB + VSS extension (HNSW, cosine) |
| Embeddings | `sentence-transformers` `all-MiniLM-L6-v2` (384-dim, local) |
| LLM | Anthropic Claude (claude-sonnet-4-6) |
| Caching | Claude prompt cache on system + context blocks |

## PowerShell execution policy

Running scripts requires an appropriate execution policy. Check your current policy and set it as needed:

```powershell
# Check current policy
Get-ExecutionPolicy

# Set policy for the current user only (recommended — no admin required)
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned

# Set policy for the current process only (temporary, reverts when the shell closes)
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# Set policy machine-wide (requires admin)
Set-ExecutionPolicy -Scope LocalMachine -ExecutionPolicy RemoteSigned
```

`RemoteSigned` allows locally-created scripts to run and requires downloaded scripts to be signed. `Bypass` is broader — use it only for isolated dev sessions.

To run a single script without changing the policy permanently:

```powershell
powershell -ExecutionPolicy Bypass -File .\your_script.ps1
```

## Quick start

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your API key
$env:ANTHROPIC_API_KEY = "sk-ant-..."

# 3. Run the interactive demo
python demo.py

# 4. Persist the index to disk
python demo.py --db rag.db

# 5. Non-interactive (preset questions only)
python demo.py --no-interactive
```

## Library usage

```python
from rag import RAGPipeline

pipeline = RAGPipeline(db_path="rag.db", top_k=5)

# Index documents
pipeline.index_directory("data/")
pipeline.index_file("my_doc.txt")
pipeline.index_text("Some inline text...", source="manual.txt")

# Query
result = pipeline.query("What is HNSW?")
print(result.answer)
print(f"Cache read tokens: {result.cache_read_tokens}")

# Inspect index
print(pipeline.stats())
```

## Project layout

```
rag_prototype/
├── rag/
│   ├── store.py        # DuckDB schema + HNSW CRUD
│   ├── embeddings.py   # sentence-transformers wrapper (singleton)
│   ├── ingest.py       # sliding-window chunker + file loaders
│   ├── retriever.py    # cosine similarity search + context formatter
│   ├── generator.py    # Claude API with prompt caching
│   └── pipeline.py     # top-level orchestration
├── data/               # sample documents
├── demo.py             # interactive CLI demo
└── requirements.txt
```

## Prompt caching

Two blocks are marked `cache_control: ephemeral`:

1. **System instructions** — static, always cached after first request.
2. **Retrieved context** — stable within a query session; cached across
   follow-up questions about the same documents.

This means the second query in a session pays for output tokens only —
no re-encoding the context.
