"""
DuckDB RAG Demo
---------------
Index the sample docs in data/ then run an interactive Q&A loop.

Usage — Anthropic (default)
---------------------------
    $env:ANTHROPIC_API_KEY = "sk-ant-..."
    python demo.py

Usage — OpenAI
--------------
    $env:OPENAI_API_KEY = "sk-..."
    python demo.py --backend openai --model gpt-4o-mini

Usage — local Ollama
--------------------
    python demo.py --backend openai --model llama3 --base-url http://localhost:11434/v1

Usage — other flags
-------------------
    python demo.py --db rag.db          # persist index to disk
    python demo.py --top-k 3            # retrieve 3 chunks instead of 5
    python demo.py --no-interactive     # run preset questions only
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path


def _banner(backend: str, model: str) -> None:
    print("\n" + "=" * 60)
    print("  DuckDB RAG Prototype")
    print(f"  backend={backend}  model={model}")
    print("=" * 60 + "\n")


def _print_result(result: object, elapsed: float) -> None:
    from rag.generator import GenerationResult

    assert isinstance(result, GenerationResult)
    print(f"\n{'─' * 60}")
    print(result.answer)
    print(f"\n{'─' * 60}")
    cache_info = (
        f"cache_created={result.cache_creation_tokens}  "
        f"cache_read={result.cache_read_tokens}  "
        if result.cache_creation_tokens or result.cache_read_tokens
        else ""
    )
    print(
        f"  model={result.model}  "
        f"in={result.input_tokens}  out={result.output_tokens}  "
        f"{cache_info}elapsed={elapsed:.2f}s"
    )
    print(f"{'─' * 60}\n")


def _build_generator(args: argparse.Namespace) -> object:
    if args.backend == "anthropic":
        from rag.generator import AnthropicGenerator
        return AnthropicGenerator(
            api_key=args.api_key,
            model=args.model or AnthropicGenerator.DEFAULT_MODEL,
            max_tokens=args.max_tokens,
        )
    else:
        from rag.generator import OpenAIGenerator
        return OpenAIGenerator(
            api_key=args.api_key,
            model=args.model or OpenAIGenerator.DEFAULT_MODEL,
            max_tokens=args.max_tokens,
            base_url=args.base_url,
        )


def run(args: argparse.Namespace) -> None:
    from rag import RAGPipeline

    generator = _build_generator(args)
    _banner(args.backend, generator.model)  # type: ignore[union-attr]

    data_dir = Path(__file__).parent / "data"

    print("Loading embedding model (downloads on first run)…")
    pipeline = RAGPipeline(db_path=args.db, top_k=args.top_k, generator=generator)

    print(f"Indexing documents in {data_dir} …")
    ids = pipeline.index_directory(data_dir)
    stats = pipeline.stats()
    print(f"  Indexed {len(ids)} chunks from {len(stats['sources'])} source(s):")
    for src in stats["sources"]:
        print(f"    • {src}")
    print()

    preset_questions = [
        "What is DuckDB and how does it differ from traditional databases?",
        "How does the HNSW index work and what distance metrics does DuckDB VSS support?",
        "Explain chunking strategies for RAG and which one is recommended.",
        "How does prompt caching work in Claude and why is it useful for RAG?",
    ]

    if not args.interactive:
        for q in preset_questions:
            print(f"Q: {q}")
            t0 = time.perf_counter()
            result = pipeline.query(q)
            _print_result(result, time.perf_counter() - t0)
        pipeline.close()
        return

    print("Preset questions (press Enter to skip, type your own, or 'quit' to exit):\n")
    for i, q in enumerate(preset_questions, 1):
        print(f"  {i}. {q}")
    print()

    while True:
        try:
            raw = input("Question (or number 1-4, or 'quit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not raw or raw.lower() in {"quit", "exit", "q"}:
            break

        if raw.isdigit() and 1 <= int(raw) <= len(preset_questions):
            question = preset_questions[int(raw) - 1]
            print(f"  → {question}")
        else:
            question = raw

        t0 = time.perf_counter()
        result = pipeline.query(question)
        _print_result(result, time.perf_counter() - t0)

    pipeline.close()
    print("Bye!")


def main() -> None:
    parser = argparse.ArgumentParser(description="DuckDB RAG demo")
    parser.add_argument("--db", default=":memory:", help="DuckDB file path (default: in-memory)")
    parser.add_argument("--top-k", type=int, default=5, dest="top_k")
    parser.add_argument(
        "--no-interactive", action="store_false", dest="interactive",
        help="Run preset questions only, no REPL",
    )

    # Generator selection
    parser.add_argument(
        "--backend", choices=["anthropic", "openai"], default="anthropic",
        help="LLM backend (default: anthropic)",
    )
    parser.add_argument(
        "--model", default=None,
        help="Model name (defaults: claude-sonnet-4-6 / gpt-4o-mini)",
    )
    parser.add_argument(
        "--base-url", default=None, dest="base_url",
        help="Override API base URL for OpenAI-compatible endpoints "
             "(e.g. http://localhost:11434/v1 for Ollama)",
    )
    parser.add_argument("--api-key", default=None, dest="api_key")
    parser.add_argument("--max-tokens", type=int, default=1024, dest="max_tokens")

    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
