"""Interactive CLI chat interface powered by the LangGraph RAG service."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from discourse_rag.config import ProviderName, get_settings
from discourse_rag.logging_config import configure_logging
from discourse_rag.rag import RAGService
from discourse_rag.vectorstore import get_collection_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive Discourse RAG CLI.")
    parser.add_argument(
        "--provider",
        choices=["groq", "nvidia", "openai"],
        default=None,
        help="LLM provider override.",
    )
    parser.add_argument("--model", type=str, default=None, help="Model name override.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    configure_logging(settings.log_level)

    provider: ProviderName = args.provider or settings.default_llm_provider
    stats = get_collection_stats(settings)
    print(
        f"Connected to pgvector '{stats.collection_name}' "
        f"({stats.unique_topics} topics / {stats.total_chunks} chunks)."
    )
    print(f"Using provider={provider}. Ask a question (Ctrl+C to quit).\n")

    rag = RAGService(settings)
    thread_id = str(uuid.uuid4())

    while True:
        try:
            query = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break
        if not query:
            continue

        result = rag.ask(
            question=query,
            thread_id=thread_id,
            provider=provider,
            model_name=args.model,
        )
        print(f"\n{result.answer}\n")
        if result.sources:
            print("Sources:")
            for src in result.sources:
                print(f"  - {src['title']} (similarity {src['similarity']:.2f})")
                print(f"    {src['url']}")
        print()


if __name__ == "__main__":
    main()
