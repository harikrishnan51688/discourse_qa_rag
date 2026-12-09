"""CLI sanity-check for pgvector retrieval quality."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from discourse_rag.config import get_settings
from discourse_rag.logging_config import configure_logging
from discourse_rag.vectorstore import get_collection_stats, get_vector_store

DEFAULT_TEST_QUERIES = [
    "How do I calculate expected value of an exponential distribution?",
    "What is the difference between CDF and PDF?",
    "Why is the integral from negative infinity to x?",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check pgvector retrieval results.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results per query.")
    parser.add_argument(
        "--query",
        action="append",
        dest="queries",
        help="Custom test query (can be specified multiple times).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    configure_logging(settings.log_level)

    stats = get_collection_stats(settings)
    print(
        f"Collection '{stats.collection_name}': "
        f"{stats.unique_topics} unique topics, {stats.total_chunks} chunks.\n"
    )

    store = get_vector_store(settings)
    queries = args.queries or DEFAULT_TEST_QUERIES

    for query in queries:
        print("=" * 80)
        print(f"QUERY: {query}")
        print("=" * 80)
        results = store.similarity_search_with_relevance_scores(query, k=args.top_k)
        for rank, (doc, score) in enumerate(results, 1):
            meta = doc.metadata or {}
            preview = doc.page_content.replace("\n", " ")[:200]
            print(f"\n  #{rank}  similarity={score:.3f}  {meta.get('title', 'Untitled')}")
            print(f"       {meta.get('url', '')}")
            print(f"       {preview}...")
        print()


if __name__ == "__main__":
    main()
