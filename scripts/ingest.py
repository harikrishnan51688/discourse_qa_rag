"""CLI entrypoint for ingesting Discourse Q&A units into PostgreSQL + pgvector."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from discourse_rag.config import get_settings
from discourse_rag.ingestion import ingest_qa_units
from discourse_rag.logging_config import configure_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest Discourse Q&A JSONL into pgvector.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to qa_units.jsonl (defaults to DATA_DIR/qa_units.jsonl).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate the pgvector collection before ingesting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    configure_logging(settings.log_level)

    summary = ingest_qa_units(
        settings=settings,
        input_path=args.input,
        reset=args.reset,
    )
    print(
        f"Ingest complete: units_loaded={summary.units_loaded}, "
        f"topics_indexed={summary.topics_indexed}, "
        f"skipped_unchanged={summary.topics_skipped_unchanged}, "
        f"chunks_written={summary.chunks_written}, "
        f"total_chunks_in_store={summary.total_chunks_in_store}"
    )


if __name__ == "__main__":
    main()
