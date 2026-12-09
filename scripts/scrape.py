"""CLI entrypoint for scraping Discourse Q&A threads."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from discourse_rag.config import get_settings
from discourse_rag.logging_config import configure_logging
from discourse_rag.scraper import DiscourseScraper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape solved Discourse Q&A topics.")
    parser.add_argument("--query", type=str, default=None, help="Discourse search query override.")
    parser.add_argument("--start-date", type=str, default=None, help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", type=str, default=None, help="End date (YYYY-MM-DD).")
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-fetch raw topic JSON files even if cached locally.",
    )
    parser.add_argument(
        "--rebuild-only",
        action="store_true",
        help="Rebuild qa_units.jsonl from local raw_topics cache without network calls.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    configure_logging(settings.log_level)
    scraper = DiscourseScraper(settings)

    if args.rebuild_only:
        summary = scraper.rebuild_qa_units_from_cache()
    else:
        start = date.fromisoformat(args.start_date) if args.start_date else None
        end = date.fromisoformat(args.end_date) if args.end_date else None
        summary = scraper.run(
            search_query=args.query,
            start_date=start,
            end_date=end,
            force_refresh=args.force_refresh,
        )

    print(
        f"Scrape complete: discovered={summary.topics_discovered}, "
        f"remote={summary.topics_fetched_remote}, cached={summary.topics_loaded_cached}, "
        f"qa_units={summary.qa_units_saved} -> {summary.output_path}"
    )


if __name__ == "__main__":
    main()
