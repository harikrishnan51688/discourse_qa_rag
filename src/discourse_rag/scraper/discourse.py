"""Production Discourse forum scraper for collecting solved Q&A threads."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from dateutil.relativedelta import relativedelta

from discourse_rag.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScrapeSummary:
    """Summary metrics from a Discourse scrape run."""

    topics_discovered: int
    topics_fetched_remote: int
    topics_loaded_cached: int
    qa_units_saved: int
    output_path: Path


def month_ranges(start: date, end: date) -> Iterator[tuple[str, str]]:
    """Yield (after, before) ISO date pairs, one month per chunk."""
    current = start
    while current < end:
        nxt = min(current + relativedelta(months=1), end)
        yield current.isoformat(), nxt.isoformat()
        current = nxt


def clean_html(raw_html: str) -> str:
    """Extract readable text from Discourse cooked HTML."""
    if not raw_html:
        return ""
    return BeautifulSoup(raw_html, "html.parser").get_text(separator="\n").strip()


def build_qa_unit(topic_data: dict[str, Any], base_url: str) -> dict[str, Any] | None:
    """Extract structured Q&A unit from a raw Discourse topic JSON payload."""
    posts = topic_data.get("post_stream", {}).get("posts", [])
    if not posts:
        return None

    question_post = posts[0]
    accepted = next((p for p in posts if p.get("accepted_answer")), None)
    fallback = next(
        (p for p in posts[1:] if p.get("username") != question_post.get("username")),
        None,
    )
    answer_post = accepted or fallback

    return {
        "topic_id": topic_data["id"],
        "title": topic_data.get("title", ""),
        "category_id": topic_data.get("category_id"),
        "url": f"{base_url.rstrip('/')}/t/{topic_data.get('slug', '')}/{topic_data['id']}",
        "created_at": topic_data.get("created_at"),
        "question": clean_html(question_post.get("cooked", "")),
        "question_author": question_post.get("username"),
        "answer": clean_html(answer_post.get("cooked", "")) if answer_post else None,
        "answer_author": answer_post.get("username") if answer_post else None,
        "is_accepted_answer": bool(accepted),
        "reply_count": len(posts) - 1,
        "all_replies": [
            {"author": p.get("username"), "text": clean_html(p.get("cooked", ""))}
            for p in posts[1:]
        ],
    }


class DiscourseScraper:
    """Resilient, rate-limit-aware Discourse topic scraper."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.discourse_base_url.rstrip("/")
        self.delay = settings.discourse_request_delay
        self.raw_dir = settings.raw_topics_dir
        self.qa_units_path = settings.qa_units_path

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": settings.discourse_user_agent,
                "Accept": "application/json",
            }
        )
        if settings.discourse_cookie:
            domain = urlparse(self.base_url).hostname or ""
            self.session.cookies.set("_t", settings.discourse_cookie, domain=domain)

    def _get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        max_retries: int = 5,
    ) -> dict[str, Any]:
        for attempt in range(max_retries):
            try:
                resp = self.session.get(url, params=params, timeout=20)
            except requests.RequestException as exc:
                backoff = min(2**attempt, 30)
                logger.warning(
                    "Request error on %s (%s). Retrying in %ss (%d/%d).",
                    url,
                    exc,
                    backoff,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(backoff)
                continue

            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", 10))
                logger.warning(
                    "Rate limited on %s; waiting %ss (%d/%d).",
                    url,
                    wait,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(wait)
                continue

            if 500 <= resp.status_code < 600:
                backoff = min(2**attempt, 30)
                logger.warning(
                    "Server error %s on %s; retrying in %ss (%d/%d).",
                    resp.status_code,
                    url,
                    backoff,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(backoff)
                continue

            resp.raise_for_status()
            time.sleep(self.delay)
            return resp.json()

        raise RuntimeError(f"Gave up after {max_retries} retries on {url}")

    def search_topic_ids(self, query: str) -> set[int]:
        """Paginate through Discourse /search.json to collect matching topic IDs."""
        topic_ids: set[int] = set()
        page = 1
        while True:
            data = self._get_json(f"{self.base_url}/search.json", params={"q": query, "page": page})
            topics = data.get("topics", [])
            if not topics:
                break
            for topic in topics:
                topic_ids.add(int(topic["id"]))
            logger.debug("Query %r page %d: +%d topics", query, page, len(topics))
            if len(topics) < 50:
                break
            page += 1
        return topic_ids

    def search_topic_ids_chunked(
        self,
        base_query: str,
        start_date: date,
        end_date: date,
    ) -> set[int]:
        """Split a search query into monthly windows to avoid Discourse search truncation."""
        all_ids: set[int] = set()
        for after, before in month_ranges(start_date, end_date):
            chunk_query = f"{base_query} after:{after} before:{before}"
            ids = self.search_topic_ids(chunk_query)
            logger.info("Window %s..%s -> %d topics", after, before, len(ids))
            all_ids.update(ids)
        return all_ids

    def _raw_path(self, topic_id: int) -> Path:
        return self.raw_dir / f"topic_{topic_id}.json"

    def load_raw_if_exists(self, topic_id: int) -> dict[str, Any] | None:
        path = self._raw_path(topic_id)
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)

    def save_raw(self, topic_id: int, data: dict[str, Any]) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        with self._raw_path(topic_id).open("w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)

    def fetch_topic(self, topic_id: int) -> dict[str, Any]:
        return self._get_json(f"{self.base_url}/t/{topic_id}.json")

    def rebuild_qa_units_from_cache(self) -> ScrapeSummary:
        """Rebuild qa_units.jsonl directly from existing raw topic JSON files."""
        if not self.raw_dir.exists():
            raise FileNotFoundError(f"Raw topics directory not found: {self.raw_dir}")

        raw_files = sorted(self.raw_dir.glob("topic_*.json"))
        qa_units: list[dict[str, Any]] = []
        for raw_file in raw_files:
            with raw_file.open(encoding="utf-8") as handle:
                topic_data = json.load(handle)
            unit = build_qa_unit(topic_data, self.base_url)
            if unit and unit.get("answer"):
                qa_units.append(unit)

        self._write_qa_units(qa_units)
        return ScrapeSummary(
            topics_discovered=len(raw_files),
            topics_fetched_remote=0,
            topics_loaded_cached=len(raw_files),
            qa_units_saved=len(qa_units),
            output_path=self.qa_units_path,
        )

    def _write_qa_units(self, qa_units: list[dict[str, Any]]) -> None:
        self.qa_units_path.parent.mkdir(parents=True, exist_ok=True)
        with self.qa_units_path.open("w", encoding="utf-8") as handle:
            for unit in qa_units:
                handle.write(json.dumps(unit, ensure_ascii=False) + "\n")

    def run(
        self,
        search_query: str | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        force_refresh: bool = False,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> ScrapeSummary:
        """Search Discourse, fetch uncached topics, and write qa_units.jsonl."""
        query = search_query or self.settings.discourse_search_query
        start = start_date or date.fromisoformat(self.settings.discourse_start_date)
        end = end_date or date.today()

        logger.info("Starting Discourse scrape: query=%r (%s to %s)", query, start, end)
        topic_ids = sorted(self.search_topic_ids_chunked(query, start, end))
        total = len(topic_ids)
        logger.info("Discovered %d unique topics.", total)

        qa_units: list[dict[str, Any]] = []
        fetched_remote = 0
        loaded_cached = 0

        for idx, topic_id in enumerate(topic_ids, 1):
            topic_data = None if force_refresh else self.load_raw_if_exists(topic_id)
            if topic_data is not None:
                loaded_cached += 1
            else:
                try:
                    topic_data = self.fetch_topic(topic_id)
                    self.save_raw(topic_id, topic_data)
                    fetched_remote += 1
                except requests.HTTPError as exc:
                    logger.warning("Skipping topic %d due to HTTP error: %s", topic_id, exc)
                    continue

            unit = build_qa_unit(topic_data, self.base_url)
            if unit and unit.get("answer"):
                qa_units.append(unit)

            if progress_callback:
                progress_callback(idx, total, f"Processed topic {topic_id}")

        self._write_qa_units(qa_units)
        logger.info(
            "Scrape complete: %d Q&A units saved to %s (remote=%d, cached=%d).",
            len(qa_units),
            self.qa_units_path,
            fetched_remote,
            loaded_cached,
        )
        return ScrapeSummary(
            topics_discovered=total,
            topics_fetched_remote=fetched_remote,
            topics_loaded_cached=loaded_cached,
            qa_units_saved=len(qa_units),
            output_path=self.qa_units_path,
        )
