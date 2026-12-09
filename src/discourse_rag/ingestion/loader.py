"""Load, clean, hash, and chunk Discourse Q&A units into LangChain Documents."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Matches Discourse's image-upload placeholder text, e.g.:
# "Screenshot 2024-03-02 143857\n1034×444 10.5 KB"
IMAGE_PLACEHOLDER_RE = re.compile(
    r"^[\w\-. ]+\n\d+×\d+ [\d.]+ (?:KB|MB)$",
    re.MULTILINE,
)


def clean_text(text: str | None) -> str:
    """Normalize Discourse text by replacing image placeholders and excess blank lines."""
    if not text:
        return ""
    cleaned = IMAGE_PLACEHOLDER_RE.sub("[image]", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def load_qa_units(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL records from qa_units.jsonl."""
    if not path.exists():
        raise FileNotFoundError(f"Q&A units file not found: {path}")

    units: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                units.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return units


def build_qa_text(unit: dict[str, Any]) -> str:
    """Format a Discourse Q&A unit into a canonical embeddable text block."""
    title = (unit.get("title") or "").strip()
    question = clean_text(unit.get("question"))
    answer = clean_text(unit.get("answer"))
    return f"Title: {title}\n\nQuestion: {question}\n\nAnswer: {answer}"


def compute_content_hash(unit: dict[str, Any], full_text: str) -> str:
    """Compute a deterministic hash for incremental change detection."""
    payload = json.dumps(
        {
            "text": full_text,
            "url": unit.get("url") or "",
            "is_accepted_answer": bool(unit.get("is_accepted_answer", False)),
            "reply_count": int(unit.get("reply_count") or 0),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def units_to_documents(
    units: list[dict[str, Any]],
    chunk_size: int = 1800,
    chunk_overlap: int = 200,
) -> list[tuple[str, Document]]:
    """Convert raw Q&A units into (deterministic_id, Document) pairs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    records: list[tuple[str, Document]] = []
    for unit in units:
        answer = clean_text(unit.get("answer"))
        if not answer:
            continue

        topic_id = str(unit["topic_id"])
        title = (unit.get("title") or "").strip()
        full_text = build_qa_text(unit)
        content_hash = compute_content_hash(unit, full_text)

        base_metadata: dict[str, Any] = {
            "topic_id": topic_id,
            "title": title,
            "url": unit.get("url") or "",
            "category_id": int(unit.get("category_id") or 0),
            "created_at": unit.get("created_at") or "",
            "is_accepted_answer": bool(unit.get("is_accepted_answer", False)),
            "reply_count": int(unit.get("reply_count") or 0),
            "question_author": unit.get("question_author") or "",
            "answer_author": unit.get("answer_author") or "",
            "content_hash": content_hash,
        }

        if len(full_text) <= chunk_size:
            chunks = [full_text]
        else:
            raw_chunks = splitter.split_text(full_text)
            chunks = []
            for idx, chunk in enumerate(raw_chunks):
                if idx > 0 and title and not chunk.startswith("Title:"):
                    chunks.append(f"Title: {title} (cont.)\n\n{chunk}")
                else:
                    chunks.append(chunk)

        total_chunks = len(chunks)
        for idx, chunk_text in enumerate(chunks):
            doc_id = f"{topic_id}_chunk_{idx}"
            meta = {
                **base_metadata,
                "chunk_index": idx,
                "total_chunks": total_chunks,
            }
            records.append((doc_id, Document(page_content=chunk_text, metadata=meta)))

    return records
