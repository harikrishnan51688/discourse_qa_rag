"""Unit tests for Discourse text cleaning, Q&A document loading, and chunking."""

from __future__ import annotations

import json
from pathlib import Path

from discourse_rag.ingestion.loader import (
    build_qa_text,
    clean_text,
    load_qa_units,
    units_to_documents,
)


def test_clean_text_replaces_image_placeholders_and_excess_newlines() -> None:
    raw = "Here is a plot:\n\nScreenshot 2024-03-02 143857\n1034×444 10.5 KB\n\n\n\nThanks!"
    assert clean_text(raw) == "Here is a plot:\n\n[image]\n\nThanks!"


def test_units_to_documents_skips_unanswered_and_splits_long_threads() -> None:
    long_answer = " ".join(["variance"] * 600)
    units = [
        {
            "topic_id": 101,
            "title": "Short Thread",
            "url": "https://example.com/t/short/101",
            "category_id": 24,
            "created_at": "2024-05-01T10:00:00Z",
            "question": "What is E[X]?",
            "answer": "For Exp(lambda), E[X] = 1/lambda.",
            "is_accepted_answer": True,
            "reply_count": 2,
        },
        {
            "topic_id": 102,
            "title": "Unanswered Thread",
            "url": "https://example.com/t/empty/102",
            "question": "Anyone know?",
            "answer": "   ",
        },
        {
            "topic_id": 103,
            "title": "Long Thread",
            "url": "https://example.com/t/long/103",
            "question": "Explain variance properties",
            "answer": long_answer,
            "is_accepted_answer": False,
        },
    ]

    records = units_to_documents(units, chunk_size=500, chunk_overlap=50)
    ids = [doc_id for doc_id, _ in records]

    assert "101_chunk_0" in ids
    assert not any(doc_id.startswith("102_") for doc_id in ids)

    long_docs = [(doc_id, doc) for doc_id, doc in records if doc_id.startswith("103_")]
    assert len(long_docs) > 1
    assert long_docs[1][1].page_content.startswith("Title: Long Thread (cont.)")
    assert long_docs[0][1].metadata["total_chunks"] == len(long_docs)
    assert long_docs[0][1].metadata["content_hash"] == long_docs[1][1].metadata["content_hash"]


def test_load_qa_units_reads_jsonl(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "qa_units.jsonl"
    sample = {"topic_id": 1, "title": "Test", "question": "Q", "answer": "A"}
    jsonl_path.write_text(json.dumps(sample) + "\n\n", encoding="utf-8")

    loaded = load_qa_units(jsonl_path)
    assert len(loaded) == 1
    assert build_qa_text(loaded[0]) == "Title: Test\n\nQuestion: Q\n\nAnswer: A"
