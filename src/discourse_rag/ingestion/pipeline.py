"""Idempotent incremental ingestion pipeline into pgvector."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from langchain_core.documents import Document

from discourse_rag.config import Settings
from discourse_rag.ingestion.loader import load_qa_units, units_to_documents
from discourse_rag.vectorstore.pgvector_store import (
    delete_topic_chunks,
    get_collection_stats,
    get_existing_topic_hashes,
    get_vector_store,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestSummary:
    """Outcome summary from running the pgvector ingestion pipeline."""

    units_loaded: int
    topics_indexed: int
    topics_skipped_unchanged: int
    chunks_written: int
    total_chunks_in_store: int
    reset_performed: bool


def ingest_qa_units(
    settings: Settings,
    input_path: Path | None = None,
    reset: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> IngestSummary:
    """Ingest Discourse Q&A units into PostgreSQL + pgvector idempotently."""
    source_path = input_path or settings.qa_units_path
    units = load_qa_units(source_path)
    logger.info("Loaded %d Q&A units from %s", len(units), source_path)

    records = units_to_documents(
        units,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    vector_store = get_vector_store(settings)
    if reset:
        logger.warning(
            "Resetting pgvector collection %r before ingestion.",
            settings.pgvector_collection_name,
        )
        vector_store.delete_collection()
        vector_store = get_vector_store(settings)
        existing_hashes: dict[str, str] = {}
    else:
        existing_hashes = get_existing_topic_hashes(settings)

    # Group chunks by topic_id to compare hashes cleanly
    by_topic: dict[str, list[tuple[str, Document]]] = {}
    for doc_id, doc in records:
        topic_id = str(doc.metadata["topic_id"])
        by_topic.setdefault(topic_id, []).append((doc_id, doc))

    to_write: list[tuple[str, Document]] = []
    topics_to_update: list[str] = []
    skipped_topics = 0

    for topic_id, topic_records in by_topic.items():
        new_hash = str(topic_records[0][1].metadata["content_hash"])
        if not reset and existing_hashes.get(topic_id) == new_hash:
            skipped_topics += 1
            continue
        if not reset and topic_id in existing_hashes:
            topics_to_update.append(topic_id)
        to_write.extend(topic_records)

    if topics_to_update:
        removed = delete_topic_chunks(settings, topics_to_update)
        logger.info(
            "Removed %d stale chunks across %d updated topics.",
            removed,
            len(topics_to_update),
        )

    batch_size = settings.ingest_batch_size
    total_to_write = len(to_write)
    for start in range(0, total_to_write, batch_size):
        batch = to_write[start : start + batch_size]
        batch_ids = [doc_id for doc_id, _ in batch]
        batch_docs = [doc for _, doc in batch]
        vector_store.add_documents(documents=batch_docs, ids=batch_ids)
        processed = min(start + batch_size, total_to_write)
        logger.info("Embedded + stored %d/%d chunks", processed, total_to_write)
        if progress_callback:
            progress_callback(processed, total_to_write, "Indexing chunks into pgvector")

    stats = get_collection_stats(settings)
    topics_indexed = len(by_topic) - skipped_topics
    logger.info(
        "Ingestion complete: topics_indexed=%d, skipped=%d, chunks_written=%d, total_chunks=%d",
        topics_indexed,
        skipped_topics,
        total_to_write,
        stats.total_chunks,
    )
    return IngestSummary(
        units_loaded=len(units),
        topics_indexed=topics_indexed,
        topics_skipped_unchanged=skipped_topics,
        chunks_written=total_to_write,
        total_chunks_in_store=stats.total_chunks,
        reset_performed=reset,
    )
