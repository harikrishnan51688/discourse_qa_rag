"""Ingestion pipeline for Discourse Q&A documents."""

from discourse_rag.ingestion.loader import (
    build_qa_text,
    clean_text,
    compute_content_hash,
    load_qa_units,
    units_to_documents,
)
from discourse_rag.ingestion.pipeline import IngestSummary, ingest_qa_units

__all__ = [
    "IngestSummary",
    "build_qa_text",
    "clean_text",
    "compute_content_hash",
    "ingest_qa_units",
    "load_qa_units",
    "units_to_documents",
]
