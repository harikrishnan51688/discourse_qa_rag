"""PostgreSQL + pgvector integration using LangChain PGVector."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres.vectorstores import DistanceStrategy, PGVector
from sqlalchemy import bindparam, create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from discourse_rag.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CollectionStats:
    """Operational metrics for the pgvector collection."""

    collection_name: str
    total_chunks: int
    unique_topics: int
    accepted_answer_chunks: int
    earliest_created_at: str | None
    latest_created_at: str | None


@lru_cache(maxsize=4)
def get_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    """Return a cached HuggingFaceEmbeddings instance."""
    logger.info("Loading embedding model: %s", model_name)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=4)
def get_engine(database_uri: str) -> Engine:
    """Return a pooled SQLAlchemy engine for PostgreSQL."""
    return create_engine(
        database_uri,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )


def ensure_pgvector_extension(database_uri: str) -> None:
    """Ensure the pgvector extension is enabled in the target database."""
    engine = get_engine(database_uri)
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))


def check_db_health(settings: Settings) -> tuple[bool, str]:
    """Verify PostgreSQL connectivity and pgvector extension availability."""
    try:
        engine = get_engine(settings.sqlalchemy_database_uri)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            ext = conn.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            ).scalar()
        if ext != 1:
            return False, "Connected to PostgreSQL, but 'vector' extension is not installed."
        return True, "PostgreSQL + pgvector healthy"
    except SQLAlchemyError as exc:
        return False, f"Database connection failed: {exc}"


def get_vector_store(settings: Settings) -> PGVector:
    """Instantiate a LangChain PGVector store configured for cosine similarity."""
    ensure_pgvector_extension(settings.sqlalchemy_database_uri)
    embeddings = get_embeddings(settings.embedding_model)
    return PGVector(
        embeddings=embeddings,
        collection_name=settings.pgvector_collection_name,
        connection=settings.sqlalchemy_database_uri,
        distance_strategy=DistanceStrategy.COSINE,
        use_jsonb=True,
        create_extension=True,
    )


def get_existing_topic_hashes(settings: Settings) -> dict[str, str]:
    """Return mapping of topic_id -> content_hash already indexed in the collection."""
    engine = get_engine(settings.sqlalchemy_database_uri)
    query = text(
        """
        SELECT DISTINCT
            e.cmetadata->>'topic_id' AS topic_id,
            e.cmetadata->>'content_hash' AS content_hash
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = :collection_name
          AND e.cmetadata->>'topic_id' IS NOT NULL
        """
    )
    try:
        with engine.connect() as conn:
            rows = conn.execute(
                query, {"collection_name": settings.pgvector_collection_name}
            ).fetchall()
        return {str(row.topic_id): (row.content_hash or "") for row in rows}
    except SQLAlchemyError:
        # Tables may not exist yet before first ingestion
        return {}


def delete_topic_chunks(settings: Settings, topic_ids: list[str]) -> int:
    """Delete all stored chunks belonging to the given topic IDs."""
    if not topic_ids:
        return 0
    engine = get_engine(settings.sqlalchemy_database_uri)
    stmt = text(
        """
        DELETE FROM langchain_pg_embedding e
        USING langchain_pg_collection c
        WHERE e.collection_id = c.uuid
          AND c.name = :collection_name
          AND e.cmetadata->>'topic_id' IN :topic_ids
        """
    ).bindparams(bindparam("topic_ids", expanding=True))
    deleted = 0
    with engine.begin() as conn:
        for idx in range(0, len(topic_ids), 500):
            batch = topic_ids[idx : idx + 500]
            result = conn.execute(
                stmt,
                {
                    "collection_name": settings.pgvector_collection_name,
                    "topic_ids": batch,
                },
            )
            deleted += int(result.rowcount or 0)
    return deleted


def get_collection_stats(settings: Settings) -> CollectionStats:
    """Fetch summary statistics for the active pgvector collection."""
    engine = get_engine(settings.sqlalchemy_database_uri)
    query = text(
        """
        SELECT
            COUNT(*)::int AS total_chunks,
            COUNT(DISTINCT e.cmetadata->>'topic_id')::int AS unique_topics,
            COUNT(*) FILTER (
                WHERE (e.cmetadata->>'is_accepted_answer')::boolean IS TRUE
            )::int AS accepted_answer_chunks,
            MIN(NULLIF(e.cmetadata->>'created_at', '')) AS earliest_created_at,
            MAX(NULLIF(e.cmetadata->>'created_at', '')) AS latest_created_at
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = :collection_name
        """
    )
    try:
        with engine.connect() as conn:
            row = conn.execute(
                query, {"collection_name": settings.pgvector_collection_name}
            ).fetchone()
        if not row:
            return CollectionStats(
                collection_name=settings.pgvector_collection_name,
                total_chunks=0,
                unique_topics=0,
                accepted_answer_chunks=0,
                earliest_created_at=None,
                latest_created_at=None,
            )
        return CollectionStats(
            collection_name=settings.pgvector_collection_name,
            total_chunks=row.total_chunks or 0,
            unique_topics=row.unique_topics or 0,
            accepted_answer_chunks=row.accepted_answer_chunks or 0,
            earliest_created_at=row.earliest_created_at,
            latest_created_at=row.latest_created_at,
        )
    except SQLAlchemyError:
        return CollectionStats(
            collection_name=settings.pgvector_collection_name,
            total_chunks=0,
            unique_topics=0,
            accepted_answer_chunks=0,
            earliest_created_at=None,
            latest_created_at=None,
        )
