"""Vector store management backed by PostgreSQL and pgvector."""

from discourse_rag.vectorstore.pgvector_store import (
    CollectionStats,
    check_db_health,
    delete_topic_chunks,
    ensure_pgvector_extension,
    get_collection_stats,
    get_embeddings,
    get_engine,
    get_existing_topic_hashes,
    get_vector_store,
)

__all__ = [
    "CollectionStats",
    "check_db_health",
    "delete_topic_chunks",
    "ensure_pgvector_extension",
    "get_collection_stats",
    "get_embeddings",
    "get_engine",
    "get_existing_topic_hashes",
    "get_vector_store",
]
