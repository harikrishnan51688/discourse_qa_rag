"""Unit tests for application Settings and provider resolution."""

from __future__ import annotations

from discourse_rag.config import Settings


def test_sqlalchemy_uri_escapes_password_and_uses_psycopg() -> None:
    settings = Settings(
        _env_file=None,
        postgres_user="user",
        postgres_password="p@ss/word",
        postgres_host="db",
        postgres_port=5432,
        postgres_db="ragdb",
        database_url="",
    )
    assert (
        settings.sqlalchemy_database_uri
        == "postgresql+psycopg://user:p%40ss%2Fword@db:5432/ragdb"
    )


def test_database_url_normalizes_postgresql_scheme() -> None:
    settings = Settings(
        _env_file=None,
        database_url="postgresql://alice:secret@pg:5432/mydb",
    )
    assert settings.sqlalchemy_database_uri == "postgresql+psycopg://alice:secret@pg:5432/mydb"


def test_available_providers_detection() -> None:
    settings = Settings(
        _env_file=None,
        groq_api_key="g-key",
        nvidia_api_key="",
        openai_api_key="o-key",
    )
    assert settings.get_available_providers() == ["groq", "openai"]
    assert settings.get_provider_config("groq").api_key == "g-key"
