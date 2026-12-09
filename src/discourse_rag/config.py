"""Centralized application configuration using Pydantic Settings."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote_plus

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["groq", "nvidia", "openai"]


@dataclass(frozen=True)
class ProviderConfig:
    """Resolved connection configuration for an OpenAI-compatible LLM provider."""

    name: ProviderName
    api_key: str
    base_url: str
    model: str


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- LLM Providers ---
    default_llm_provider: ProviderName = "groq"

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com/openai/v1"

    nvidia_api_key: str = ""
    nvidia_model: str = "moonshotai/kimi-k3"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"

    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_request_timeout: float = Field(default=60.0, gt=0.0)

    # --- PostgreSQL / pgvector ---
    postgres_user: str = "raguser"
    postgres_password: str = "ragpass"
    postgres_db: str = "discourse_rag"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    database_url: str = ""
    pgvector_collection_name: str = "forum_qa"

    # --- Embeddings & Retrieval ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    top_k: int = Field(default=4, ge=1, le=20)
    min_similarity: float = Field(default=0.45, ge=0.0, le=1.0)
    chunk_size: int = Field(default=1800, ge=256, le=8000)
    chunk_overlap: int = Field(default=200, ge=0, le=1000)
    ingest_batch_size: int = Field(default=64, ge=1, le=500)

    # --- Discourse Scraper ---
    discourse_base_url: str = "https://discourse.onlinedegree.iitm.ac.in"
    discourse_search_query: str = "#courses:stats2-kb status:solved"
    discourse_start_date: str = "2024-01-01"
    discourse_cookie: str = ""
    discourse_request_delay: float = Field(default=1.5, ge=0.1)
    discourse_user_agent: str = "discourse-rag-pipeline/1.0"
    data_dir: Path = Path("discourse_data")

    # --- Logging ---
    log_level: str = "INFO"

    @property
    def sqlalchemy_database_uri(self) -> str:
        """Return SQLAlchemy psycopg3 connection string."""
        if self.database_url:
            uri = self.database_url.strip()
            if uri.startswith("postgresql://"):
                return uri.replace("postgresql://", "postgresql+psycopg://", 1)
            return uri
        user = quote_plus(self.postgres_user)
        password = quote_plus(self.postgres_password)
        return (
            f"postgresql+psycopg://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def qa_units_path(self) -> Path:
        return self.data_dir / "qa_units.jsonl"

    @property
    def raw_topics_dir(self) -> Path:
        return self.data_dir / "raw_topics"

    def _provider_map(self) -> dict[ProviderName, ProviderConfig]:
        return {
            "groq": ProviderConfig(
                name="groq",
                api_key=self.groq_api_key.strip(),
                base_url=self.groq_base_url.strip(),
                model=self.groq_model.strip(),
            ),
            "nvidia": ProviderConfig(
                name="nvidia",
                api_key=self.nvidia_api_key.strip(),
                base_url=self.nvidia_base_url.strip(),
                model=self.nvidia_model.strip(),
            ),
            "openai": ProviderConfig(
                name="openai",
                api_key=self.openai_api_key.strip(),
                base_url=self.openai_base_url.strip(),
                model=self.openai_model.strip(),
            ),
        }

    def get_provider_config(self, provider: ProviderName | None = None) -> ProviderConfig:
        """Resolve configuration for the requested (or default) provider."""
        target: ProviderName = provider or self.default_llm_provider
        providers = self._provider_map()
        if target not in providers:
            raise ValueError(f"Unsupported LLM provider: {target!r}")
        return providers[target]

    def get_available_providers(self) -> list[ProviderName]:
        """Return providers that currently have a non-empty API key configured."""
        return [name for name, cfg in self._provider_map().items() if cfg.api_key]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application Settings instance."""
    return Settings()
