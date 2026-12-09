"""State and result schemas for the LangGraph RAG workflow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from discourse_rag.config import ProviderName


class RetrievedHit(TypedDict):
    """Normalized retrieval hit returned from pgvector."""

    content: str
    metadata: dict[str, Any]
    similarity: float


class SourceCitation(TypedDict):
    """Structured source citation surfaced to the user."""

    topic_id: str
    title: str
    url: str
    similarity: float
    is_accepted_answer: bool
    created_at: str
    snippet: str


class RAGState(TypedDict, total=False):
    """LangGraph state carried through the RAG pipeline."""

    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    standalone_query: str
    top_k: int
    min_similarity: float
    accepted_only: bool
    provider: ProviderName
    model_name: str
    retrieved_hits: list[RetrievedHit]
    filtered_hits: list[RetrievedHit]
    has_relevant_context: bool
    answer: str
    sources: list[SourceCitation]


@dataclass(frozen=True)
class RAGResult:
    """Final response payload produced by the RAG service."""

    answer: str
    sources: list[SourceCitation]
    standalone_query: str
    has_relevant_context: bool
    retrieved_count: int
    filtered_count: int
