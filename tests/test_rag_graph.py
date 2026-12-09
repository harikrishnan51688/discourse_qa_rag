"""Unit tests for the LangGraph RAG workflow using mocked store and LLM."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from discourse_rag.config import Settings
from discourse_rag.rag.graph import FALLBACK_ANSWER, RAGService


class FakeVectorStore:
    def __init__(self, results: list[tuple[Document, float]]) -> None:
        self.results = results
        self.queries: list[tuple[str, dict[str, Any]]] = []

    def similarity_search_with_relevance_scores(
        self, query: str, **kwargs: Any
    ) -> list[tuple[Document, float]]:
        self.queries.append((query, kwargs))
        return self.results


class FakeLLM:
    def __init__(self, reply_map: dict[str, str] | None = None) -> None:
        self.calls: list[list[Any]] = []
        self.reply_map = reply_map or {}

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.calls.append(messages)
        system_content = str(messages[0].content)
        if "rewrite" in system_content.lower():
            return AIMessage(content="expected value exponential distribution")
        return AIMessage(content=self.reply_map.get("answer", "The expected value is 1/lambda."))


def test_rag_service_routes_to_generate_and_deduplicates_topics() -> None:
    doc1 = Document(
        page_content="Title: Exp Dist\n\nQuestion: E[X]?\n\nAnswer: 1/lambda",
        metadata={
            "topic_id": "10",
            "title": "Exp Dist",
            "url": "https://example.com/t/10",
            "is_accepted_answer": True,
            "created_at": "2024-02-01T00:00:00Z",
        },
    )
    doc1_dup = Document(
        page_content="Title: Exp Dist (cont.)\n\nMore details",
        metadata={
            "topic_id": "10",
            "title": "Exp Dist",
            "url": "https://example.com/t/10",
            "is_accepted_answer": True,
            "created_at": "2024-02-01T00:00:00Z",
        },
    )
    doc_low = Document(
        page_content="Title: Unrelated\n\nQuestion: Something else",
        metadata={"topic_id": "20", "title": "Unrelated", "url": "https://example.com/t/20"},
    )

    store = FakeVectorStore([(doc1, 0.85), (doc1_dup, 0.72), (doc_low, 0.20)])
    fake_llm = FakeLLM()
    settings = Settings(_env_file=None, min_similarity=0.45, top_k=4)

    service = RAGService(
        settings=settings,
        vector_store=store,
        llm_factory=lambda *args, **kwargs: fake_llm,
    )

    result = service.ask("What is E[X] for exponential?", thread_id="t1")
    assert result.has_relevant_context is True
    assert result.answer == "The expected value is 1/lambda."
    assert len(result.sources) == 1
    assert result.sources[0]["topic_id"] == "10"

    # Follow-up turn triggers query rewrite node
    followup = service.ask("And what about its variance?", thread_id="t1")
    assert followup.standalone_query == "expected value exponential distribution"
    assert store.queries[-1][0] == "expected value exponential distribution"


def test_rag_service_routes_to_fallback_when_below_min_similarity() -> None:
    weak_doc = Document(
        page_content="Weak match",
        metadata={"topic_id": "99", "title": "Weak", "url": "https://example.com/t/99"},
    )
    store = FakeVectorStore([(weak_doc, 0.15)])
    fake_llm = FakeLLM()
    settings = Settings(_env_file=None, min_similarity=0.45, top_k=4)

    service = RAGService(
        settings=settings,
        vector_store=store,
        llm_factory=lambda *args, **kwargs: fake_llm,
    )

    events = list(service.stream("Completely unrelated question", thread_id="t2"))
    final_event = events[-1]
    assert final_event["type"] == "final"
    result = final_event["result"]
    assert result.has_relevant_context is False
    assert result.answer == FALLBACK_ANSWER
    assert result.sources == []
    assert fake_llm.calls == []
