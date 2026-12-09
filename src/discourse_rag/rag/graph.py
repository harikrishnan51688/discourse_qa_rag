"""LangGraph stateful RAG workflow over pgvector Discourse threads."""

from __future__ import annotations

import logging
from typing import Any, Callable, Iterator, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from discourse_rag.config import ProviderName, Settings
from discourse_rag.rag.llm import build_chat_model
from discourse_rag.rag.prompts import QUERY_REWRITE_PROMPT, TA_SYSTEM_PROMPT
from discourse_rag.rag.state import RAGResult, RAGState, RetrievedHit, SourceCitation
from discourse_rag.vectorstore.pgvector_store import get_vector_store

logger = logging.getLogger(__name__)

LLMFactory = Callable[..., Any]

FALLBACK_ANSWER = (
    "I couldn't find a closely related thread for that in the indexed forum data. "
    "You may want to rephrase your question with more course context or post it as a "
    "new question on the Discourse forum."
)


def _format_context_block(hits: list[RetrievedHit]) -> str:
    parts = [f"[Thread {idx}]\n{hit['content']}" for idx, hit in enumerate(hits, 1)]
    return "\n\n---\n\n".join(parts)


def _hits_to_citations(hits: list[RetrievedHit]) -> list[SourceCitation]:
    citations: list[SourceCitation] = []
    for hit in hits:
        meta = hit["metadata"]
        snippet = hit["content"].replace("\n", " ").strip()
        if len(snippet) > 280:
            snippet = snippet[:277] + "..."
        citations.append(
            SourceCitation(
                topic_id=str(meta.get("topic_id", "")),
                title=str(meta.get("title") or "Untitled Thread"),
                url=str(meta.get("url") or ""),
                similarity=float(hit["similarity"]),
                is_accepted_answer=bool(meta.get("is_accepted_answer", False)),
                created_at=str(meta.get("created_at") or ""),
                snippet=snippet,
            )
        )
    return citations


def _deduplicate_hits_by_topic(
    results: list[tuple[Any, float]],
    top_k: int,
) -> list[RetrievedHit]:
    """Keep the highest-scoring chunk per topic_id, preserving similarity order."""
    seen_topics: set[str] = set()
    deduped: list[RetrievedHit] = []

    for doc, score in sorted(results, key=lambda item: float(item[1]), reverse=True):
        meta = dict(doc.metadata or {})
        topic_id = str(meta.get("topic_id") or doc.page_content[:64])
        if topic_id in seen_topics:
            continue
        seen_topics.add(topic_id)
        deduped.append(
            RetrievedHit(
                content=doc.page_content,
                metadata=meta,
                similarity=float(score),
            )
        )
        if len(deduped) >= top_k:
            break

    return deduped


def build_rag_graph(
    settings: Settings,
    vector_store: Any | None = None,
    llm_factory: LLMFactory | None = None,
    checkpointer: Any | None = None,
):
    """Compile and return the LangGraph RAG workflow."""
    store = vector_store if vector_store is not None else get_vector_store(settings)
    make_llm = llm_factory if llm_factory is not None else build_chat_model
    memory = checkpointer if checkpointer is not None else MemorySaver()

    def rewrite_query(state: RAGState) -> dict[str, Any]:
        question = (state.get("question") or "").strip()
        history = list(state.get("messages") or [])
        # Exclude the current turn's HumanMessage appended at invoke time
        prior_messages = history[:-1] if len(history) > 1 else []

        if not prior_messages:
            return {"standalone_query": question}

        recent = prior_messages[-4:]
        history_lines: list[str] = []
        for msg in recent:
            role = "Student" if isinstance(msg, HumanMessage) else "TA"
            content = str(msg.content).strip()
            if content:
                history_lines.append(f"{role}: {content[:500]}")

        if not history_lines:
            return {"standalone_query": question}

        try:
            llm = make_llm(
                settings,
                provider=state.get("provider"),
                model_override=state.get("model_name") or None,
                streaming=False,
            )
            prompt_messages: list[BaseMessage] = [
                SystemMessage(content=QUERY_REWRITE_PROMPT),
                HumanMessage(
                    content=(
                        "Conversation history:\n"
                        + "\n".join(history_lines)
                        + f"\n\nLatest question: {question}"
                    )
                ),
            ]
            rewritten = llm.invoke(prompt_messages)
            standalone = str(getattr(rewritten, "content", "") or "").strip()
            return {"standalone_query": standalone or question}
        except Exception as exc:
            logger.warning("Query rewrite failed (%s); falling back to raw question.", exc)
            return {"standalone_query": question}

    def retrieve(state: RAGState) -> dict[str, Any]:
        query = (state.get("standalone_query") or state.get("question") or "").strip()
        top_k = int(state.get("top_k") or settings.top_k)
        min_sim = float(
            state["min_similarity"]
            if state.get("min_similarity") is not None
            else settings.min_similarity
        )
        accepted_only = bool(state.get("accepted_only", False))

        search_kwargs: dict[str, Any] = {"k": max(top_k * 2, top_k)}
        if accepted_only:
            search_kwargs["filter"] = {"is_accepted_answer": True}

        raw_results = store.similarity_search_with_relevance_scores(query, **search_kwargs)
        deduped_hits = _deduplicate_hits_by_topic(raw_results, top_k=top_k)
        filtered_hits = [hit for hit in deduped_hits if hit["similarity"] >= min_sim]

        logger.info(
            "Retrieved %d unique threads (%d >= %.2f) for query=%r",
            len(deduped_hits),
            len(filtered_hits),
            min_sim,
            query[:120],
        )
        return {
            "retrieved_hits": deduped_hits,
            "filtered_hits": filtered_hits,
            "has_relevant_context": len(filtered_hits) > 0,
        }

    def route_after_retrieve(state: RAGState) -> Literal["generate", "fallback"]:
        return "generate" if state.get("has_relevant_context") else "fallback"

    def fallback(state: RAGState) -> dict[str, Any]:
        return {
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "messages": [AIMessage(content=FALLBACK_ANSWER)],
        }

    def generate(state: RAGState) -> dict[str, Any]:
        question = (state.get("question") or "").strip()
        hits = list(state.get("filtered_hits") or [])
        context = _format_context_block(hits)
        sources = _hits_to_citations(hits)

        history = list(state.get("messages") or [])
        prior_turns = history[:-1][-4:] if len(history) > 1 else []

        llm = make_llm(
            settings,
            provider=state.get("provider"),
            model_override=state.get("model_name") or None,
            streaming=True,
        )

        prompt_messages: list[BaseMessage] = [
            SystemMessage(content=TA_SYSTEM_PROMPT),
            *prior_turns,
            HumanMessage(
                content=(
                    f"Context from forum threads:\n\n{context}\n\n"
                    f"Student question: {question}"
                )
            ),
        ]
        response = llm.invoke(prompt_messages)
        answer_text = str(getattr(response, "content", "") or "").strip()
        return {
            "answer": answer_text,
            "sources": sources,
            "messages": [AIMessage(content=answer_text)],
        }

    workflow = StateGraph(RAGState)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    workflow.add_node("fallback", fallback)

    workflow.add_edge(START, "rewrite_query")
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"generate": "generate", "fallback": "fallback"},
    )
    workflow.add_edge("generate", END)
    workflow.add_edge("fallback", END)

    return workflow.compile(checkpointer=memory)


class RAGService:
    """High-level facade around the compiled LangGraph RAG workflow."""

    def __init__(
        self,
        settings: Settings,
        vector_store: Any | None = None,
        llm_factory: LLMFactory | None = None,
    ) -> None:
        self.settings = settings
        self.graph = build_rag_graph(
            settings=settings,
            vector_store=vector_store,
            llm_factory=llm_factory,
        )

    def _build_input(
        self,
        question: str,
        provider: ProviderName | None = None,
        model_name: str | None = None,
        top_k: int | None = None,
        min_similarity: float | None = None,
        accepted_only: bool = False,
    ) -> dict[str, Any]:
        resolved_provider = provider or self.settings.default_llm_provider
        return {
            "messages": [HumanMessage(content=question)],
            "question": question,
            "provider": resolved_provider,
            "model_name": (model_name or "").strip(),
            "top_k": top_k or self.settings.top_k,
            "min_similarity": (
                min_similarity
                if min_similarity is not None
                else self.settings.min_similarity
            ),
            "accepted_only": accepted_only,
        }

    def ask(
        self,
        question: str,
        thread_id: str = "default",
        provider: ProviderName | None = None,
        model_name: str | None = None,
        top_k: int | None = None,
        min_similarity: float | None = None,
        accepted_only: bool = False,
    ) -> RAGResult:
        """Run the RAG graph synchronously and return a structured RAGResult."""
        payload = self._build_input(
            question=question,
            provider=provider,
            model_name=model_name,
            top_k=top_k,
            min_similarity=min_similarity,
            accepted_only=accepted_only,
        )
        config = {"configurable": {"thread_id": thread_id}}
        final_state = self.graph.invoke(payload, config=config)
        return RAGResult(
            answer=final_state.get("answer", ""),
            sources=list(final_state.get("sources") or []),
            standalone_query=final_state.get("standalone_query", question),
            has_relevant_context=bool(final_state.get("has_relevant_context", False)),
            retrieved_count=len(final_state.get("retrieved_hits") or []),
            filtered_count=len(final_state.get("filtered_hits") or []),
        )

    def stream(
        self,
        question: str,
        thread_id: str = "default",
        provider: ProviderName | None = None,
        model_name: str | None = None,
        top_k: int | None = None,
        min_similarity: float | None = None,
        accepted_only: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Stream LangGraph node progress, answer tokens, and final RAGResult."""
        payload = self._build_input(
            question=question,
            provider=provider,
            model_name=model_name,
            top_k=top_k,
            min_similarity=min_similarity,
            accepted_only=accepted_only,
        )
        config = {"configurable": {"thread_id": thread_id}}

        accumulated_state: dict[str, Any] = {}
        streamed_tokens = False

        for mode, chunk in self.graph.stream(
            payload,
            config=config,
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                msg_chunk, meta = chunk
                if meta.get("langgraph_node") == "generate":
                    token = getattr(msg_chunk, "content", "")
                    if token:
                        streamed_tokens = True
                        yield {"type": "token", "text": str(token)}
            elif mode == "updates":
                for node_name, node_output in chunk.items():
                    if isinstance(node_output, dict):
                        accumulated_state.update(node_output)
                    yield {"type": "status", "node": node_name}
                    if node_name == "fallback" and not streamed_tokens:
                        fallback_text = accumulated_state.get("answer", FALLBACK_ANSWER)
                        streamed_tokens = True
                        yield {"type": "token", "text": fallback_text}
                    elif node_name == "generate" and not streamed_tokens:
                        generated_text = accumulated_state.get("answer", "")
                        if generated_text:
                            streamed_tokens = True
                            yield {"type": "token", "text": generated_text}

        result = RAGResult(
            answer=accumulated_state.get("answer", ""),
            sources=list(accumulated_state.get("sources") or []),
            standalone_query=accumulated_state.get("standalone_query", question),
            has_relevant_context=bool(
                accumulated_state.get("has_relevant_context", False)
            ),
            retrieved_count=len(accumulated_state.get("retrieved_hits") or []),
            filtered_count=len(accumulated_state.get("filtered_hits") or []),
        )
        yield {"type": "final", "result": result}
