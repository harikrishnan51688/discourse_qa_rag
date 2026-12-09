"""Production Streamlit UI for the Discourse Q&A RAG assistant."""

from __future__ import annotations

import uuid
from datetime import date
from typing import Any

import streamlit as st

from discourse_rag.config import ProviderName, Settings, get_settings
from discourse_rag.ingestion import ingest_qa_units
from discourse_rag.logging_config import configure_logging
from discourse_rag.rag import RAGResult, RAGService, SourceCitation
from discourse_rag.scraper import DiscourseScraper
from discourse_rag.vectorstore import (
    CollectionStats,
    check_db_health,
    get_collection_stats,
    get_vector_store,
)

SAMPLE_QUESTIONS = [
    "How do I calculate expected value of an exponential distribution?",
    "What is the difference between CDF and PDF?",
    "Why is the integral from negative infinity to x?",
]


@st.cache_resource(show_spinner="Initializing RAG engine & embedding model...")
def load_rag_service() -> RAGService:
    settings = get_settings()
    configure_logging(settings.log_level)
    return RAGService(settings=settings)


@st.cache_data(ttl=15, show_spinner=False)
def fetch_system_status() -> tuple[bool, str, CollectionStats]:
    settings = get_settings()
    healthy, msg = check_db_health(settings)
    stats = get_collection_stats(settings) if healthy else CollectionStats(
        collection_name=settings.pgvector_collection_name,
        total_chunks=0,
        unique_topics=0,
        accepted_answer_chunks=0,
        earliest_created_at=None,
        latest_created_at=None,
    )
    return healthy, msg, stats


def _init_session_state() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _render_sources(sources: list[SourceCitation], standalone_query: str = "") -> None:
    if standalone_query:
        st.caption(f"Searched for: *{standalone_query}*")
    if not sources:
        return

    with st.expander(f"Sources ({len(sources)} Discourse thread(s))", expanded=False):
        for idx, src in enumerate(sources, 1):
            badge = "Accepted Answer" if src.get("is_accepted_answer") else "Community Reply"
            sim = src.get("similarity", 0.0)
            title = src.get("title") or "Untitled Thread"
            url = src.get("url") or ""
            created = (src.get("created_at") or "")[:10]

            header = f"**{idx}. [{title}]({url})**" if url else f"**{idx}. {title}**"
            st.markdown(f"{header}  \n`Similarity: {sim:.2f}` · `{badge}`" + (f" · `{created}`" if created else ""))
            if src.get("snippet"):
                st.caption(src["snippet"])


def _render_sidebar(settings: Settings) -> tuple[ProviderName, str, int, float, bool]:
    with st.sidebar:
        st.title("Discourse RAG")
        st.caption("LangChain · LangGraph · pgvector")

        healthy, health_msg, stats = fetch_system_status()
        if healthy:
            st.success(f"DB Healthy · {stats.unique_topics} topics ({stats.total_chunks} chunks)")
        else:
            st.error(health_msg)

        if st.button("Refresh Status", use_container_width=True):
            fetch_system_status.clear()
            st.rerun()

        st.divider()
        st.subheader("LLM Configuration")
        available_providers = settings.get_available_providers()
        all_providers: list[ProviderName] = ["groq", "nvidia", "openai"]
        default_provider = (
            settings.default_llm_provider
            if settings.default_llm_provider in available_providers
            else (available_providers[0] if available_providers else settings.default_llm_provider)
        )

        provider: ProviderName = st.selectbox(
            "Provider",
            options=all_providers,
            index=all_providers.index(default_provider),
            format_func=lambda p: f"{p.upper()}" + (" (configured)" if p in available_providers else " (missing key)"),
        )
        default_model = settings.get_provider_config(provider).model
        model_override = st.text_input(
            "Model",
            value=default_model,
            help="Override the default model identifier for the selected provider.",
        )

        if not available_providers:
            st.warning("No LLM API keys found in environment. Set GROQ_API_KEY, NVIDIA_API_KEY, or OPENAI_API_KEY.")

        st.divider()
        st.subheader("Retrieval Settings")
        top_k = st.slider("Top K threads", min_value=1, max_value=10, value=settings.top_k)
        min_similarity = st.slider(
            "Minimum similarity",
            min_value=0.0,
            max_value=0.95,
            value=float(settings.min_similarity),
            step=0.05,
        )
        accepted_only = st.toggle(
            "Accepted answers only",
            value=False,
            help="Restrict retrieval to threads with an accepted Discourse answer.",
        )

        st.divider()
        if st.button("New Conversation", type="secondary", use_container_width=True):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.chat_history = []
            st.session_state.pending_prompt = None
            st.rerun()

    return provider, model_override, top_k, min_similarity, accepted_only


def _handle_chat_turn(
    rag_service: RAGService,
    prompt: str,
    provider: ProviderName,
    model_override: str,
    top_k: int,
    min_similarity: float,
    accepted_only: bool,
) -> None:
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        answer_placeholder = st.empty()
        accumulated_text = ""
        final_result: RAGResult | None = None

        node_labels = {
            "rewrite_query": "Understanding question...",
            "retrieve": "Searching pgvector knowledge base...",
            "generate": "Generating grounded response...",
            "fallback": "No closely matching threads found...",
        }

        try:
            for event in rag_service.stream(
                question=prompt,
                thread_id=st.session_state.thread_id,
                provider=provider,
                model_name=model_override,
                top_k=top_k,
                min_similarity=min_similarity,
                accepted_only=accepted_only,
            ):
                etype = event.get("type")
                if etype == "status":
                    label = node_labels.get(event.get("node", ""), "Processing...")
                    status_placeholder.caption(label)
                elif etype == "token":
                    accumulated_text += event.get("text", "")
                    answer_placeholder.markdown(accumulated_text + "▌")
                elif etype == "final":
                    final_result = event["result"]

            status_placeholder.empty()
            final_answer = (final_result.answer if final_result else accumulated_text).strip()
            answer_placeholder.markdown(final_answer)

            sources = final_result.sources if final_result else []
            standalone = (
                final_result.standalone_query
                if final_result and final_result.standalone_query != prompt
                else ""
            )
            _render_sources(sources, standalone_query=standalone)

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": final_answer,
                    "sources": sources,
                    "standalone_query": standalone,
                }
            )
        except Exception as exc:
            status_placeholder.empty()
            st.error(f"Failed to generate answer: {exc}")


def _render_chat_tab(
    rag_service: RAGService,
    provider: ProviderName,
    model_override: str,
    top_k: int,
    min_similarity: float,
    accepted_only: bool,
) -> None:
    if not st.session_state.chat_history:
        st.info("Ask any question about the course Discourse knowledge base.")
        cols = st.columns(len(SAMPLE_QUESTIONS))
        for col, sample in zip(cols, SAMPLE_QUESTIONS):
            if col.button(sample, use_container_width=True):
                st.session_state.pending_prompt = sample
                st.rerun()

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_sources(
                    message.get("sources") or [],
                    standalone_query=message.get("standalone_query") or "",
                )

    user_input = st.chat_input("Ask a question from the Discourse forum...")
    prompt = user_input or st.session_state.pending_prompt
    if prompt:
        st.session_state.pending_prompt = None
        _handle_chat_turn(
            rag_service=rag_service,
            prompt=prompt,
            provider=provider,
            model_override=model_override,
            top_k=top_k,
            min_similarity=min_similarity,
            accepted_only=accepted_only,
        )


def _render_explorer_tab(settings: Settings, top_k: int, accepted_only: bool) -> None:
    st.subheader("pgvector Retrieval Explorer")
    st.caption("Inspect raw similarity scores and indexed Discourse chunks without calling an LLM.")

    query = st.text_input(
        "Test retrieval query",
        value=SAMPLE_QUESTIONS[0],
        key="explorer_query",
    )
    if st.button("Run Similarity Search", type="primary"):
        if not query.strip():
            st.warning("Enter a search query first.")
            return
        try:
            store = get_vector_store(settings)
            kwargs: dict[str, Any] = {"k": top_k}
            if accepted_only:
                kwargs["filter"] = {"is_accepted_answer": True}
            results = store.similarity_search_with_relevance_scores(query.strip(), **kwargs)
            if not results:
                st.info("No matching chunks found in pgvector.")
                return

            for rank, (doc, score) in enumerate(results, 1):
                meta = doc.metadata or {}
                title = meta.get("title") or "Untitled"
                url = meta.get("url") or ""
                with st.container(border=True):
                    st.markdown(
                        f"**#{rank} · Similarity `{score:.3f}` · [{title}]({url})**"
                        if url
                        else f"**#{rank} · Similarity `{score:.3f}` · {title}**"
                    )
                    st.caption(
                        f"Topic ID: `{meta.get('topic_id')}` | "
                        f"Chunk: `{meta.get('chunk_index', 0) + 1}/{meta.get('total_chunks', 1)}` | "
                        f"Accepted: `{meta.get('is_accepted_answer')}` | "
                        f"Created: `{(meta.get('created_at') or '')[:10]}`"
                    )
                    st.text(doc.page_content[:1200])
        except Exception as exc:
            st.error(f"Retrieval query failed: {exc}")


def _render_kb_tab(settings: Settings) -> None:
    st.subheader("Knowledge Base & Ingestion")
    healthy, msg, stats = fetch_system_status()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Unique Topics", stats.unique_topics)
    col2.metric("Indexed Chunks", stats.total_chunks)
    col3.metric("Accepted Chunks", stats.accepted_answer_chunks)
    col4.metric("Collection", stats.collection_name)

    if stats.earliest_created_at or stats.latest_created_at:
        st.caption(
            f"Indexed thread dates: {(stats.earliest_created_at or '')[:10]} "
            f"to {(stats.latest_created_at or '')[:10]}"
        )

    st.divider()
    st.markdown("#### Sync `qa_units.jsonl` into pgvector")
    st.caption(f"Source file: `{settings.qa_units_path}`")
    reset_collection = st.checkbox(
        "Reset collection before ingesting (drops & rebuilds all vectors)",
        value=False,
    )

    if st.button("Run Ingestion", type="primary", disabled=not healthy):
        progress_bar = st.progress(0, text="Preparing ingestion...")

        def on_progress(done: int, total: int, label: str) -> None:
            pct = int((done / total) * 100) if total else 100
            progress_bar.progress(pct, text=f"{label}: {done}/{total}")

        try:
            summary = ingest_qa_units(
                settings=settings,
                reset=reset_collection,
                progress_callback=on_progress,
            )
            progress_bar.progress(100, text="Ingestion complete")
            fetch_system_status.clear()
            st.success(
                f"Loaded {summary.units_loaded} units · Indexed {summary.topics_indexed} topics "
                f"({summary.chunks_written} chunks written, {summary.topics_skipped_unchanged} unchanged). "
                f"Total chunks in store: {summary.total_chunks_in_store}."
            )
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")

    with st.expander("Scrape Discourse Forum (Optional)", expanded=False):
        scrape_query = st.text_input("Search query", value=settings.discourse_search_query)
        start_date_str = st.text_input("Start date (YYYY-MM-DD)", value=settings.discourse_start_date)
        cookie_input = st.text_input(
            "Discourse _t session cookie (optional)",
            value="",
            type="password",
            help="Required only if the target Discourse category requires authentication.",
        )
        force_refresh = st.checkbox("Force re-download cached topic JSONs", value=False)

        if st.button("Run Discourse Scraper"):
            try:
                effective_settings = settings.model_copy(
                    update={"discourse_cookie": cookie_input or settings.discourse_cookie}
                )
                scraper = DiscourseScraper(effective_settings)
                scrape_progress = st.progress(0, text="Searching Discourse...")

                def on_scrape_progress(done: int, total: int, label: str) -> None:
                    pct = int((done / total) * 100) if total else 100
                    scrape_progress.progress(pct, text=f"{label} ({done}/{total})")

                summary = scraper.run(
                    search_query=scrape_query,
                    start_date=date.fromisoformat(start_date_str),
                    force_refresh=force_refresh,
                    progress_callback=on_scrape_progress,
                )
                st.success(
                    f"Scraped {summary.topics_discovered} topics "
                    f"(remote={summary.topics_fetched_remote}, cached={summary.topics_loaded_cached}) "
                    f"and saved {summary.qa_units_saved} Q&A units to `{summary.output_path}`."
                )
            except Exception as exc:
                st.error(f"Scraping failed: {exc}")


def main() -> None:
    st.set_page_config(
        page_title="Discourse TA Assistant",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_session_state()
    settings = get_settings()

    provider, model_override, top_k, min_similarity, accepted_only = _render_sidebar(settings)

    st.header("Discourse Course TA Assistant")
    tab_chat, tab_explorer, tab_kb = st.tabs(
        ["Ask TA", "Retrieval Explorer", "Knowledge Base"]
    )

    with tab_chat:
        try:
            rag_service = load_rag_service()
            _render_chat_tab(
                rag_service=rag_service,
                provider=provider,
                model_override=model_override,
                top_k=top_k,
                min_similarity=min_similarity,
                accepted_only=accepted_only,
            )
        except Exception as exc:
            st.error(f"Could not initialize RAG service: {exc}")

    with tab_explorer:
        _render_explorer_tab(settings=settings, top_k=top_k, accepted_only=accepted_only)

    with tab_kb:
        _render_kb_tab(settings=settings)


if __name__ == "__main__":
    main()
