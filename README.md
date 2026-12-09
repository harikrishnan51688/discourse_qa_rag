# Discourse Q&A RAG Assistant

Production-ready Retrieval-Augmented Generation (RAG) application built over solved Discourse forum threads using **LangChain**, **LangGraph**, **PostgreSQL + pgvector**, **Streamlit**, and **Docker**.

## Architecture

- **Vector Database (`pgvector`)**: `pgvector/pgvector:pg16` storing chunked Discourse Q&A threads with cosine similarity (`langchain-postgres`) and JSONB metadata (`topic_id`, `url`, `is_accepted_answer`, `content_hash`).
- **Incremental Ingestion**: Idempotent pipeline that cleans Discourse image placeholders, splits long threads with `RecursiveCharacterTextSplitter`, hashes thread content, and skips unchanged topics on re-runs.
- **RAG Orchestration (`LangGraph`)**:
  1. `rewrite_query` — condenses multi-turn follow-up questions into standalone search queries.
  2. `retrieve` — queries pgvector, deduplicates chunks per `topic_id`, and filters by `MIN_SIMILARITY`.
  3. `route_after_retrieve` — routes to `generate` if relevant threads are found, or `fallback` to prevent hallucination.
  4. `generate` — streams grounded TA responses with structured source citations.
- **Web UI (`Streamlit`)**: Streaming multi-turn chat with source citations, a raw pgvector Retrieval Explorer, and a Knowledge Base management tab for incremental re-ingestion and Discourse scraping.

## Project Structure

```text
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── .env.example
├── sql/
│   └── init.sql
├── discourse_data/
│   ├── qa_units.jsonl
│   └── raw_topics/
├── scripts/
│   ├── scrape.py
│   ├── ingest.py
│   ├── check_retrieval.py
│   └── cli_chat.py
├── src/discourse_rag/
│   ├── config.py
│   ├── logging_config.py
│   ├── scraper/
│   ├── ingestion/
│   ├── vectorstore/
│   ├── rag/
│   └── ui/
│       └── app.py
└── tests/
```

## Quick Start (Docker)

1. Ensure `.env` exists (copy from `.env.example` and add your `GROQ_API_KEY`, `NVIDIA_API_KEY`, or `OPENAI_API_KEY`):
   ```bash
   cp .env.example .env
   ```

2. Build and start PostgreSQL (`pgvector`), run idempotent ingestion, and launch Streamlit:
   ```bash
   docker-compose up --build
   ```

3. Open the Streamlit UI at [http://localhost:8501](http://localhost:8501).

### Useful Docker Commands

```bash
# Force a full reset & re-index of pgvector
docker-compose run --rm ingest python scripts/ingest.py --reset

# Refresh Discourse topics (set DISCOURSE_COOKIE in .env if private)
docker-compose run --rm app python scripts/scrape.py

# Run retrieval sanity checks against pgvector
docker-compose run --rm app python scripts/check_retrieval.py

# Interactive CLI chat
docker-compose run --rm app python scripts/cli_chat.py
```

## Local Development & Tests

```bash
pip install -e ".[dev]"
pytest
```
