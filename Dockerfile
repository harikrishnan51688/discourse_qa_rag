FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./

# Prefer CPU-only PyTorch wheels on x86_64 to keep image size small
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY sql ./sql
COPY .streamlit ./.streamlit
COPY discourse_data ./discourse_data

RUN pip install --no-cache-dir --no-deps -e . \
    && useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/.cache/huggingface /app/discourse_data \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "src/discourse_rag/ui/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
