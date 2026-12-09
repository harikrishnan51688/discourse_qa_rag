"""Multi-provider LangChain chat model factory."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from discourse_rag.config import ProviderName, Settings


def build_chat_model(
    settings: Settings,
    provider: ProviderName | None = None,
    model_override: str | None = None,
    streaming: bool = True,
) -> ChatOpenAI:
    """Create a configured ChatOpenAI client for Groq, NVIDIA NIM, or OpenAI."""
    cfg = settings.get_provider_config(provider)
    if not cfg.api_key:
        env_var = f"{cfg.name.upper()}_API_KEY"
        raise RuntimeError(
            f"API key for provider '{cfg.name}' is not configured. "
            f"Set {env_var} in your environment or .env file."
        )

    model_name = (model_override or cfg.model).strip()
    return ChatOpenAI(
        model=model_name,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_request_timeout,
        max_retries=2,
        streaming=streaming,
    )
