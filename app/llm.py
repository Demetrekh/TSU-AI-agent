"""Chat model factory. All agents talk to OpenRouter through its OpenAI-compatible API."""

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.config import AgentName, get_settings


class LLMNotConfiguredError(RuntimeError):
    pass


def get_chat_model(agent: AgentName) -> BaseChatModel:
    settings = get_settings()
    api_key = settings.api_key_for(agent)
    if api_key is None:
        raise LLMNotConfiguredError(
            f"No API key for agent '{agent}'. Set OPENROUTER_API_KEY (or {agent.upper()}_AGENT_API_KEY) in .env"
        )

    headers: dict[str, str] = {}
    if settings.openrouter_app_url:
        headers["HTTP-Referer"] = settings.openrouter_app_url
    if settings.openrouter_app_title:
        headers["X-Title"] = settings.openrouter_app_title

    return ChatOpenAI(
        model=settings.model_for(agent),
        api_key=api_key.get_secret_value(),
        base_url=settings.openrouter_base_url,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        default_headers=headers or None,
    )
