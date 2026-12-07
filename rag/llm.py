"""One chat interface over the providers the project supports."""

from __future__ import annotations

import os
from typing import Any

from .logging_setup import get_logger

log = get_logger(__name__)

_ENV_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "groq": "GROQ_API_KEY",
    "google": "GOOGLE_API_KEY",
}


def build_llm(
    provider: str = "anthropic",
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int = 1024,
) -> Any:
    provider = provider.lower()
    # Recent Claude models only accept the default temperature, so it is passed
    # through only when the configuration sets one.
    options: dict[str, Any] = {"max_tokens": max_tokens}
    if temperature is not None:
        options["temperature"] = temperature
    env_key = _ENV_KEYS.get(provider)
    if env_key and not os.getenv(env_key):
        raise RuntimeError(f"{env_key} is not set. Add it to your .env file.")

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        llm = ChatAnthropic(model=model or "claude-sonnet-5-5", **options)
    elif provider == "groq":
        from langchain_groq import ChatGroq

        llm = ChatGroq(model=model or "llama-3.3-70b-versatile", **options)
    elif provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        google_options = {"max_output_tokens": max_tokens}
        if temperature is not None:
            google_options["temperature"] = temperature
        llm = ChatGoogleGenerativeAI(model=model or "gemini-2.0-flash", **google_options)
    else:
        raise ValueError(f"Unknown provider: {provider}. Use anthropic, groq or google.")

    log.info("LLM ready: %s %s", provider, model)
    return llm
