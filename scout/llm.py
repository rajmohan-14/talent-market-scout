"""Groq chat model factory.

gpt-oss-120b was chosen after a live check (2026-12-12): it supports tool
calling and JSON-schema structured output on Groq. qwen/qwen3.8-27b passed the
same checks and is the fallback. Groq does not allow tool calling and
structured output in the same request, so each LLM step uses only one of them.
"""

from __future__ import annotations

from langchain_groq import ChatGroq

from scout.config import Settings

DEFAULT_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "qwen/qwen3.8-27b"


def make_llm(settings: Settings, model: str | None = None) -> ChatGroq:
    if settings.groq_api_key is None:
        raise RuntimeError("GROQ_API_KEY is not set; copy .env.example to .env and fill it in.")
    return ChatGroq(
        model=model or settings.groq_model or DEFAULT_MODEL,
        api_key=settings.groq_api_key.get_secret_value(),
        temperature=0,
        timeout=40,
        max_retries=1,
    )
