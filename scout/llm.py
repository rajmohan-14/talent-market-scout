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


def make_llm(settings: Settings, model: str | None = None, **overrides) -> ChatGroq:
    if settings.groq_api_key is None:
        raise RuntimeError("GROQ_API_KEY is not set; copy .env.example to .env and fill it in.")
    params = dict(model=model or settings.groq_model or DEFAULT_MODEL, temperature=0, timeout=40, max_retries=1)
    params.update(overrides)
    return ChatGroq(api_key=settings.groq_api_key.get_secret_value(), **params)


def make_skills_llm(settings: Settings) -> ChatGroq:
    """Skill extraction sends ~50 snippets per call. gpt-oss is a reasoning model: with default effort its
    reasoning can exhaust the output budget and Groq rejects the truncated JSON (json_validate_failed,
    seen on a real 50-posting batch). Low effort + 8192 output tokens: 5.1 s, ~8.3k tokens per batch."""
    return make_llm(settings, reasoning_effort="low", max_tokens=8192, timeout=60, max_retries=2)


def make_skills_fallback_llm(settings: Settings) -> ChatGroq:
    return make_llm(settings, FALLBACK_MODEL, max_tokens=8192, timeout=60, max_retries=2)
