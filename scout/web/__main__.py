"""Start the dashboard:  python -m scout.web  [--port 8000] [--max-api-calls 3] [--no-llm]

Uses the same wiring as run.py: every run gets its own Adzuna call budget
(--max-api-calls per run, reserve protected unless --allow-reserve), cached
responses cost nothing, and credentials are read from .env, never shown.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib

from scout.app_support import LEDGER, build_dependencies, credential_values, make_budget
from scout.config import load_settings
from scout.llm import DEFAULT_MODEL, FALLBACK_MODEL
from scout.memory import open_store
from scout.web.app import create_app
from scout.web.runs import RunManager


def build_app(max_api_calls: int = 3, allow_reserve: bool = False, use_llm: bool = True, memory: bool = True):
    settings = load_settings()
    # Long-term memory: one persistent LangGraph Store for every run of this server (closed at exit).
    store = None
    if memory:
        stack = contextlib.ExitStack()
        store = stack.enter_context(open_store())
        atexit.register(stack.close)

    def make_deps():
        budget = make_budget(max_api_calls, allow_reserve, LEDGER)
        before = budget.used()
        deps = build_dependencies(settings, budget, use_llm=use_llm)
        return deps, lambda: budget.used() - before

    def status() -> dict:
        budget = make_budget(max_api_calls, allow_reserve, LEDGER)
        return {
            "credentials": {"adzuna": bool(settings.adzuna_app_id and settings.adzuna_app_key),
                            "groq": bool(settings.groq_api_key)},  # set or not; never the values
            "model": (settings.groq_model or DEFAULT_MODEL) if use_llm else None,
            "fallback_model": FALLBACK_MODEL if use_llm else None,
            "adzuna": {"remaining": budget.remaining(), "reserve": budget.reserve, "per_run_cap": max_api_calls,
                       "reserve_allowed": allow_reserve, "cache_only": max_api_calls == 0},
            "memory": store is not None,
        }

    manager = RunManager(make_deps, max_concurrency=settings.search.skill_batch_concurrency,
                         secrets=lambda: credential_values(settings), store=store)
    return create_app(manager, status)


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Talent Market Scout dashboard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-api-calls", type=int, default=3, help="per-run cap on Adzuna requests (0 = cache only)")
    ap.add_argument("--allow-reserve", action="store_true", help="allow spending the reserved Adzuna calls")
    ap.add_argument("--no-llm", action="store_true", help="skip the model; rule-based intake and planned searches")
    ap.add_argument("--no-memory", action="store_true", help="do not remember preferences across runs")
    args = ap.parse_args()
    app = build_app(args.max_api_calls, args.allow_reserve, use_llm=not args.no_llm, memory=not args.no_memory)
    print(f"Talent Market Scout dashboard: http://{args.host}:{args.port}  (Adzuna cap per run: {args.max_api_calls})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
