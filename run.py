"""Run the Talent Market Scout agent from the command line.

    python run.py "Data Analyst, Bangalore"
    python run.py "Engineer, Texas"                  # asks clarifying questions
    python run.py "Data Analyst, Bangalore" --save samples/data-analyst-bangalore
    python run.py "Data Analyst, Bangalore" --fixture tests/fixtures/adzuna/in_data_analyst_bangalore_p1.json

Adzuna calls are counted in runs/api_usage.log. A run never sends more than
--max-api-calls requests, and never touches the reserved calls unless
--allow-reserve is given. Cached responses cost nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from scout.app_support import (  # noqa: F401  (FixtureClient/public_postings re-exported for callers)
    LEDGER,
    FixtureClient,
    MissingCredentialsError,
    build_dependencies,
    credential_values,
    make_budget,
    public_postings,
)
from scout.config import load_settings
from scout.graph import build_graph
from scout.llm import DEFAULT_MODEL
from scout.runner import pending_questions, resume_run, start_run


def ask(payload: dict) -> dict:
    print(f"\nClarification needed (round {payload['round']}):")
    answers = {}
    for q in payload["questions"]:
        answers[q["field"]] = input(f"  - {q['question']}\n    > ").strip()
    return answers


def main() -> int:
    ap = argparse.ArgumentParser(description="Talent Market Scout")
    ap.add_argument("request", nargs="?", help="e.g. 'Data Analyst, Bangalore'")
    ap.add_argument("--save", metavar="DIR", help="save brief.json, brief.md, run.json, postings.json here")
    ap.add_argument("--fixture", metavar="JSON", help="use a saved Adzuna response instead of the API")
    ap.add_argument("--no-llm", action="store_true", help="skip the model; use planned search arguments")
    ap.add_argument("--max-api-calls", type=int, default=3, help="per-run cap on Adzuna requests (default 3)")
    ap.add_argument("--allow-reserve", action="store_true", help="allow spending the reserved Adzuna calls")
    args = ap.parse_args()

    request = args.request or input("Hiring request (role, location): ").strip()
    settings = load_settings()
    budget = make_budget(args.max_api_calls, args.allow_reserve, LEDGER)
    used_before = budget.used()
    try:
        deps = build_dependencies(settings, budget, fixture=Path(args.fixture) if args.fixture else None,
                                  use_llm=not args.no_llm)
    except MissingCredentialsError as e:
        print(str(e), file=sys.stderr)
        return 1
    graph = build_graph(deps)
    thread_id = f"run-{uuid.uuid4().hex[:8]}"

    limit = settings.search.skill_batch_concurrency
    result = start_run(graph, request, thread_id, max_concurrency=limit)
    while (payload := pending_questions(graph, thread_id)) is not None:
        result = resume_run(graph, thread_id, ask(payload), max_concurrency=limit)

    print("\n" + result["report_markdown"])
    calls = budget.used() - used_before
    print(f"Adzuna API calls this run: {calls} | remaining allowance: {budget.remaining()} "
          f"(reserve {budget.reserve})")

    if args.save:
        out = Path(args.save)
        files = {
            "brief.md": result["report_markdown"],
            "brief.json": json.dumps(result["brief"], indent=2, ensure_ascii=False) if result["brief"] else "null",
            "postings.json": json.dumps(public_postings(result), indent=2, ensure_ascii=False),
            "run.json": json.dumps({
                "request": request, "thread_id": thread_id,
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "model": None if args.no_llm else (settings.groq_model or DEFAULT_MODEL),
                "data": "saved fixture" if args.fixture else "Adzuna API",
                "attribution": (result.get("brief") or {}).get("run_notes", {}).get("attribution"),
                "clarifying_questions_and_answers": result.get("clarification_answers", []),
                "assumptions": result.get("assumptions", []),
                "search_log": result.get("search_log", []),
                "adzuna_api_calls_this_run": calls,
            }, indent=2, ensure_ascii=False),
        }
        secrets = credential_values(settings)
        if any(sec in text for text in files.values() for sec in secrets):
            print("Refusing to save: a credential value appeared in the output.", file=sys.stderr)
            return 2
        out.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (out / name).write_text(text)
        print(f"Saved {', '.join(files)} to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
