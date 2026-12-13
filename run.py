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

from scout.config import PROJECT_ROOT, load_settings
from scout.deps import Dependencies
from scout.graph import build_graph
from scout.llm import DEFAULT_MODEL, make_llm, make_skills_fallback_llm, make_skills_llm
from scout.runner import pending_questions, resume_run, start_run
from scout.sources.adzuna_client import AdzunaClient, CallBudget, FetchOutcome
from scout.sources.adzuna_tool import make_search_jobs_tool

LEDGER = PROJECT_ROOT / "runs" / "api_usage.log"


class FixtureClient:
    """Serves a saved Adzuna response instead of calling the API (0 calls)."""

    def __init__(self, path: Path):
        self.data = json.loads(path.read_text())

    def search(self, country, params, use_cache=True):
        return FetchOutcome(self.data, cache_hit=True, captured_at="saved fixture", api_calls=0)


def public_postings(result: dict) -> dict:
    """Minimum metadata needed to trace the brief: no descriptions, no raw API records."""
    brief = result.get("brief") or {}
    claims: dict[str, list[str]] = {}
    for ins in brief.get("insights", []):
        for pid in ins["supporting_posting_ids"]:
            claims.setdefault(pid, []).append(ins["id"])
    rec = brief.get("recommendations") or {}
    for pid in (rec.get("job_title") or {}).get("supporting_posting_ids", []):
        claims.setdefault(pid, []).append("title")
    for pid in (rec.get("salary_band") or {}).get("supporting_posting_ids", []):
        claims.setdefault(pid, []).append("salary band")
    for sk in rec.get("top_skills", []):
        for pid in sk["supporting_posting_ids"]:
            claims.setdefault(pid, []).append(f"skill:{sk['skill']}")
    analysed = set((brief.get("run_notes") or {}).get("analysed_posting_ids", []))
    excluded = {x["posting_id"]: x["reason"] for x in (result.get("analysis") or {}).get("relevance_exclusions", [])}
    rows = []
    for p in result.get("postings", []):
        sal = p.get("salary")
        rows.append({
            "id": p["id"], "title": p["title"], "employer": p.get("company"), "location": p.get("location"),
            "created": p.get("created"), "source_url": p.get("url"),
            "salary": None if not sal else {k: sal.get(k) for k in ("min", "max", "currency", "period", "source", "basis")},
            "skills_found_in_snippet": p.get("skills_raw", []),
            "status": "analysed" if p["id"] in analysed else (f"excluded: {excluded[p['id']]}" if p["id"] in excluded
                                                              else "not analysed (duplicate)"),
            "supports": claims.get(p["id"], []),
        })
    return {"attribution": (brief.get("run_notes") or {}).get("attribution"),
            "note": "Descriptions and raw API records are intentionally omitted; follow source_url for each ad.",
            "postings": rows}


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
    budget = CallBudget(ledger=LEDGER, run_cap=args.max_api_calls, allow_reserve=args.allow_reserve)
    used_before = budget.used()
    if args.fixture:
        client = FixtureClient(Path(args.fixture))
    else:
        if not (settings.adzuna_app_id and settings.adzuna_app_key):
            print("ADZUNA_APP_ID / ADZUNA_APP_KEY not set (see .env.example).", file=sys.stderr)
            return 1
        client = AdzunaClient(settings.adzuna_app_id.get_secret_value(),
                              settings.adzuna_app_key.get_secret_value(), budget)
    llm = None if args.no_llm else make_llm(settings)
    deps = Dependencies(settings=settings, search_tool=make_search_jobs_tool(client, settings), llm=llm,
                        intake_llm=llm,
                        skills_llm=None if args.no_llm else make_skills_llm(settings),
                        skills_fallback_llm=None if args.no_llm else make_skills_fallback_llm(settings))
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
        secrets = [s.get_secret_value() for s in (settings.adzuna_app_id, settings.adzuna_app_key,
                                                  settings.groq_api_key) if s]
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
