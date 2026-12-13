"""Wiring shared by the command line (run.py) and the web UI (scout.web).

Both entry points build a run the same way: one Adzuna client behind a call
budget, the search_jobs tool, and the Groq models. Keeping that here means
the UI adds no business logic of its own.
"""

from __future__ import annotations

import json
from pathlib import Path

from scout.config import PROJECT_ROOT, Settings
from scout.deps import Dependencies
from scout.llm import make_llm, make_skills_fallback_llm, make_skills_llm
from scout.sources.adzuna_client import AdzunaClient, CallBudget, FetchOutcome
from scout.sources.adzuna_tool import make_search_jobs_tool

LEDGER = PROJECT_ROOT / "runs" / "api_usage.log"


class MissingCredentialsError(RuntimeError):
    """Raised when a live run is requested without Adzuna credentials."""


class FixtureClient:
    """Serves a saved Adzuna response instead of calling the API (0 calls)."""

    def __init__(self, path: Path):
        self.data = json.loads(path.read_text())

    def search(self, country, params, use_cache=True):
        return FetchOutcome(self.data, cache_hit=True, captured_at="saved fixture", api_calls=0)


def make_budget(max_api_calls: int, allow_reserve: bool = False, ledger: Path = LEDGER) -> CallBudget:
    return CallBudget(ledger=ledger, run_cap=max_api_calls, allow_reserve=allow_reserve)


def build_dependencies(settings: Settings, budget: CallBudget, *, fixture: Path | None = None,
                       use_llm: bool = True) -> Dependencies:
    """Dependencies for one run: Adzuna client (or a saved fixture), tool and models."""
    if fixture is not None:
        client = FixtureClient(fixture)
    else:
        if not (settings.adzuna_app_id and settings.adzuna_app_key):
            raise MissingCredentialsError("ADZUNA_APP_ID / ADZUNA_APP_KEY not set (see .env.example).")
        client = AdzunaClient(settings.adzuna_app_id.get_secret_value(),
                              settings.adzuna_app_key.get_secret_value(), budget)
    llm = make_llm(settings) if use_llm else None
    return Dependencies(settings=settings, search_tool=make_search_jobs_tool(client, settings), llm=llm,
                        intake_llm=llm,
                        skills_llm=make_skills_llm(settings) if use_llm else None,
                        skills_fallback_llm=make_skills_fallback_llm(settings) if use_llm else None)


def credential_values(settings: Settings) -> list[str]:
    """Secret values, used only to check that no output contains one."""
    return [s.get_secret_value() for s in (settings.adzuna_app_id, settings.adzuna_app_key, settings.groq_api_key)
            if s and s.get_secret_value()]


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
            "salary": None if not sal else {k: sal.get(k) for k in ("min", "max", "currency", "period", "source",
                                                                    "basis")},
            "skills_found_in_snippet": p.get("skills_raw", []),
            "status": "analysed" if p["id"] in analysed else (f"excluded: {excluded[p['id']]}" if p["id"] in excluded
                                                              else "not analysed (duplicate)"),
            "supports": claims.get(p["id"], []),
        })
    return {"attribution": (brief.get("run_notes") or {}).get("attribution"),
            "note": "Descriptions and raw API records are intentionally omitted; follow source_url for each ad.",
            "postings": rows}
