"""Search nodes: plan_search, fetch, broaden.

The retry loop is expressed in the GRAPH (fetch -> broaden -> fetch), not as a
while-loop inside fetch, so every attempt is a checkpointed, visible step.
Milestone 2 plans with simple rules; Milestone 5 moves fetching behind an
LLM-bound @tool, and Milestone 6 adds smarter variants and deduplication.
"""

from __future__ import annotations

from scout.config import Settings
from scout.deps import JobSource
from scout.state import ScoutState, SearchLogEntry, SearchPlan


def _title_variants(role: str, seniority: str | None) -> list[str]:
    titles = [f"{seniority} {role}".strip()] if seniority else []
    titles.append(role)
    return list(dict.fromkeys(titles))  # ordered de-duplication


def plan_search(state: ScoutState, settings: Settings) -> dict:
    plan: SearchPlan = {
        "titles": _title_variants(state["role"], state.get("seniority")),
        "location": state.get("location") or "",
        "country": state["country"],
        "max_days_old": 30,
        "target_postings": settings.search.min_relevant_postings,
        "strategy": "initial: exact role title, last 30 days",
    }
    return {"search_plan": plan, "broaden_count": 0}


def broaden(state: ScoutState) -> dict:
    """Widen the plan for the next fetch. Each retry widens a different dimension."""
    plan = dict(state["search_plan"])
    retry = state.get("broaden_count", 0) + 1
    role = state["role"]
    if retry == 1:
        plan["titles"] = list(dict.fromkeys(plan["titles"] + [f"Senior {role}", f"Junior {role}"]))
        plan["max_days_old"] = 60
        plan["strategy"] = f"retry {retry}: added seniority title variants, widened to 60 days"
    else:
        plan["titles"] = list(dict.fromkeys(plan["titles"] + [f"{role} Lead", f"{role} Specialist"]))
        plan["max_days_old"] = 90
        plan["strategy"] = f"retry {retry}: added further title variants, widened to 90 days"
    return {"search_plan": plan, "broaden_count": retry}


def fetch(state: ScoutState, job_source: JobSource) -> dict:
    plan = state["search_plan"]
    result = job_source(plan)
    existing = state.get("postings", [])
    seen = {p["id"] for p in existing}
    new = []
    for posting in result.postings:
        if posting["id"] in seen:
            continue
        seen.add(posting["id"])
        new.append(posting)
    postings = existing + new
    entry: SearchLogEntry = {
        "attempt": state.get("broaden_count", 0) + 1,
        "strategy": plan["strategy"],
        "titles": plan["titles"],
        "location": plan["location"],
        "max_days_old": plan["max_days_old"],
        "fetched": len(result.postings),
        "duplicates_removed": len(result.postings) - len(new),
        "new_unique": len(new),
        "total_unique": len(postings),
        "errors": result.errors,
    }
    return {"postings": postings, "search_log": [entry]}
