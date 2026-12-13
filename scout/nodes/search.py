"""Search nodes: plan_search, fetch, broaden.

The retry loop lives in the GRAPH (fetch -> broaden -> fetch), so every attempt
is a checkpointed, logged step. Each attempt is at most ONE Adzuna call.

fetch is where model-driven tool calling happens:
  1. The plan for this attempt is described to the LLM, which has the
     search_jobs tool bound to it.
  2. The model answers with a tool call (name + arguments).
  3. We validate the arguments and apply guardrails: the model may choose the
     wording of the title query, but country, location, the 30-day window and
     the 50-result cap come from the plan (they define WHICH market and HOW MUCH
     budget is spent). Every override is logged.
  4. We execute the tool ourselves and merge its postings into the state.
If the model is unavailable, makes no call, or returns invalid arguments, the
planned arguments are used and the log says why.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from scout.analysis.relevance import generalize_title
from scout.config import Settings
from scout.deps import Dependencies
from scout.sources.adzuna_tool import MAX_DAYS_OLD, MAX_RESULTS_PER_CALL, SearchJobsArgs
from scout.state import ScoutState, SearchLogEntry, SearchPlan

FETCH_SYSTEM_PROMPT = (
    "You are the search step of a talent-market research agent. Call the search_jobs tool exactly once "
    "to fetch job postings for the plan you are given. Write the title query the way employers usually "
    "title this role (no seniority words unless the plan has them). Keep the plan's country and location. "
    "Do not answer in text; only call the tool."
)


def plan_search(state: ScoutState, settings: Settings) -> dict:
    role, seniority = state["role"], state.get("seniority")
    title = role
    if seniority in ("junior", "senior", "lead", "principal") and seniority not in role.lower():
        title = f"{seniority.capitalize()} {role}"
    plan: SearchPlan = {
        "titles": [title],
        "location": state.get("location") or "",
        "country": state["country"],
        "max_days_old": MAX_DAYS_OLD,
        "target_postings": settings.search.min_relevant_postings,
        "strategy": "initial: requested title in the requested location, last 30 days",
    }
    return {"search_plan": plan, "broaden_count": 0}


def broaden(state: ScoutState) -> dict:
    """Widen ONE dimension per retry: first the title, then the location. Never the 30-day window."""
    plan = dict(state["search_plan"])
    retry = state.get("broaden_count", 0) + 1
    current = plan["titles"][0]
    general = generalize_title(current)
    plan.pop("exhausted", None)
    if general.lower() != current.lower():
        plan["titles"] = [general]
        plan["strategy"] = f"retry {retry}: broader title '{general}' (seniority words removed)"
    elif plan["location"]:
        plan["strategy"] = f"retry {retry}: widened location from '{plan['location']}' to the whole country"
        plan["location"] = ""
    else:
        plan["exhausted"] = True
        plan["strategy"] = f"retry {retry}: nothing left to widen; no request sent"
    return {"search_plan": plan, "broaden_count": retry}


def _suggested_args(plan: SearchPlan) -> dict[str, Any]:
    return {"title": plan["titles"][0], "location": plan["location"], "country": plan["country"],
            "max_days_old": plan["max_days_old"], "results_per_page": MAX_RESULTS_PER_CALL}


def choose_search_args(deps: Dependencies, state: ScoutState, suggested: dict) -> tuple[dict, str, list[str]]:
    """Ask the model for a tool call; return (args, chosen_by, guardrail_notes)."""
    if deps.llm is None:
        return suggested, "plan (no model configured)", []
    previous = [{k: e.get(k) for k in ("attempt", "strategy", "new_unique", "total_unique")}
                for e in state.get("search_log", [])]
    messages = [SystemMessage(FETCH_SYSTEM_PROMPT),
                HumanMessage(json.dumps({"role": state.get("role"), "plan": suggested,
                                         "previous_attempts": previous}))]
    try:
        reply = deps.llm.bind_tools([deps.search_tool]).invoke(messages)
    except Exception as e:  # network, rate limit, malformed output...
        return suggested, f"plan (model error: {type(e).__name__})", []
    calls = [c for c in getattr(reply, "tool_calls", []) or [] if c.get("name") == deps.search_tool.name]
    if not calls:
        return suggested, "plan (model made no search_jobs call)", []
    notes = [f"model made {len(calls)} calls; only the first was used"] if len(calls) > 1 else []
    try:
        proposed = SearchJobsArgs(**calls[0]["args"]).model_dump()
    except (ValidationError, TypeError) as e:
        return suggested, f"plan (model arguments invalid: {type(e).__name__})", notes

    final = dict(suggested)
    final["title"] = proposed["title"]  # the model chooses the query wording
    if proposed["title"].lower() != suggested["title"].lower():
        notes.append(f"model reworded title '{suggested['title']}' -> '{proposed['title']}'")
    for key in ("location", "country", "max_days_old", "results_per_page"):
        if str(proposed[key]).lower() != str(suggested[key]).lower():
            notes.append(f"model proposed {key}={proposed[key]!r}; kept plan value {suggested[key]!r}")
    return final, "model", notes


def fetch(state: ScoutState, deps: Dependencies) -> dict:
    plan = state["search_plan"]
    attempt = state.get("broaden_count", 0) + 1
    existing = state.get("postings", [])
    entry: SearchLogEntry = {
        "attempt": attempt, "strategy": plan["strategy"], "titles": list(plan["titles"]),
        "location": plan["location"], "max_days_old": plan["max_days_old"], "fetched": 0,
        "dropped_too_old": 0, "duplicates_removed": 0, "new_unique": 0, "total_unique": len(existing),
        "errors": [], "chosen_by": None, "tool_args": None, "cache_hit": False, "captured_at": None,
        "api_calls": 0, "available_total": None, "guardrail_notes": [],
        "window_reference": None, "window_note": None,
    }
    if plan.get("exhausted"):
        entry["errors"] = ["nothing left to broaden; no request sent"]
        return {"search_log": [entry]}

    args, chosen_by, notes = choose_search_args(deps, state, _suggested_args(plan))
    message = deps.search_tool.invoke(
        {"type": "tool_call", "id": f"search_{attempt}", "name": deps.search_tool.name, "args": args})
    art = message.artifact

    seen = {p["id"] for p in existing}
    new = []
    for p in art["postings"]:
        if p["id"] not in seen:
            seen.add(p["id"])
            new.append(p)
    postings = existing + new
    entry.update(
        titles=[args["title"]], location=args["location"], fetched=art["fetched"],
        dropped_too_old=art["dropped_too_old"], duplicates_removed=len(art["postings"]) - len(new),
        new_unique=len(new), total_unique=len(postings), errors=[art["error"]] if art["error"] else [],
        chosen_by=chosen_by, tool_args=args, cache_hit=art["cache_hit"], captured_at=art["captured_at"],
        api_calls=art["api_calls"], available_total=art["available_total"], guardrail_notes=notes,
        window_reference=art.get("window_reference"), window_note=art.get("window_note"),
    )
    return {"postings": postings, "search_log": [entry]}
