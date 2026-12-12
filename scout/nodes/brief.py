"""analyse and write_brief: deterministic analysis and the validated brief.

analyse   - rebuilds JobPosting objects from state, adds skills that literally
            appear in each snippet, and runs the pure-Python market analysis.
write_brief - builds the Pydantic MarketBrief (which validates every posting id,
            count and confidence label), checks the evidence against the
            postings, and renders Markdown. With zero postings it writes a
            NoResultsReport instead of inventing a brief.
No LLM is involved in either node: every number comes from the postings.
"""

from __future__ import annotations

from scout.analysis.market import analyse_market
from scout.analysis.relevance import relevance_reason
from scout.analysis.skill_extraction import extract_known_skills
from scout.brief_builder import BriefContext, build_brief
from scout.deps import Dependencies
from scout.models.brief import QA, NoResultsReport, SearchAttempt
from scout.models.posting import JobPosting
from scout.models.stats import MarketStatistics
from scout.report.markdown import render_markdown, render_no_results
from scout.sources.adzuna_mapper import convention_assumption
from scout.state import ScoutState

SKILLS_LIMITATION = ("Skills are counted only when a known skill name literally appears in Adzuna's "
                     "~500-character description snippet; skills outside the known list or beyond the "
                     "snippet's cut-off are not counted.")


ADZUNA_DOMAINS = {"in": "https://www.adzuna.in", "gb": "https://www.adzuna.co.uk", "us": "https://www.adzuna.com"}


def attribution_for(country: str | None) -> str:
    site = ADZUNA_DOMAINS.get(country or "", "https://www.adzuna.com")
    return f"Jobs by Adzuna. Vacancy and salary data from The Adzuna API ({site})"


def analyse(state: ScoutState, deps: Dependencies) -> dict:
    postings, exclusions = [], []
    for raw in state.get("postings", []):
        p = JobPosting.model_validate(raw)
        if not p.skills_raw:
            p = p.model_copy(update={"skills_raw": extract_known_skills(p.description)})
        postings.append(p)
    relevant = []
    for p in postings:  # conservative: only titles sharing no word with the role are excluded
        reason = relevance_reason(p.title, state["role"])
        if reason:
            exclusions.append({"posting_id": p.id, "title": p.title, "reason": reason})
        else:
            relevant.append(p)
    stats = analyse_market(relevant, as_of=deps.now(), salary_rules=deps.settings.salary)
    n, target = len(stats.posting_ids), deps.settings.search.min_relevant_postings
    return {
        "postings": [p.model_dump(mode="json") for p in postings],
        "analysis": {
            "posting_count": n,
            "target_postings": target,
            "fetch_attempts": len(state.get("search_log", [])),
            "insufficient_data": n < target,
            "relevance_exclusions": exclusions,
            "statistics": stats.model_dump(mode="json"),
        },
    }


def _run_limitations(state: ScoutState, analysis: dict) -> list[str]:
    log = state.get("search_log", [])
    notes = []
    if analysis.get("relevance_exclusions"):
        k = len(analysis["relevance_exclusions"])
        notes.append(f"{k} returned posting{'' if k == 1 else 's'} excluded because the title shares no word with "
                     "the requested role (listed in the run notes); borderline titles are kept, so some "
                     "loosely related roles remain in the analysis.")
    if analysis["insufficient_data"]:
        notes.append(f"Search ended after {len(log)} attempt(s) with {analysis['posting_count']} unique postings, "
                     f"below the target of {analysis['target_postings']}; findings are limited.")
    if any(e["location"] == "" for e in log) and state.get("location"):
        notes.append(f"The search was widened beyond '{state['location']}' to the whole country; "
                     "some postings are from other locations.")
    old = sum(e.get("dropped_too_old", 0) for e in log)
    if old:
        notes.append(f"{old} returned postings were older than 30 days and were discarded.")
    cached = [e["captured_at"] for e in log if e.get("cache_hit")]
    if cached:
        notes.append(f"Some postings came from a cached Adzuna response captured at {', '.join(cached)}.")
    for e in log:
        for err in e.get("errors", []):
            notes.append(f"Attempt {e['attempt']}: {err}")
    return notes


def write_brief(state: ScoutState, deps: Dependencies) -> dict:
    analysis = state["analysis"]
    excluded = {x["posting_id"] for x in analysis.get("relevance_exclusions", [])}
    postings = [JobPosting.model_validate(p) for p in state.get("postings", []) if p["id"] not in excluded]
    first = log[0] if (log := state.get("search_log", [])) else None
    reported_total = first["available_total"] if first and not first["errors"] else None
    attribution = attribution_for(state.get("country")) if deps.data_origin == "live" else None
    qa = [QA(round=x["round"], question=x["question"], answer=x["answer"])
          for x in state.get("clarification_answers", [])]
    log = state.get("search_log", [])
    assumptions = list(state.get("intake_notes", [])) + list(state.get("assumptions", []))
    if any(p.salary and p.salary.basis and p.salary.basis.startswith("Observed") for p in postings):
        assumptions.append(convention_assumption(state.get("country") or "", deps.settings))
    limitations = _run_limitations(state, analysis)
    requested = [e for e in log if e.get("chosen_by")]
    hits = sum(1 for e in requested if e.get("cache_hit"))
    source = "Adzuna API" + ("" if not hits else " (cached response)" if hits == len(requested) else " (partly cached)")
    location = state.get("location") or "(whole country)"

    if not postings:
        report = NoResultsReport(
            data_origin=deps.data_origin, role=state["role"], location=location,
            request=state["request"], generated_at=deps.now(),
            message=("No postings from the last 30 days were found after "
                     f"{len(log)} search attempt(s), so no market statistics can be given."),
            questions_and_answers=qa, search_log=[SearchAttempt(**e) for e in log],
            assumptions=assumptions, limitations=limitations)
        return {"brief": None, "report_markdown": render_no_results(report)}

    stats = MarketStatistics.model_validate(analysis["statistics"])
    brief = build_brief(stats, postings, BriefContext(
        request=state["request"], role=state["role"], location=location,
        data_origin=deps.data_origin, data_source=source, generated_at=deps.now(),
        postings_fetched=sum(e.get("fetched", 0) for e in log),
        questions_and_answers=[q.model_dump() for q in qa], search_log=log,
        assumptions=assumptions, extra_limitations=limitations + [SKILLS_LIMITATION],
        reported_total=reported_total, relevance_exclusions=analysis.get("relevance_exclusions", []),
        attribution=attribution,
    ), deps.settings)
    return {"brief": brief.model_dump(mode="json"), "report_markdown": render_markdown(brief)}
