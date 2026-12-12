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


def analyse(state: ScoutState, deps: Dependencies) -> dict:
    postings = []
    for raw in state.get("postings", []):
        p = JobPosting.model_validate(raw)
        if not p.skills_raw:
            p = p.model_copy(update={"skills_raw": extract_known_skills(p.description)})
        postings.append(p)
    stats = analyse_market(postings, as_of=deps.now(), salary_rules=deps.settings.salary)
    n, target = len(stats.posting_ids), deps.settings.search.min_relevant_postings
    return {
        "postings": [p.model_dump(mode="json") for p in postings],
        "analysis": {
            "posting_count": n,
            "target_postings": target,
            "fetch_attempts": len(state.get("search_log", [])),
            "insufficient_data": n < target,
            "statistics": stats.model_dump(mode="json"),
        },
    }


def _run_limitations(state: ScoutState, analysis: dict) -> list[str]:
    log = state.get("search_log", [])
    notes = []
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
    postings = [JobPosting.model_validate(p) for p in state.get("postings", [])]
    qa = [QA(round=x["round"], question=x["question"], answer=x["answer"])
          for x in state.get("clarification_answers", [])]
    log = state.get("search_log", [])
    assumptions = list(state.get("assumptions", []))
    if any(p.salary and p.salary.basis and p.salary.basis.startswith("Observed") for p in postings):
        assumptions.append(convention_assumption(state.get("country") or "", deps.settings))
    limitations = _run_limitations(state, analysis)
    source = "Adzuna API" + (" (partly from cache)" if any(e.get("cache_hit") for e in log) else "")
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
    ), deps.settings)
    return {"brief": brief.model_dump(mode="json"), "report_markdown": render_markdown(brief)}
