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

from datetime import datetime, timezone

from scout.analysis.market import analyse_market
from scout.nodes.skills import merge_skill_batches
from scout.brief_builder import BriefContext, build_brief
from scout.deps import Dependencies
from scout.models.brief import QA, NoResultsReport, SearchAttempt
from scout.models.posting import JobPosting
from scout.models.stats import MarketStatistics
from scout.report.markdown import render_markdown, render_no_results
from scout.sources.adzuna_mapper import convention_assumption
from scout.state import ScoutState

SKILLS_RULES_LIMITATION = ("Skills are counted only when a known skill name literally appears in Adzuna's "
                           "~500-character description snippet; skills outside the known list or beyond the "
                           "snippet's cut-off are not counted.")
SKILLS_MODEL_LIMITATION = ("Skills were extracted by the LLM in batches from Adzuna's ~500-character description "
                           "snippets, plus a fixed list of known skills, and kept only if they literally appear in "
                           "that posting's text (documented aliases such as Postgres/PostgreSQL allowed; single "
                           "generic words such as 'analytics' rejected); skills beyond the snippet's cut-off are "
                           "not counted.")


def skills_notes(extraction: dict) -> tuple[str, list[str], list[str]]:
    """Return (limitation sentence, extra limitations, quality notes that cap skill confidence)."""
    statuses = extraction.get("statuses", {})
    used_model = any(k in statuses for k in ("model", "fallback model"))
    limitation = SKILLS_MODEL_LIMITATION if used_model else SKILLS_RULES_LIMITATION
    extra, quality = [], []
    if extraction.get("failed_batches"):
        idx = ", ".join(str(b["batch_index"] + 1) for b in extraction["failed_batches"])
        extra.append(f"Skill extraction failed for batch(es) {idx} of {extraction['batches']} "
                     f"({'; '.join(e for b in extraction['failed_batches'] for e in b['errors'])}); "
                     "those postings' skills come from rule-based matching.")
    fallback = extraction.get("rule_fallback_posting_ids", [])
    if fallback:  # failed batches or postings the model skipped: always lowers skill confidence
        quality.append(f"Skills for {len(fallback)} posting(s) came from the rule-based fallback, not the model.")
    if statuses.get("fallback model"):
        extra.append(f"{statuses['fallback model']} batch(es) used the fallback model after the primary model failed.")
    if extraction.get("rejected_count"):
        extra.append(f"{extraction['rejected_count']} model-suggested skill mention(s) were rejected because they "
                     "do not appear in the posting text (examples in brief.json).")
    return limitation, extra, quality


ADZUNA_DOMAINS = {"in": "https://www.adzuna.in", "gb": "https://www.adzuna.co.uk", "us": "https://www.adzuna.com"}


def attribution_for(country: str | None) -> str:
    site = ADZUNA_DOMAINS.get(country or "", "https://www.adzuna.com")
    return f"Jobs by Adzuna. Vacancy and salary data from The Adzuna API ({site})"


def data_as_of(log: list[dict], now: datetime) -> datetime:
    """Reference time for recency statistics: when the data was captured.

    Uses the earliest capture time among the fetch attempts, matching the
    30-day filter in the search tool, so a cached rerun reports the same
    recency figures as the original run. Falls back to `now`.
    """
    times = []
    for e in log:
        try:
            t = datetime.fromisoformat(e.get("captured_at") or "")
        except ValueError:
            continue
        times.append(t if t.tzinfo else t.replace(tzinfo=timezone.utc))
    aware_now = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    return min([*times, aware_now])


def analyse(state: ScoutState, deps: Dependencies) -> dict:
    """Merge the batch skill results (in batch order) and run the deterministic statistics."""
    excluded = {x["posting_id"] for x in state.get("relevance_exclusions", [])}
    skills_by_id, extraction = merge_skill_batches(state.get("skill_batches", []),
                                                   deps.settings.search.analysis_batch_size)
    postings = []
    for raw in state.get("postings", []):
        p = JobPosting.model_validate(raw)
        if p.id in skills_by_id:
            p = p.model_copy(update={"skills_raw": skills_by_id[p.id]})
        postings.append(p)
    relevant = [p for p in postings if p.id not in excluded]
    stats = analyse_market(relevant, as_of=data_as_of(state.get("search_log", []), deps.now()),
                           salary_rules=deps.settings.salary)
    n, target = len(stats.posting_ids), deps.settings.search.min_relevant_postings
    return {
        "postings": [p.model_dump(mode="json") for p in postings],
        "analysis": {
            "posting_count": n,
            "target_postings": target,
            "fetch_attempts": len(state.get("search_log", [])),
            "insufficient_data": n < target,
            "relevance_exclusions": state.get("relevance_exclusions", []),
            "skill_extraction": extraction,
            "statistics": stats.model_dump(mode="json"),
        },
    }


def _is_timestamp(value: str | None) -> bool:
    try:
        datetime.fromisoformat(value or "")
    except ValueError:
        return False
    return True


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
        timed = all(_is_timestamp(c) for c in cached)
        notes.append(f"Some postings came from a cached Adzuna response captured at {', '.join(cached)}"
                     + ("; the 30-day window is measured from that capture time." if timed else "."))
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

    extraction = analysis.get("skill_extraction") or {}
    skill_limitation, skill_extra, skill_quality = skills_notes(extraction)
    stats = MarketStatistics.model_validate(analysis["statistics"])
    brief = build_brief(stats, postings, BriefContext(
        request=state["request"], role=state["role"], location=location,
        data_origin=deps.data_origin, data_source=source, generated_at=deps.now(),
        postings_fetched=sum(e.get("fetched", 0) for e in log),
        questions_and_answers=[q.model_dump() for q in qa], search_log=log,
        assumptions=assumptions, extra_limitations=limitations + skill_extra + [skill_limitation],
        reported_total=reported_total, relevance_exclusions=analysis.get("relevance_exclusions", []),
        attribution=attribution, skill_extraction=extraction, skill_quality_notes=skill_quality,
    ), deps.settings)
    return {"brief": brief.model_dump(mode="json"), "report_markdown": render_markdown(brief)}
