"""Render a validated MarketBrief as Markdown.

The renderer only formats what is already in the brief; it computes nothing
new, so every number shown has passed MarketBrief validation.
"""

from __future__ import annotations

from scout.analysis.text import fmt_pct, pl
from scout.models.brief import MarketBrief, NoResultsReport, SearchAttempt

PERIOD_WORD = {"annual": "per year", "monthly": "per month", "weekly": "per week",
               "daily": "per day", "hourly": "per hour"}
SYNTHETIC_BANNER = (
    "> **SYNTHETIC FIXTURE DATA - NOT REAL MARKET FINDINGS.** "
    "This brief was generated from made-up test postings to demonstrate the format."
)


def _m(v: float) -> str:
    return f"{v:,.0f}"


def _cell(text: object) -> str:
    return str(text if text is not None else "-").replace("|", "\\|").replace("\n", " ")


def _ids(ids: list[str], limit: int = 5) -> str:
    shown = ", ".join(f"`{i}`" for i in ids[:limit])
    return shown + (f" +{len(ids) - limit} more" if len(ids) > limit else "")


def _attempt_line(a: SearchAttempt) -> str:
    where = a.location or "whole country"
    source = ("cache" if a.cache_hit else pl(a.api_calls, "API call")) if a.chosen_by else "no request"
    line = (f"Attempt {a.attempt} ({a.strategy}): query '{a.titles[0] if a.titles else '-'}' in {where}, "
            f"last {a.max_days_old} days → {a.fetched} returned, {a.dropped_too_old} older than "
            f"{a.max_days_old} days dropped, {pl(a.duplicates_removed, 'duplicate')}, {a.new_unique} new, "
            f"{a.total_unique} unique so far [{source}")
    if a.chosen_by:
        line += f"; arguments chosen by {a.chosen_by}"
    if a.available_total is not None:
        line += f"; Adzuna reported {pl(a.available_total, 'match', 'matches')}"
    line += "]"
    if a.guardrail_notes:
        line += f" Guardrails: {'; '.join(a.guardrail_notes)}."
    if a.errors:
        line += f" Errors: {'; '.join(a.errors)}."
    return line


def _where(location: str) -> str:
    return location or "the whole country"


def _plan_lines(plan) -> list[str]:
    """The search plan as drafted before fetching, in the order the steps would be used."""
    variants = " → ".join(f"'{t}'" for t in plan.title_variants)
    places = " → ".join(_where(x) for x in plan.locations)
    out = [f"- **Search plan (drafted before fetching):** title variants {variants}"
           + (" (no seniority words to drop, so one title)" if len(plan.title_variants) == 1 else "")
           + f"; locations {places}; last {plan.max_days_old} days; "
           f"target at least {plan.target_postings} relevant postings. Each later step runs only if there are still too few:"]
    out += [f"  {i}. '{st.title}' in {_where(st.location)}: {st.reason}" for i, st in enumerate(plan.steps, 1)]
    return out


def _review_lines(reviews) -> list[str]:
    return [f"- **Search plan review:** {r.note}" for r in reviews]


def render_no_results(report: NoResultsReport) -> str:
    out = [f"# Talent Market Brief: {report.role} - {report.location}", ""]
    if report.data_origin == "synthetic_fixture":
        out += [SYNTHETIC_BANNER, ""]
    out += ["## No brief could be produced", "", report.message, "",
            f"- **Request:** {report.request}"]
    for qa in report.questions_and_answers:
        out.append(f"- (round {qa.round}) {qa.question} → *{qa.answer}*")
    if report.search_plan:
        out += _plan_lines(report.search_plan)
    out += _review_lines(report.plan_reviews)
    if report.search_log:
        out.append("- **Search log:**")
        out += ["  - " + _attempt_line(a) for a in report.search_log]
    for label, items in (("Assumptions", report.assumptions), ("Limitations", report.limitations)):
        if items:
            out.append(f"- **{label}:**")
            out += [f"  - {x}" for x in items]
    return "\n".join(out) + "\n"


def render_markdown(brief: MarketBrief) -> str:
    b, rn, st = brief, brief.run_notes, brief.statistics
    out: list[str] = []
    w = out.append

    w(f"# Talent Market Brief: {b.role} - {b.location}")
    w("")
    if b.data_origin == "synthetic_fixture":
        w(SYNTHETIC_BANNER)
        w("")
    w(f"*Generated {rn.generated_at:%d %b %Y %H:%M} UTC · Source: {rn.data_source} · "
      f"{pl(rn.postings_analysed, 'unique posting')} analysed*")
    if rn.attribution:
        w("")
        w(f"*{rn.attribution}*")
    w("")

    w("## Summary")
    w("")
    w(b.summary)
    w("")

    o = b.hiring_outlook
    w(f"## Hiring outlook: **{o.label}**")
    w("")
    w(f"{o.reason} *(Confidence: {o.confidence}; based on {pl(o.support_count, 'analysed posting')}.)*")
    w("")
    w("> **Note:** this outlook is directional. It uses employer demand signals only: Adzuna's reported "
      "match count (an API figure, not independently verified) and employer breadth in the analysed sample. "
      "Candidate supply is not measured.")
    w("")
    w(f"How the label is chosen: {o.basis}")
    w("")

    w("## Key insights")
    w("")
    w("| # | Insight | Type | Confidence | Postings |")
    w("|---|---|---|---|---|")
    for i in b.insights:
        note = f" ⚠ {' '.join(i.quality_notes)}" if i.quality_notes else ""
        w(f"| {i.id} | {_cell(i.statement)}{_cell(note)} | {i.kind} | **{i.confidence}** | "
          f"{i.support_count} of {i.sample_size} |")
    w("")

    r = b.recommendations
    w("## Recommendations")
    w("")
    w(f"- **Job title:** {r.job_title.title} - {r.job_title.rationale}")
    if r.salary_band:
        s = r.salary_band
        w(f"- **Salary band:** {s.currency} {_m(s.low)} - {_m(s.high)} {PERIOD_WORD[s.period]} "
          f"(confidence {s.confidence}). {s.basis}")
    else:
        w(f"- **Salary band:** not recommended - {r.salary_band_unavailable_reason}")
    if r.top_skills:
        skills = ", ".join(f"{k.skill} ({pl(k.support_count, 'posting')}, {fmt_pct(k.share)})" for k in r.top_skills)
        w(f"- **Lead the job description with:** {skills}")
    w("")

    w("## Compensation detail")
    w("")
    sa = st.salary
    w(f"{len(sa.disclosed_ids)} of {pl(sa.total_postings, 'posting')} "
      f"{'discloses' if len(sa.disclosed_ids) == 1 else 'disclose'} an employer salary; "
      f"{len(sa.predicted_ids)} {'has' if len(sa.predicted_ids) == 1 else 'have'} only a jobs-API estimate; "
      f"{len(sa.no_salary_ids)} {'has' if len(sa.no_salary_ids) == 1 else 'have'} no salary.")
    w("")
    if sa.groups:
        w("| Source | Currency | Period | Postings | Median | Middle 50% | Range |")
        w("|---|---|---|---|---|---|---|")
        for g in sa.groups:
            src = "Employer-disclosed" if g.source == "employer_disclosed" else "Estimate (not disclosed)"
            conv = f" (incl. {', '.join(g.converted_from)} x12)" if g.converted_from else ""
            w(f"| {src} | {g.currency} | {g.period}{conv} | {g.n_postings} | {_m(g.median)} | "
              f"{_m(g.p25)} - {_m(g.p75)} | {_m(g.min)} - {_m(g.max)} |")
        w("")
    if sa.excluded:
        reasons: dict[str, list[str]] = {}
        for x in sa.excluded:
            reasons.setdefault(x.reason.replace("_", " "), []).append(x.posting_id)
        for reason, ids in reasons.items():
            w(f"Excluded from statistics ({reason}): {pl(len(ids), 'salary', 'salaries')}, e.g. {_ids(ids, 5)}. "
              "Full list in brief.json.")
        w("")
    w("Rules: " + " ".join(sa.conversion_rules))
    w("")

    w("## Skills")
    w("")
    sk = st.skills
    if sk.skills:
        w(f"Counted once per posting, across {pl(sk.postings_with_skills, 'posting')} with extracted skills.")
        w("")
        w("| Skill | Postings | Share | Spellings merged |")
        w("|---|---|---|---|")
        for s in sk.skills[:10]:
            w(f"| {_cell(s.skill)} | {s.n_postings} | {fmt_pct(s.share)} | {_cell(', '.join(s.variants))} |")
    else:
        w("No skills were extracted.")
    w("")

    w("## Top employers")
    w("")
    for e in st.demand.top_employers:
        w(f"- {e.name}: {pl(e.n_postings, 'posting')} ({_ids(e.posting_ids, 3)})")
    w("")

    w("## Evidence: representative postings")
    w("")
    if rn.attribution:
        w(f"{rn.attribution}. Each posting links to its source page.")
        w("")
    w("| Posting | Title | Employer | Location | Salary | Supports |")
    w("|---|---|---|---|---|---|")
    for e in b.evidence:
        link = f"[`{e.id}`]({e.url})" if e.url else f"`{e.id}`"
        w(f"| {link} | {_cell(e.title)} | {_cell(e.company)} | {_cell(e.location)} | "
          f"{_cell(e.salary_text)} | {', '.join(e.supports)} |")
    w("")

    w("## Run notes")
    w("")
    w(f"- **Request:** {rn.request}")
    if rn.questions_and_answers:
        w("- **Clarifying questions:**")
        for qa in rn.questions_and_answers:
            w(f"  - (round {qa.round}) {qa.question} → *{qa.answer}*")
    else:
        w("- **Clarifying questions:** none (request was clear)")
    if rn.adzuna_reported_total is not None:
        w(f"- **Adzuna-reported matches:** {rn.adzuna_reported_total} for the requested search "
          "(reported by the API, not counted or verified by this run)")
    w(f"- **Postings in this run:** {rn.postings_fetched} fetched, {pl(rn.duplicates_removed, 'duplicate')} removed, "
      f"{len(rn.relevance_exclusions)} excluded as unrelated titles, {rn.postings_analysed} analysed")
    if rn.relevance_exclusions:
        w("- **Excluded as unrelated titles:**")
        for x in rn.relevance_exclusions:
            w(f"  - `{x.posting_id}` {x.title}: {x.reason}")
    se = rn.skill_extraction
    if se and se.get("batches"):
        statuses = ", ".join(f"{v} {k}" for k, v in se["statuses"].items())
        w(f"- **Skill extraction:** {pl(se['postings'], 'posting')} in {pl(se['batches'], 'batch', 'batches')} of up to "
          f"{se['batch_size']} ({statuses}); "
          + (f"{se['model_kept']} skill mention(s) from the model kept after validation; " if "model_kept" in se else "")
          + f"{se['rejected_count']} model suggestion(s) rejected; "
          f"{se.get('dictionary_added', 0)} added by the known-skill list"
          + (f"; {len(se['failed_batches'])} batch(es) failed" if se["failed_batches"] else ""))
    if rn.search_plan:
        for line in _plan_lines(rn.search_plan):
            w(line)
    for line in _review_lines(rn.plan_reviews):
        w(line)
    if rn.search_log:
        w("- **Search log:**")
        for a in rn.search_log:
            w("  - " + _attempt_line(a))
    if rn.assumptions:
        w("- **Assumptions:**")
        for a in rn.assumptions:
            w(f"  - {a}")
    w("- **Limitations:**")
    for lim in rn.limitations:
        w(f"  - {lim}")
    c = rn.confidence_rules
    w(f"- **Confidence rules:** High = at least {c.high_min_support} supporting postings and good data quality; "
      f"Medium = at least {c.medium_min_support}, or High-sized evidence with limited quality; Low = fewer. "
      f"Limited quality = estimated salaries, salary middle-50% wider than {fmt_pct(c.max_relative_iqr)} of the median, "
      f"or skills found in under {fmt_pct(c.min_skill_coverage)} of postings.")
    w("")
    return "\n".join(out)
