"""Check that every posting cited by a statistic actually contains that data.

MarketBrief's own validator proves that ids exist and that each claim's ids
equal the ids of the statistic it comes from. This module goes one step
further and opens the postings themselves: a posting cited for "SQL" must list
SQL, a posting cited in the INR/annual disclosed salary group must have an
employer-disclosed INR salary that is annual (or monthly, converted), etc.

build_brief() runs this and refuses to return a brief with any problem.
"""

from __future__ import annotations

from datetime import timedelta

from scout.analysis.skills import _ALIAS_LOOKUP, skill_key
from scout.analysis.text import clean, company_key
from scout.models.brief import MarketBrief
from scout.models.posting import JobPosting


class EvidenceError(ValueError):
    pass


def _skills_of(p: JobPosting) -> set[str]:
    out = set()
    for raw in p.skills_raw:
        key = skill_key(raw)
        if key:
            out.add(_ALIAS_LOOKUP.get(key, key))  # canonical name, or the cleaned key for unknown skills
    return out


def find_evidence_problems(brief: MarketBrief, postings: list[JobPosting]) -> list[str]:
    by_id = {p.id: p for p in postings}
    st = brief.statistics
    problems: list[str] = []

    missing = [pid for pid in st.posting_ids if pid not in by_id]
    if missing:
        return [f"analysed ids not found in postings: {missing}"]

    sa = st.salary
    for pid in sa.disclosed_ids:
        s = by_id[pid].salary
        if s is None or s.source != "employer_disclosed":
            problems.append(f"{pid} listed as employer-disclosed but has no disclosed salary")
    for pid in sa.predicted_ids:
        s = by_id[pid].salary
        if s is None or s.source != "predicted":
            problems.append(f"{pid} listed as predicted but has no predicted salary")
    for pid in sa.no_salary_ids:
        if by_id[pid].salary is not None:
            problems.append(f"{pid} listed as having no salary but has one")

    for g in sa.groups:
        for pid in g.posting_ids:
            s = by_id[pid].salary
            converted = pid in g.converted_posting_ids
            ok_period = (s is not None) and (s.period == g.period or
                                             (converted and s.period in g.converted_from))
            if s is None or s.source != g.source or s.currency != g.currency or not ok_period:
                problems.append(f"{pid} cited in salary group {g.source}/{g.currency}/{g.period} "
                                f"but its salary is {s.source if s else None}/{s.currency if s else None}/{s.period if s else None}")

    for sk in st.skills.skills:
        target = _ALIAS_LOOKUP.get(skill_key(sk.skill), skill_key(sk.skill))
        for pid in sk.posting_ids:
            if target not in _skills_of(by_id[pid]):
                problems.append(f"{pid} cited for skill {sk.skill!r} but does not list it")

    for e in st.demand.top_employers:
        for pid in e.posting_ids:
            if company_key(by_id[pid].company) != company_key(e.name):
                problems.append(f"{pid} cited for employer {e.name!r} but its employer is {by_id[pid].company!r}")

    as_of = st.demand.as_of
    for pid in st.demand.recent_30d_ids:
        c = by_id[pid].created
        if c is None or as_of - (c if c.tzinfo else c.replace(tzinfo=as_of.tzinfo)) > timedelta(days=30):
            problems.append(f"{pid} cited as posted in the last 30 days but was created {c}")

    title = clean(brief.recommendations.job_title.title)
    for pid in brief.recommendations.job_title.supporting_posting_ids:
        if clean(by_id[pid].title) != title:
            problems.append(f"{pid} cited for title {brief.recommendations.job_title.title!r} but is {by_id[pid].title!r}")

    for ev in brief.evidence:
        p = by_id[ev.id]
        if (ev.title, ev.company) != (p.title, p.company):
            problems.append(f"evidence {ev.id} does not match the posting's title/company")

    return problems


def verify_evidence(brief: MarketBrief, postings: list[JobPosting]) -> None:
    problems = find_evidence_problems(brief, postings)
    if problems:
        raise EvidenceError("evidence check failed:\n- " + "\n- ".join(problems))
