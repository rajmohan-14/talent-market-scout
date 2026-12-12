"""Demand and volume: posting counts, recency and top hiring employers."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone

from scout.analysis.text import company_key
from scout.models.posting import JobPosting
from scout.models.stats import DemandAnalysis, EmployerStat


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def analyse_demand(postings: list[JobPosting], as_of: datetime, top_n: int = 5) -> DemandAnalysis:
    as_of = _aware(as_of)
    by_employer: dict[str, list[str]] = defaultdict(list)
    display: dict[str, str] = {}
    unknown_employer: list[str] = []
    dated: list[tuple[str, datetime]] = []
    undated: list[str] = []

    for p in postings:
        key = company_key(p.company)
        if key:
            by_employer[key].append(p.id)
            display.setdefault(key, p.company.strip())  # type: ignore[union-attr]
        else:
            unknown_employer.append(p.id)
        if p.created:
            dated.append((p.id, _aware(p.created)))
        else:
            undated.append(p.id)

    employers = sorted(by_employer.items(), key=lambda kv: (-len(kv[1]), display[kv[0]].lower()))
    top = [EmployerStat(name=display[k], n_postings=len(ids), posting_ids=ids) for k, ids in employers[:top_n]]

    return DemandAnalysis(
        total_postings=len(postings),
        distinct_employers=len(by_employer),
        top_employers=top,
        unknown_employer_ids=unknown_employer,
        as_of=as_of,
        newest=max((d for _, d in dated), default=None),
        oldest=min((d for _, d in dated), default=None),
        recent_7d_ids=[pid for pid, d in dated if as_of - d <= timedelta(days=7)],
        recent_30d_ids=[pid for pid, d in dated if as_of - d <= timedelta(days=30)],
        undated_ids=undated,
    )
