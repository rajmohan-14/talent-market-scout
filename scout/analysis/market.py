"""Run every analysis over a list of normalized postings.

The statistics are computed over ALL postings in plain Python, so there is no
context-window limit here. Batching for >200 postings applies only to the LLM
step that extracts skills from descriptions (added when the LLM is wired in).
"""

from __future__ import annotations

from datetime import datetime

from scout.analysis.dedupe import dedupe
from scout.analysis.demand import analyse_demand
from scout.analysis.salary import analyse_salaries
from scout.analysis.skills import analyse_skills
from scout.config import SalaryRules
from scout.models.posting import JobPosting
from scout.models.stats import MarketStatistics


def analyse_market(postings: list[JobPosting], as_of: datetime,
                   salary_rules: SalaryRules | None = None) -> MarketStatistics:
    unique, report = dedupe(postings)
    return MarketStatistics(
        posting_ids=[p.id for p in unique],
        dedupe=report,
        demand=analyse_demand(unique, as_of),
        salary=analyse_salaries(unique, salary_rules or SalaryRules()),
        skills=analyse_skills(unique),
    )
