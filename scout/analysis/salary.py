"""Compensation analysis.

Rules (each is enforced in code below):
* One value per posting: the midpoint of the advertised range, or the single
  bound if only one is given.
* Postings are grouped by (source, currency, period). Employer-disclosed and
  predicted salaries are NEVER in the same group; currencies are NEVER converted
  (we have no explicit exchange-rate data).
* Period conversion happens only where a documented exact rule exists:
  monthly -> annual (x12). Hourly / daily / weekly -> annual would need an
  assumed number of working hours, so those stay in their own groups.
* Records whose period or currency is unknown are excluded from the numbers
  and listed with the reason.
* Quartiles use the inclusive method (statistics.quantiles), so they are always
  within the observed min..max.
"""

from __future__ import annotations

import statistics
from collections import defaultdict

from scout.config import SalaryRules
from scout.models.posting import JobPosting
from scout.models.stats import SalaryAnalysis, SalaryExclusion, SalaryGroupStat

PERIOD_CONVERSIONS: dict[tuple[str, str], float] = {("monthly", "annual"): 12.0}


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, q2, q3


def analyse_salaries(postings: list[JobPosting], rules: SalaryRules) -> SalaryAnalysis:
    total = len(postings)
    disclosed_ids, predicted_ids, no_salary_ids = [], [], []
    excluded: list[SalaryExclusion] = []
    groups: dict[tuple[str, str, str], list[tuple[str, float, str]]] = defaultdict(list)

    for p in postings:
        s = p.salary
        if s is None:
            no_salary_ids.append(p.id)
            continue
        (disclosed_ids if s.source == "employer_disclosed" else predicted_ids).append(p.id)

        if s.currency is None:
            excluded.append(SalaryExclusion(posting_id=p.id, reason="unknown_currency",
                                            detail=f"raw: {s.raw_text!r}"))
            continue
        if s.period == "unknown":
            excluded.append(SalaryExclusion(posting_id=p.id, reason="unknown_period",
                                            detail=f"raw: {s.raw_text!r}"))
            continue

        value, period, original = s.point_value, s.period, s.period
        if period == "monthly" and rules.convert_monthly_to_annual:
            value *= PERIOD_CONVERSIONS[("monthly", "annual")]
            period = "annual"
        groups[(s.source, s.currency, period)].append((p.id, value, original))

    stats: list[SalaryGroupStat] = []
    for (source, currency, period), rows in groups.items():
        values = sorted(v for _, v, _ in rows)
        q1, med, q3 = _quartiles(values)
        stats.append(SalaryGroupStat(
            source=source, currency=currency, period=period,
            n_postings=len(rows), median=med, p25=q1, p75=q3,
            min=values[0], max=values[-1],
            posting_ids=[pid for pid, _, _ in rows],
            converted_from=sorted({orig for _, _, orig in rows if orig != period}),
            converted_posting_ids=[pid for pid, _, orig in rows if orig != period],
        ))
    stats.sort(key=lambda g: (g.source != "employer_disclosed", -g.n_postings))

    rules_text = ["Currencies are never converted."]
    rules_text.append("Monthly salaries converted to annual (x12)." if rules.convert_monthly_to_annual
                      else "No period conversion applied.")
    rules_text.append("Hourly, daily and weekly pay are reported separately, never converted.")

    return SalaryAnalysis(
        total_postings=total,
        disclosed_ids=disclosed_ids,
        predicted_ids=predicted_ids,
        no_salary_ids=no_salary_ids,
        disclosed_share=round(len(disclosed_ids) / total, 4) if total else 0.0,
        predicted_share=round(len(predicted_ids) / total, 4) if total else 0.0,
        groups=stats,
        excluded=excluded,
        conversion_rules=rules_text,
    )


def primary_disclosed_group(analysis: SalaryAnalysis) -> SalaryGroupStat | None:
    """Largest employer-disclosed group, used for the recommended salary band."""
    disclosed = [g for g in analysis.groups if g.source == "employer_disclosed"]
    return max(disclosed, key=lambda g: g.n_postings) if disclosed else None
