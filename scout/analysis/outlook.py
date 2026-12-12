"""Hiring outlook: a documented, deterministic, demand-side rule.

Evidence used
* R - Adzuna's reported number of matching postings for the requested search
      (last 30 days). Reported by the API, not independently verified.
* n - postings actually analysed in this run (a sample of at most 50 per call).
* E - distinct employers among the n analysed postings.

Rule (thresholds in OutlookRules)
  volume  = "low" if R < low_volume_below, "high" if R >= high_volume_from,
            "medium" otherwise, "unknown" if R is missing
  breadth = E / n  (share of analysed postings from distinct employers)

  Hard to fill : volume is high AND breadth >= broad_employer_share AND E >= min_employers
                 (many recent postings, spread across many separate employers)
  Favourable   : volume is low OR E < min_employers
                 (few postings or few employers competing for candidates)
  Competitive  : everything else (including medium volume, or unknown volume
                 with enough employers - without R we never claim Hard to fill)

Limitations: postings measure employer demand only. Candidate supply, time to
hire and pay competitiveness are not measured, so the label is directional.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from scout.config import OutlookRules

Label = Literal["Favourable", "Competitive", "Hard to fill"]


@dataclass(frozen=True)
class OutlookDecision:
    label: Label
    volume: Literal["low", "medium", "high", "unknown"]
    breadth: float
    reported_total: int | None
    analysed: int
    employers: int


def volume_band(reported_total: int | None, rules: OutlookRules) -> str:
    if reported_total is None:
        return "unknown"
    if reported_total < rules.low_volume_below:
        return "low"
    if reported_total >= rules.high_volume_from:
        return "high"
    return "medium"


def decide_outlook(reported_total: int | None, analysed: int, employers: int,
                   rules: OutlookRules) -> OutlookDecision:
    volume = volume_band(reported_total, rules)
    breadth = employers / analysed if analysed else 0.0
    if volume == "high" and breadth >= rules.broad_employer_share and employers >= rules.min_employers:
        label: Label = "Hard to fill"
    elif volume == "low" or employers < rules.min_employers:
        label = "Favourable"
    else:
        label = "Competitive"
    return OutlookDecision(label, volume, round(breadth, 4), reported_total, analysed, employers)


def describe_rule(rules: OutlookRules) -> str:
    return (f"Directional demand-side rule: Hard to fill = Adzuna reports at least {rules.high_volume_from} matches "
            f"AND at least {rules.broad_employer_share:.0%} of analysed postings come from distinct employers AND "
            f"at least {rules.min_employers} employers; Favourable = fewer than {rules.low_volume_below} reported "
            f"matches OR fewer than {rules.min_employers} employers; otherwise Competitive. Adzuna's total is "
            "reported by the API and not independently verified; candidate supply is not measured.")
