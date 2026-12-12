"""Map raw Adzuna search results to normalized JobPosting objects.

Facts below were checked against a real response (tests/fixtures/adzuna/):
* `id` arrives as a string or a number -> always stored as str.
* `salary_is_predicted` arrives as the STRING "0"/"1" (docs example shows a
  number). It is "0" even when a posting has no salary at all, so "0" means
  "not an Adzuna estimate", not "salary disclosed".
* `description` is a ~500-character snippet ending in "...".
* `redirect_url` carries tracking parameters (utm_source holds the app id),
  so its query string is removed. `adref` is an opaque tracking token and is
  dropped.

Salary rules:
* salary present + flag "0" -> employer_disclosed. Period/currency come ONLY
  from a configured, observed country convention (Settings.adzuna_salary_conventions);
  without one they stay unknown / None.
* salary present + flag "1" -> predicted, period unknown, currency None
  (no convention has been verified for predicted salaries).
* salary present + flag missing/unrecognised -> salary dropped, reason recorded.
* no salary -> salary None, whatever the flag says.
The raw values are always kept in Salary.raw_text and JobPosting.raw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from scout.config import Settings
from scout.models.posting import JobPosting, Salary

DROPPED_FIELDS = {"adref"}  # tracking token, not needed for analysis or tests
_TRUE = {"1", "true"}
_FALSE = {"0", "false"}


@dataclass
class MappingReport:
    total: int = 0
    mapped: int = 0
    skipped: list[tuple[int, str]] = field(default_factory=list)  # (index in results, reason)
    salary_disclosed_with_convention: int = 0
    salary_disclosed_period_unknown: int = 0
    salary_predicted: int = 0
    salary_missing: int = 0
    salary_dropped: list[tuple[str, str]] = field(default_factory=list)  # (posting id, reason)


def strip_tracking(url: str | None) -> str | None:
    """Remove query string and fragment (utm_* parameters carry the app id)."""
    if not url:
        return None
    return url.split("?", 1)[0].split("#", 1)[0]


def sanitize_raw(raw: dict[str, Any]) -> dict[str, Any]:
    clean = {k: v for k, v in raw.items() if k not in DROPPED_FIELDS}
    if "redirect_url" in clean:
        clean["redirect_url"] = strip_tracking(clean["redirect_url"])
    return clean


def parse_predicted_flag(value: Any) -> bool | None:
    """'1'/1/True -> True, '0'/0/False -> False, anything else -> None (unknown)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in _TRUE | _FALSE:
        return value.strip().lower() in _TRUE
    return None


def _positive(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _parse_date(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def map_salary(raw: dict[str, Any], country: str, settings: Settings) -> tuple[Salary | None, str]:
    """Return (salary or None, outcome) where outcome names the rule applied."""
    lo, hi = _positive(raw.get("salary_min")), _positive(raw.get("salary_max"))
    if lo is None and hi is None:
        return None, "missing"
    flag_raw = raw.get("salary_is_predicted")
    predicted = parse_predicted_flag(flag_raw)
    raw_text = (f"adzuna/{country}: salary_min={raw.get('salary_min')!r} "
                f"salary_max={raw.get('salary_max')!r} salary_is_predicted={flag_raw!r}")
    if predicted is None:
        return None, f"dropped: unrecognised salary_is_predicted={flag_raw!r}"
    if lo is not None and hi is not None and lo > hi:
        return None, f"dropped: salary_min {lo} > salary_max {hi}"

    if predicted:
        return Salary(min=lo, max=hi, currency=None, period="unknown", source="predicted", raw_text=raw_text,
                      basis="Adzuna estimate; no verified period/currency convention for predicted salaries"), "predicted"

    convention = settings.adzuna_salary_conventions.get(country) if settings.use_adzuna_salary_conventions else None
    if convention is None:
        why = ("conventions disabled" if not settings.use_adzuna_salary_conventions
               else f"no verified convention for country '{country}'")
        return Salary(min=lo, max=hi, currency=None, period="unknown", source="employer_disclosed",
                      raw_text=raw_text, basis=f"Period/currency unknown: {why}"), "disclosed_period_unknown"
    return Salary(min=lo, max=hi, currency=convention.currency, period=convention.period,
                  source="employer_disclosed", raw_text=raw_text,
                  basis=(f"Observed Adzuna '{country}' convention (verified {convention.verified_on}, "
                         f"not an official Adzuna guarantee): {convention.period} {convention.currency}")
                  ), "disclosed_with_convention"


def map_job(raw: dict[str, Any], country: str, settings: Settings) -> tuple[JobPosting, str]:
    clean = sanitize_raw(raw)
    salary, outcome = map_salary(clean, country, settings)
    posting = JobPosting(
        id=str(clean["id"]).strip() if clean.get("id") is not None else "",
        source="adzuna",
        title=(clean.get("title") or "").strip(),
        company=((clean.get("company") or {}).get("display_name") or None),
        location=((clean.get("location") or {}).get("display_name") or None),
        country=country,
        created=_parse_date(clean.get("created")),
        url=clean.get("redirect_url"),
        description=clean.get("description"),
        contract_time=clean.get("contract_time"),
        contract_type=clean.get("contract_type"),
        salary=salary,
        raw=clean,
    )
    return posting, outcome


def map_response(data: dict[str, Any], country: str, settings: Settings) -> tuple[list[JobPosting], MappingReport]:
    """Map every result; a malformed record is skipped and reported, never fatal."""
    results = data.get("results") or []
    report = MappingReport(total=len(results))
    postings: list[JobPosting] = []
    for i, raw in enumerate(results):
        if not isinstance(raw, dict):
            report.skipped.append((i, "not an object"))
            continue
        try:
            posting, outcome = map_job(raw, country, settings)
        except ValidationError as e:
            report.skipped.append((i, f"invalid record: {e.errors()[0]['loc']} {e.errors()[0]['msg']}"))
            continue
        postings.append(posting)
        report.mapped += 1
        if outcome == "missing":
            report.salary_missing += 1
        elif outcome == "predicted":
            report.salary_predicted += 1
        elif outcome == "disclosed_with_convention":
            report.salary_disclosed_with_convention += 1
        elif outcome == "disclosed_period_unknown":
            report.salary_disclosed_period_unknown += 1
        else:
            report.salary_dropped.append((posting.id, outcome))
    return postings, report


def convention_assumption(country: str, settings: Settings) -> str | None:
    """Sentence for the brief's assumptions when a convention was applied."""
    if not settings.use_adzuna_salary_conventions:
        return None
    c = settings.adzuna_salary_conventions.get(country)
    if c is None:
        return None
    return (f"Adzuna '{country}' employer-disclosed salaries treated as {c.period} {c.currency}: an observed, "
            f"configurable convention (checked {c.verified_on} on {len(c.verified_posting_ids)} postings), "
            f"not an official Adzuna guarantee. Period: {c.period_evidence} Currency: {c.currency_evidence} "
            + (f"Coverage: {c.coverage} " if c.coverage else "")
            + "Adzuna-predicted salaries are not covered and stay out of employer-disclosed statistics.")
