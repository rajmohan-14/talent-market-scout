"""SYNTHETIC test fixtures - made-up postings, NOT real market data.

Ids start with 'SYN-' and employer names end in '(Synthetic)' so that output
built from these fixtures can never be mistaken for real findings.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from scout.models.posting import JobPosting, Salary

AS_OF = datetime(2026, 12, 12, tzinfo=timezone.utc)


def posting(pid: str, **kw) -> JobPosting:
    defaults = dict(
        id=f"SYN-{pid}", source="synthetic", title="Data Analyst",
        company="Alpha Analytics (Synthetic)", location="Bengaluru", country="in",
        created=AS_OF - timedelta(days=3), url=None, description=None, skills_raw=[],
    )
    defaults.update(kw)
    return JobPosting(**defaults)


def disclosed(lo, hi, currency="INR", period="annual") -> Salary:
    return Salary(min=lo, max=hi, currency=currency, period=period, source="employer_disclosed",
                  raw_text=f"{lo}-{hi} {currency} {period}")


def predicted(value, currency="INR", period="annual") -> Salary:
    return Salary(min=value, max=value, currency=currency, period=period, source="predicted",
                  raw_text=f"est. {value} {currency} {period}")


def market_dataset() -> list[JobPosting]:
    """40 synthetic postings exercising every analysis rule."""
    companies = ["Alpha Analytics (Synthetic)", "Beta Retail (Synthetic)", "Gamma Bank (Synthetic)",
                 "Delta Health (Synthetic)", "Epsilon Logistics (Synthetic)"]
    skill_sets = [
        ["SQL", "Python", "Power BI"],
        ["sql", "Excel", "Tableau", "Postgres"],
        ["SQL", "python3", "PostgreSQL", "Statistics"],
        ["Advanced Excel", "SQL", "PowerBI"],
        ["Python", "SQL", "SQL", "Communication skills"],
    ]
    out: list[JobPosting] = []
    for i in range(1, 41):
        kw: dict = dict(company=companies[i % 5], skills_raw=skill_sets[i % 5],
                        created=AS_OF - timedelta(days=(i * 2) % 50))
        if i <= 20:  # employer-disclosed annual INR
            kw["salary"] = disclosed(500_000 + i * 20_000, 700_000 + i * 20_000)
        elif i <= 23:  # employer-disclosed monthly INR -> converted x12
            kw["salary"] = disclosed(50_000, 60_000, period="monthly")
        elif i <= 31:  # Adzuna-style estimate, must stay separate
            kw["salary"] = predicted(650_000 + i * 1_000)
        elif i <= 33:  # period unknown -> excluded
            kw["salary"] = Salary(min=800_000, max=900_000, currency="INR", source="employer_disclosed",
                                  raw_text="8-9 (period not stated)")
        elif i == 34:  # different currency -> its own group
            kw["salary"] = disclosed(40_000, 50_000, currency="USD")
        elif i == 35:  # hourly -> its own group, never converted
            kw["salary"] = disclosed(400, 500, period="hourly")
        if i in (36, 37):
            kw["skills_raw"] = []  # postings without extracted skills
        if i == 38:
            kw["created"] = None  # undated posting
        if i == 39:
            kw["company"] = None  # employer not given
        out.append(posting(f"{i:03d}", **kw))
    return out
