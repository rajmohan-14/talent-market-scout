"""Configuration: credentials from the environment plus tunable agent limits.

Credentials are held as pydantic ``SecretStr`` so that printing or logging a
Settings object shows ``**********`` instead of the key. Use
``credential_status()`` to report which keys are present without exposing them.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_CREDENTIALS = ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GROQ_API_KEY")


class ConfidenceThresholds(BaseModel):
    """Rules for tagging an insight High / Medium / Low.

    * Sample size: High needs >= high_min_support postings (around 30 is where a
      median or a percentage stops moving much when a few postings change);
      Medium needs >= medium_min_support (enough to be directional).
    * Evidence consistency: salary evidence whose middle 50% is wider than
      max_relative_iqr x median is "mixed", so it is capped at Medium.
    * Data quality: estimated (predicted) salaries, or skills extracted from
      fewer than min_skill_coverage of postings, are also capped at Medium.
    """

    high_min_support: int = Field(30, description="Min supporting postings for High")
    medium_min_support: int = Field(10, description="Min supporting postings for Medium")
    max_relative_iqr: float = Field(0.6, description="(p75 - p25) / median above this = mixed salary evidence")
    min_skill_coverage: float = Field(0.5, description="Share of postings with extracted skills needed for 'good' skills data")


class SalaryRules(BaseModel):
    """Which period conversions are allowed. Currencies are never converted."""

    convert_monthly_to_annual: bool = True  # x12 is exact by definition
    min_band_sample: int = 5  # min employer-disclosed postings to recommend a salary band


class OutlookRules(BaseModel):
    """Directional, demand-side rule for the hiring outlook (see scout/analysis/outlook.py).

    Inputs: Adzuna's REPORTED match count for the search (not independently
    verified), and employer breadth in the analysed sample. Candidate supply is
    not measured by any input. All thresholds are judgement calls, kept here so
    they can be tuned and are stated in every brief.
    """

    low_volume_below: int = 50  # fewer reported matches than one 50-result page -> low volume
    high_volume_from: int = 300  # six or more pages of recent postings -> high volume
    broad_employer_share: float = 0.6  # distinct employers / analysed postings
    min_employers: int = 10  # fewer distinct employers -> little competition for candidates


class SearchLimits(BaseModel):
    """Limits for the fetch / broaden loop and batched analysis."""

    max_broaden_retries: int = 2  # assessment: broaden at most twice
    min_relevant_postings: int = 20  # below this, the search counts as insufficient
    max_postings: int = 300  # hard cap on postings fetched per run
    # Postings per LLM skill-extraction batch. 25 keeps one request near 3,800 input tokens; on Groq's free
    # tier gpt-oss-120b allows 8,000 tokens per minute, and a 50-posting batch (~7,500 input tokens) was
    # rejected as too large (HTTP 413). Raise it on a higher-limit plan.
    analysis_batch_size: int = 25
    skill_batch_concurrency: int = 2  # batches in flight at once; Groq rate-limit responses are retried
    request_timeout_s: float = 15.0


class ClarifyLimits(BaseModel):
    """Limits for the human-in-the-loop clarification loop."""

    max_rounds: int = 2  # pause at most twice; then proceed with stated assumptions
    max_questions: int = 3  # assessment: 1-3 questions per pause


class AdzunaSalaryConvention(BaseModel):
    """An OBSERVED salary convention for one Adzuna country endpoint.

    Adzuna's API documentation does not state the period or currency of
    salary_min / salary_max. A convention is only added after checking Adzuna's
    own public job pages for postings returned by the API. It is configurable,
    recorded in every brief, and is NOT an official Adzuna guarantee.
    """

    period: Literal["annual", "monthly", "weekly", "daily", "hourly"]
    currency: str
    applies_to: Literal["employer_disclosed"] = "employer_disclosed"  # never predicted salaries
    period_evidence: str
    currency_evidence: str
    verified_on: str
    verified_posting_ids: list[str]
    coverage: str = ""  # how much of the available evidence could actually be checked
    evidence_file: str | None = None


DEFAULT_ADZUNA_CONVENTIONS: dict[str, AdzunaSalaryConvention] = {
    "in": AdzunaSalaryConvention(
        period="annual",
        currency="INR",
        period_evidence=("Explicitly observed on 4/4 adzuna.in job pages: two show 'INR per year', "
                         "two show 'lacs/annum'; all four ranges match the API salary_min/salary_max."),
        currency_evidence=("Explicitly stated ('INR') on 2/4 pages; inferred for the other 2 from "
                           "lakh-denominated displays ('lacs/annum') on the India endpoint."),
        verified_on="2026-12-12",
        verified_posting_ids=["5955041425", "5918133861", "1712428599", "2853927974"],
        coverage="4/4 employer-disclosed postings from one search checked.",
    ),
    "us": AdzunaSalaryConvention(
        period="annual",
        currency="USD",
        period_evidence=("Explicitly observed on 7/7 readable adzuna.com job pages of employer-disclosed postings "
                         "('$... per year'); all seven ranges match the API salary_min/salary_max."),
        currency_evidence=("Inferred, not stated: the pages show a '$' sign on Adzuna's US website; 'USD' is not "
                           "written on any of them."),
        verified_on="2026-12-12",
        verified_posting_ids=["5996272986", "5996272974", "5996272946", "5996272924",
                              "5984561747", "5975947797", "5994422570"],
        coverage=("7/8 employer-disclosed pages from one search were readable; 1 was unavailable "
                  "(HTTP 429 rate limit on adzuna.com)."),
        evidence_file="docs/evidence/us_salary_page_check_2026-12-12.json",
    ),
}


class Settings(BaseModel):
    adzuna_app_id: SecretStr | None = None
    adzuna_app_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    groq_model: str | None = None  # chosen after verifying Groq's model list
    default_country: str = "in"  # used only when the country stays unknown; recorded as an assumption
    confidence: ConfidenceThresholds = ConfidenceThresholds()
    search: SearchLimits = SearchLimits()
    clarify: ClarifyLimits = ClarifyLimits()
    salary: SalaryRules = SalaryRules()
    outlook: OutlookRules = OutlookRules()
    use_adzuna_salary_conventions: bool = True  # False -> every Adzuna salary period/currency stays unknown
    adzuna_salary_conventions: dict[str, AdzunaSalaryConvention] = Field(
        default_factory=lambda: dict(DEFAULT_ADZUNA_CONVENTIONS))


def _secret(name: str) -> SecretStr | None:
    value = os.getenv(name, "").strip()
    return SecretStr(value) if value else None


def load_settings(env_file: Path | None = None) -> Settings:
    """Load .env (if present) and build Settings. Existing env vars win."""
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    return Settings(
        adzuna_app_id=_secret("ADZUNA_APP_ID"),
        adzuna_app_key=_secret("ADZUNA_APP_KEY"),
        groq_api_key=_secret("GROQ_API_KEY"),
        groq_model=os.getenv("GROQ_MODEL", "").strip() or None,
    )


def credential_status(settings: Settings) -> dict[str, bool]:
    """Return {VAR_NAME: is_set} — never the values themselves."""
    return {
        "ADZUNA_APP_ID": settings.adzuna_app_id is not None,
        "ADZUNA_APP_KEY": settings.adzuna_app_key is not None,
        "GROQ_API_KEY": settings.groq_api_key is not None,
    }
