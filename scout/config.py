"""Configuration: credentials from the environment plus tunable agent limits.

Credentials are held as pydantic ``SecretStr`` so that printing or logging a
Settings object shows ``**********`` instead of the key. Use
``credential_status()`` to report which keys are present without exposing them.
"""

from __future__ import annotations

import os
from pathlib import Path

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
    """Demand-side heuristic: postings show employer demand, not candidate supply."""

    competitive_min_employers: int = 10
    hard_min_employers: int = 30
    hard_min_recent_share: float = 0.6  # share of dated postings from the last 30 days


class SearchLimits(BaseModel):
    """Limits for the fetch / broaden loop and batched analysis."""

    max_broaden_retries: int = 2  # assessment: broaden at most twice
    min_relevant_postings: int = 20  # below this, the search counts as insufficient
    max_postings: int = 300  # hard cap on postings fetched per run
    analysis_batch_size: int = 50  # postings per LLM extraction batch
    request_timeout_s: float = 15.0


class ClarifyLimits(BaseModel):
    """Limits for the human-in-the-loop clarification loop."""

    max_rounds: int = 2  # pause at most twice; then proceed with stated assumptions
    max_questions: int = 3  # assessment: 1-3 questions per pause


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
