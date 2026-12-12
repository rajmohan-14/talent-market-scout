"""Normalized job posting: the only shape the analysis code ever sees.

It is independent of any jobs API. An API-specific mapper (e.g. for Adzuna) is
responsible for converting raw responses into JobPosting and for filling
salary period/source ONLY from explicit data in the response or documentation.

Required fields:  id, source, title
Optional fields:  everything else (None / empty when the source does not provide it)
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SalaryPeriod = Literal["annual", "monthly", "weekly", "daily", "hourly", "unknown"]
SalarySource = Literal["employer_disclosed", "predicted"]


class Salary(BaseModel):
    """Advertised pay for one posting, exactly as the source states it."""

    model_config = ConfigDict(frozen=True)

    min: float | None = Field(None, gt=0, allow_inf_nan=False)
    max: float | None = Field(None, gt=0, allow_inf_nan=False)
    currency: str | None = Field(None, description="ISO 4217 code; None = unknown")
    period: SalaryPeriod = Field(
        "unknown", description="Set only from explicit data; never inferred from magnitude"
    )
    source: SalarySource = Field(
        description="employer_disclosed = stated in the ad; predicted = estimated by the jobs API"
    )
    raw_text: str | None = Field(None, description="Original representation, for traceability")
    basis: str | None = Field(None, description="Why period/currency were set (or left unknown)")

    @field_validator("currency")
    @classmethod
    def _iso_currency(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip().upper()
        if len(v) != 3 or not v.isalpha():
            raise ValueError(f"currency must be a 3-letter ISO 4217 code, got {v!r}")
        return v

    @model_validator(mode="after")
    def _range_is_valid(self) -> "Salary":
        if self.min is None and self.max is None:
            raise ValueError("salary needs at least one of min/max")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"salary min {self.min} > max {self.max}")
        return self

    @property
    def point_value(self) -> float:
        """One number per posting: midpoint of the range, or the single bound given."""
        if self.min is not None and self.max is not None:
            return (self.min + self.max) / 2
        return self.min if self.min is not None else self.max  # type: ignore[return-value]


class JobPosting(BaseModel):
    model_config = ConfigDict(frozen=True)

    # --- required ---
    id: str = Field(min_length=1, description="Stable id from the source; used as evidence key")
    source: str = Field(min_length=1, description="Where the posting came from, e.g. 'adzuna'")
    title: str = Field(min_length=1)

    # --- optional ---
    company: str | None = None
    location: str | None = None
    country: str | None = Field(None, description="ISO country code, e.g. 'in', 'us'")
    created: datetime | None = None
    url: str | None = None
    description: str | None = Field(None, description="May be a truncated snippet")
    contract_time: str | None = None  # e.g. full_time / part_time, as given by the source
    contract_type: str | None = None  # e.g. permanent / contract, as given by the source
    salary: Salary | None = None
    skills_raw: list[str] = Field(
        default_factory=list, description="Skills as extracted from this posting, un-normalized"
    )
    raw: dict[str, Any] = Field(
        default_factory=dict, description="Original source fields (tracking data removed), for traceability"
    )
