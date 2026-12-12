"""Statistics produced by the analysis modules.

Every statistic carries the ids of the postings it was computed from, and a
validator enforces that its count equals the number of ids. These models are
embedded unchanged in the market brief.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from scout.models.posting import SalaryPeriod, SalarySource


def _check_count(count: int, ids: list[str], label: str) -> None:
    if len(ids) != len(set(ids)):
        raise ValueError(f"{label}: duplicate posting ids")
    if count != len(ids):
        raise ValueError(f"{label}: count {count} != {len(ids)} posting ids")


# --- de-duplication -------------------------------------------------------

class DuplicateRecord(BaseModel):
    duplicate_id: str
    kept_id: str
    reason: Literal["same_id", "same_content"]
    filled_fields: list[str] = Field(default_factory=list, description="Empty fields filled from the duplicate")
    conflicting_fields: list[str] = Field(default_factory=list, description="Differing values; first copy kept")


class DedupeReport(BaseModel):
    input_count: int
    kept_count: int
    duplicates: list[DuplicateRecord] = Field(default_factory=list)


# --- demand -----------------------------------------------------------------

class EmployerStat(BaseModel):
    name: str
    n_postings: int
    posting_ids: list[str]

    @model_validator(mode="after")
    def _consistent(self) -> "EmployerStat":
        _check_count(self.n_postings, self.posting_ids, f"employer {self.name}")
        return self


class DemandAnalysis(BaseModel):
    total_postings: int
    distinct_employers: int
    top_employers: list[EmployerStat]
    unknown_employer_ids: list[str]
    as_of: datetime
    newest: datetime | None
    oldest: datetime | None
    recent_7d_ids: list[str]
    recent_30d_ids: list[str]
    undated_ids: list[str]


# --- compensation -----------------------------------------------------------

class SalaryGroupStat(BaseModel):
    """Statistics for ONE source x currency x period group. Groups are never mixed."""

    source: SalarySource
    currency: str
    period: SalaryPeriod
    n_postings: int
    median: float
    p25: float
    p75: float
    min: float
    max: float
    posting_ids: list[str]
    converted_from: list[str] = Field(
        default_factory=list, description="Original periods converted into this group, e.g. ['monthly']"
    )
    converted_posting_ids: list[str] = Field(
        default_factory=list, description="Postings whose pay was converted; their original Salary is unchanged"
    )

    @model_validator(mode="after")
    def _consistent(self) -> "SalaryGroupStat":
        _check_count(self.n_postings, self.posting_ids, f"salary group {self.source}/{self.currency}/{self.period}")
        if not set(self.converted_posting_ids) <= set(self.posting_ids):
            raise ValueError("converted_posting_ids must be a subset of posting_ids")
        if bool(self.converted_posting_ids) != bool(self.converted_from):
            raise ValueError("converted_from and converted_posting_ids must both be set or both empty")
        if not (self.min <= self.p25 <= self.median <= self.p75 <= self.max):
            raise ValueError("salary group quantiles out of order")
        return self

    @property
    def relative_iqr(self) -> float:
        return (self.p75 - self.p25) / self.median if self.median else 0.0


class SalaryExclusion(BaseModel):
    posting_id: str
    reason: Literal["unknown_period", "unknown_currency"]
    detail: str


class SalaryAnalysis(BaseModel):
    total_postings: int
    disclosed_ids: list[str]  # employer-disclosed salary present
    predicted_ids: list[str]  # only a jobs-API estimate present
    no_salary_ids: list[str]
    disclosed_share: float
    predicted_share: float
    groups: list[SalaryGroupStat]  # sorted: disclosed first, then by n desc
    excluded: list[SalaryExclusion]
    conversion_rules: list[str]  # human-readable rules that were available


# --- skills -----------------------------------------------------------------

class SkillMention(BaseModel):
    posting_id: str
    raw: str
    normalized: str


class SkillStat(BaseModel):
    skill: str
    n_postings: int
    share: float = Field(description="n_postings / postings that had any skills extracted")
    posting_ids: list[str]
    variants: list[str] = Field(description="Raw spellings that were merged into this skill")

    @model_validator(mode="after")
    def _consistent(self) -> "SkillStat":
        _check_count(self.n_postings, self.posting_ids, f"skill {self.skill}")
        return self


class SkillAnalysis(BaseModel):
    postings_with_skills: int
    postings_without_skills_ids: list[str]
    skills: list[SkillStat]  # sorted by n_postings desc
    mentions: list[SkillMention]  # every raw mention -> normalized, for traceability


# --- everything together ----------------------------------------------------

class MarketStatistics(BaseModel):
    posting_ids: list[str] = Field(description="The unique postings that were analysed")
    dedupe: DedupeReport
    demand: DemandAnalysis
    salary: SalaryAnalysis
    skills: SkillAnalysis
