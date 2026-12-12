"""The market brief: a Pydantic model, validated before it can be rendered.

Traceability guarantees (enforced by MarketBrief's validator):
* Every posting id referenced anywhere (insights, recommendations, outlook,
  statistics, evidence) must be one of run_notes.analysed_posting_ids.
* Every count equals the number of ids behind it.
* Every confidence label matches the rule in run_notes.confidence_rules.
* Exactly one hiring outlook, from a fixed set of three labels.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from scout.analysis.confidence import Confidence, DataQuality, confidence_for
from scout.config import ConfidenceThresholds
from scout.models.posting import SalaryPeriod
from scout.models.stats import MarketStatistics

OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
DataOrigin = Literal["live", "synthetic_fixture"]


class _Evidence(BaseModel):
    """Mixin: a claim backed by a list of posting ids."""

    supporting_posting_ids: list[str] = Field(min_length=1)
    support_count: int = Field(ge=1)

    @model_validator(mode="after")
    def _count_matches_ids(self):
        ids = self.supporting_posting_ids
        if len(ids) != len(set(ids)):
            raise ValueError("supporting_posting_ids contains duplicates")
        if self.support_count != len(ids):
            raise ValueError(f"support_count {self.support_count} != {len(ids)} supporting ids")
        return self


class Insight(_Evidence):
    id: str
    dimension: Literal["demand", "compensation", "skills"]
    kind: Literal["observed", "calculated"] = Field(
        description="observed = read directly off postings (e.g. employer names); calculated = a statistic"
    )
    statement: str = Field(min_length=10)
    sample_size: int = Field(ge=1, description="Size of the relevant sample the insight is drawn from")
    data_quality: DataQuality
    quality_notes: list[str] = Field(default_factory=list)
    confidence: Confidence

    @model_validator(mode="after")
    def _support_within_sample(self) -> "Insight":
        if self.support_count > self.sample_size:
            raise ValueError(f"insight {self.id}: support {self.support_count} > sample {self.sample_size}")
        if self.data_quality == "limited" and not self.quality_notes:
            raise ValueError(f"insight {self.id}: limited data quality needs a quality note")
        return self


class TitleRecommendation(_Evidence):
    title: str
    rationale: str


class SalaryBand(_Evidence):
    source: Literal["employer_disclosed"] = "employer_disclosed"  # predicted pay is never a band
    currency: str
    period: SalaryPeriod
    low: float = Field(gt=0)
    high: float = Field(gt=0)
    basis: str
    confidence: Confidence

    @model_validator(mode="after")
    def _ordered(self) -> "SalaryBand":
        if self.period == "unknown":
            raise ValueError("salary band cannot have an unknown period")
        if self.low > self.high:
            raise ValueError("salary band low > high")
        return self


class SkillRecommendation(_Evidence):
    skill: str
    share: float = Field(ge=0, le=1)


class Recommendations(BaseModel):
    job_title: TitleRecommendation
    salary_band: SalaryBand | None
    salary_band_unavailable_reason: str | None = None
    top_skills: list[SkillRecommendation]

    @model_validator(mode="after")
    def _band_or_reason(self) -> "Recommendations":
        if (self.salary_band is None) == (self.salary_band_unavailable_reason is None):
            raise ValueError("give exactly one of salary_band or salary_band_unavailable_reason")
        return self


class HiringOutlook(_Evidence):
    label: OutlookLabel
    reason: str = Field(min_length=10, max_length=240)
    basis: str = Field(description="The rule or signals the label was derived from")
    confidence: Confidence

    @field_validator("reason")
    @classmethod
    def _one_line(cls, v: str) -> str:
        if "\n" in v:
            raise ValueError("hiring outlook reason must be one line")
        return v


class QA(BaseModel):
    round: int
    question: str
    answer: str


class SearchAttempt(BaseModel):
    attempt: int
    strategy: str
    titles: list[str]
    location: str
    max_days_old: int
    fetched: int
    duplicates_removed: int
    new_unique: int
    total_unique: int
    errors: list[str] = Field(default_factory=list)


class RunNotes(BaseModel):
    request: str
    data_source: str
    generated_at: datetime
    questions_and_answers: list[QA] = Field(default_factory=list)
    search_log: list[SearchAttempt] = Field(default_factory=list)
    postings_fetched: int
    duplicates_removed: int
    postings_analysed: int
    analysed_posting_ids: list[str]
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    confidence_rules: ConfidenceThresholds

    @model_validator(mode="after")
    def _consistent(self) -> "RunNotes":
        if len(self.analysed_posting_ids) != len(set(self.analysed_posting_ids)):
            raise ValueError("analysed_posting_ids contains duplicates")
        if self.postings_analysed != len(self.analysed_posting_ids):
            raise ValueError("postings_analysed != number of analysed_posting_ids")
        return self


class EvidencePosting(BaseModel):
    """A representative posting the reader can open to check a claim."""

    id: str
    title: str
    company: str | None
    location: str | None
    created: datetime | None
    url: str | None
    salary_text: str | None
    supports: list[str] = Field(description="Insight / recommendation ids this posting backs")


_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")


class MarketBrief(BaseModel):
    data_origin: DataOrigin
    role: str
    location: str
    summary: str
    hiring_outlook: HiringOutlook
    insights: list[Insight] = Field(min_length=1)
    recommendations: Recommendations
    statistics: MarketStatistics
    evidence: list[EvidencePosting]
    run_notes: RunNotes

    @field_validator("summary")
    @classmethod
    def _two_or_three_sentences(cls, v: str) -> str:
        n = len(_SENTENCE_END.findall(v.strip()))
        if not 2 <= n <= 3:
            raise ValueError(f"summary must be 2-3 sentences, got {n}")
        return v

    def referenced_posting_ids(self) -> dict[str, list[str]]:
        """Every posting id referenced in the brief, grouped by where it appears."""
        refs: dict[str, list[str]] = {}
        for ins in self.insights:
            refs[f"insight {ins.id}"] = ins.supporting_posting_ids
        rec = self.recommendations
        refs["recommended title"] = rec.job_title.supporting_posting_ids
        if rec.salary_band:
            refs["salary band"] = rec.salary_band.supporting_posting_ids
        for s in rec.top_skills:
            refs[f"skill {s.skill}"] = s.supporting_posting_ids
        refs["hiring outlook"] = self.hiring_outlook.supporting_posting_ids
        st = self.statistics
        refs["statistics.posting_ids"] = st.posting_ids
        for e in st.demand.top_employers:
            refs[f"employer {e.name}"] = e.posting_ids
        for g in st.salary.groups:
            refs[f"salary group {g.source}/{g.currency}/{g.period}"] = g.posting_ids
        for s in st.skills.skills:
            refs[f"skill stat {s.skill}"] = s.posting_ids
        refs["evidence"] = [e.id for e in self.evidence]
        return refs

    @model_validator(mode="after")
    def _traceable(self) -> "MarketBrief":
        known = set(self.run_notes.analysed_posting_ids)
        if set(self.statistics.posting_ids) != known:
            raise ValueError("statistics.posting_ids must equal run_notes.analysed_posting_ids")
        for where, ids in self.referenced_posting_ids().items():
            unknown = sorted(set(ids) - known)
            if unknown:
                raise ValueError(f"{where} cites posting ids that were not analysed: {unknown}")

        rules = self.run_notes.confidence_rules
        ids_seen = set()
        for ins in self.insights:
            if ins.id in ids_seen:
                raise ValueError(f"duplicate insight id {ins.id}")
            ids_seen.add(ins.id)
            expected = confidence_for(ins.support_count, ins.data_quality, rules)
            if ins.confidence != expected:
                raise ValueError(
                    f"insight {ins.id}: confidence {ins.confidence} breaks the rules "
                    f"(support {ins.support_count}, quality {ins.data_quality} -> {expected})"
                )
        return self
