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
    derived_from: list[str] = Field(
        min_length=1,
        description="Statistics this insight is computed from, e.g. 'skill:SQL', "
                    "'salary_group:employer_disclosed/INR/annual'. Its posting ids must equal theirs.",
    )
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
    reason: str = Field(min_length=10, max_length=300)
    basis: str = Field(description="The rule or signals the label was derived from")
    confidence: Confidence
    reported_total: int | None = Field(None, description="Adzuna-reported matches (API figure, not verified)")
    volume: Literal["low", "medium", "high", "unknown"] = "unknown"
    employer_breadth: float = Field(0.0, ge=0, le=1, description="distinct employers / analysed postings")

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


class PlannedStep(BaseModel):
    title: str
    location: str = Field(description="'' = whole country")
    reason: str


class SearchPlanSummary(BaseModel):
    """The search plan as drafted BEFORE fetching; the search log shows which steps actually ran."""

    title_variants: list[str]
    locations: list[str] = Field(description="'' = whole country")
    max_days_old: int
    target_postings: int = Field(description="unique postings wanted before analysis starts (relevance is checked later)")
    steps: list[PlannedStep] = Field(description="step 1 first; each later step is used only if too few postings")


class PlanReviewNote(BaseModel):
    """What the user decided at the plan-approval pause."""

    decision: Literal["approved", "edited"]
    note: str
    title_before: str
    title_after: str
    location_before: str = Field(description="'' = whole country")
    location_after: str = Field(description="'' = whole country")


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
    dropped_too_old: int = 0
    chosen_by: str | None = None
    tool_args: dict | None = None
    cache_hit: bool = False
    captured_at: str | None = None
    api_calls: int = 0
    available_total: int | None = None
    guardrail_notes: list[str] = Field(default_factory=list)
    window_reference: str | None = None  # time the 30-day window counted back from
    window_note: str | None = None  # why that was not the capture time, if it was not


class NoResultsReport(BaseModel):
    """Returned instead of a MarketBrief when no usable postings were found."""

    data_origin: DataOrigin
    role: str
    location: str
    request: str
    generated_at: datetime
    message: str
    questions_and_answers: list[QA] = Field(default_factory=list)
    search_plan: SearchPlanSummary | None = None
    plan_reviews: list[PlanReviewNote] = Field(default_factory=list, description="empty when the plan was not reviewed")
    search_log: list[SearchAttempt] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class RelevanceExclusion(BaseModel):
    posting_id: str
    title: str
    reason: str


class RunNotes(BaseModel):
    request: str
    data_source: str
    attribution: str | None = Field(None, description="Required source credit, e.g. 'Jobs by Adzuna'")
    adzuna_reported_total: int | None = Field(
        None, description="Matches Adzuna REPORTED for the requested search; not counted or verified by this run")
    relevance_exclusions: list[RelevanceExclusion] = Field(default_factory=list)
    skill_extraction: dict | None = Field(None, description="Batch extraction summary: batches, statuses, failures, rejections")
    generated_at: datetime
    questions_and_answers: list[QA] = Field(default_factory=list)
    search_plan: SearchPlanSummary | None = None
    plan_reviews: list[PlanReviewNote] = Field(default_factory=list, description="empty when the plan was not reviewed")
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
        if {x.posting_id for x in self.relevance_exclusions} & set(self.analysed_posting_ids):
            raise ValueError("a posting cannot be both excluded as irrelevant and analysed")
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

    def resolve_ref(self, ref: str) -> list[str]:
        """Posting ids behind a statistic reference used in Insight.derived_from."""
        st = self.statistics
        kind, _, arg = ref.partition(":")
        if ref == "all_postings":
            return st.posting_ids
        if ref == "recent_30d":
            return st.demand.recent_30d_ids
        if ref == "salary_disclosed":
            return st.salary.disclosed_ids
        if kind == "employer":
            for e in st.demand.top_employers:
                if e.name == arg:
                    return e.posting_ids
        elif kind == "salary_group":
            for g in st.salary.groups:
                if f"{g.source}/{g.currency}/{g.period}" == arg:
                    return g.posting_ids
        elif kind == "skill":
            for sk in st.skills.skills:
                if sk.skill == arg:
                    return sk.posting_ids
        raise ValueError(f"unknown statistic reference {ref!r}")

    def claim_ids(self) -> dict[str, set[str]]:
        """Claim name (as used in EvidencePosting.supports) -> its supporting ids."""
        claims = {i.id: set(i.supporting_posting_ids) for i in self.insights}
        claims["title"] = set(self.recommendations.job_title.supporting_posting_ids)
        if self.recommendations.salary_band:
            claims["salary band"] = set(self.recommendations.salary_band.supporting_posting_ids)
        return claims

    def _check_relevance(self) -> None:
        """Each claim's ids must be exactly the ids of the statistic it comes from."""
        st = self.statistics
        for ins in self.insights:
            expected: set[str] = set()
            for ref in ins.derived_from:
                expected |= set(self.resolve_ref(ref))
            if set(ins.supporting_posting_ids) != expected:
                raise ValueError(f"insight {ins.id}: supporting ids do not match its source statistics {ins.derived_from}")

        band = self.recommendations.salary_band
        if band is not None:
            match = [g for g in st.salary.groups if g.source == "employer_disclosed"
                     and g.currency == band.currency and g.period == band.period]
            if not match or set(match[0].posting_ids) != set(band.supporting_posting_ids):
                raise ValueError("salary band ids must equal an employer-disclosed salary group with the same currency and period")
            if (band.low, band.high) != (match[0].p25, match[0].p75):
                raise ValueError("salary band must be the middle 50% (p25-p75) of its salary group")

        skill_stats = {sk.skill: sk for sk in st.skills.skills}
        for rec in self.recommendations.top_skills:
            sk = skill_stats.get(rec.skill)
            if sk is None or set(sk.posting_ids) != set(rec.supporting_posting_ids) or sk.share != rec.share:
                raise ValueError(f"skill recommendation {rec.skill!r} does not match its skill statistic")

        if set(self.hiring_outlook.supporting_posting_ids) != set(st.posting_ids):
            raise ValueError("hiring outlook must be based on all analysed postings")

        claims = self.claim_ids()
        for ev in self.evidence:
            for claim in ev.supports:
                if claim not in claims:
                    raise ValueError(f"evidence {ev.id} supports unknown claim {claim!r}")
                if ev.id not in claims[claim]:
                    raise ValueError(f"evidence {ev.id} is not among the postings behind claim {claim!r}")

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
        self._check_relevance()
        return self
