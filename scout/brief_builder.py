"""Build a validated MarketBrief from MarketStatistics.

Every number in the brief is copied from the statistics computed in Python.
Text uses fixed templates here; when an LLM is later used to polish wording,
it will receive these numbers and may not introduce new ones.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from scout.analysis.confidence import DataQuality, confidence_for
from scout.analysis.outlook import decide_outlook, describe_rule
from scout.analysis.salary import primary_disclosed_group
from scout.analysis.text import clean, fmt_pct, pl
from scout.config import Settings
from scout.evidence_check import verify_evidence
from scout.models.brief import (
    QA,
    EvidencePosting,
    HiringOutlook,
    Insight,
    MarketBrief,
    PlanReviewNote,
    Recommendations,
    RelevanceExclusion,
    RunNotes,
    SalaryBand,
    SearchAttempt,
    SearchPlanSummary,
    SkillRecommendation,
    TitleRecommendation,
)
from scout.models.posting import JobPosting
from scout.models.stats import MarketStatistics, SalaryGroupStat

PERIOD_WORD = {"annual": "per year", "monthly": "per month", "weekly": "per week",
               "daily": "per day", "hourly": "per hour"}
MAX_EVIDENCE = 12
EXAMPLES_PER_CLAIM = 3


@dataclass
class BriefContext:
    request: str
    role: str
    location: str
    data_origin: str  # "live" | "synthetic_fixture"
    data_source: str
    generated_at: datetime
    postings_fetched: int
    questions_and_answers: list[dict] = field(default_factory=list)
    search_log: list[dict] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    extra_limitations: list[str] = field(default_factory=list)  # e.g. search widened, cache used
    reported_total: int | None = None  # Adzuna's reported match count for the requested search
    relevance_exclusions: list[dict] = field(default_factory=list)  # {posting_id, title, reason}
    attribution: str | None = None
    skill_extraction: dict | None = None  # batch summary from extract_skills
    skill_quality_notes: list[str] = field(default_factory=list)  # e.g. failed batches -> limited quality
    recency_from_capture: bool = True  # False when recency had to be measured from the run time instead
    search_plan: dict | None = None  # SearchPlanSummary fields, as drafted before fetching
    plan_reviews: list[dict] = field(default_factory=list)  # the user's decisions at the plan pause


def money(v: float) -> str:
    return f"{v:,.0f}"


def pct(part: int, whole: int) -> str:
    return fmt_pct(part / whole) if whole else "n/a"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def join_and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def salary_text(p: JobPosting) -> str | None:
    s = p.salary
    if s is None:
        return None
    rng = " - ".join(money(v) for v in (s.min, s.max) if v is not None)
    label = "employer-disclosed" if s.source == "employer_disclosed" else "estimate (not employer-disclosed)"
    return f"{s.currency or '?'} {rng} {PERIOD_WORD.get(s.period, '(period unknown)')}, {label}"


class _Builder:
    def __init__(self, stats: MarketStatistics, postings: list[JobPosting], ctx: BriefContext, settings: Settings):
        self.s, self.ctx, self.cfg = stats, ctx, settings
        self.by_id = {p.id: p for p in postings if p.id in set(stats.posting_ids)}
        self.n = len(stats.posting_ids)
        self.insights: list[Insight] = []
        self.limitations: list[str] = []
        self.claims: dict[str, list[str]] = defaultdict(list)  # claim id -> example posting ids

    # -- helpers --------------------------------------------------------------
    def _add(self, dimension, kind, statement, ids, sample, refs, quality: DataQuality = "good", notes=()):
        iid = f"I{len(self.insights) + 1}"
        self.insights.append(Insight(
            id=iid, dimension=dimension, kind=kind, statement=statement, derived_from=list(refs),
            supporting_posting_ids=list(ids), support_count=len(ids), sample_size=sample,
            data_quality=quality, quality_notes=list(notes),
            confidence=confidence_for(len(ids), quality, self.cfg.confidence),
        ))
        self.claims[iid] = list(ids)[:EXAMPLES_PER_CLAIM]

    def _salary_quality(self, g: SalaryGroupStat) -> tuple[DataQuality, list[str]]:
        notes = []
        if g.source == "predicted":
            notes.append("Jobs-API salary estimate, not stated by the employer.")
        if g.n_postings >= 2 and g.relative_iqr > self.cfg.confidence.max_relative_iqr:
            notes.append(f"Mixed evidence: middle 50% spans {fmt_pct(g.relative_iqr)} of the median.")
        return ("limited" if notes else "good"), notes

    # -- insights ---------------------------------------------------------------
    def demand_insights(self):
        d = self.s.demand
        self._add("demand", "calculated",
                  f"This run analysed {pl(self.n, 'unique posting')} for {self.ctx.role} in {self.ctx.location}, "
                  f"from {pl(d.distinct_employers, 'distinct employer')}.",
                  self.s.posting_ids, self.n, ["all_postings"])
        dated = self.n - len(d.undated_ids)
        if d.recent_30d_ids:
            self._add("demand", "calculated",
                      f"{len(d.recent_30d_ids)} of {pl(dated, 'dated posting')} ({pct(len(d.recent_30d_ids), dated)}) "
                      f"{'was' if len(d.recent_30d_ids) == 1 else 'were'} posted in the 30 days before "
                      f"{'the data was captured' if self.ctx.recency_from_capture else 'this run'} ({d.as_of:%d %b %Y}).",
                      d.recent_30d_ids, dated, ["recent_30d"])
        if d.top_employers:
            cutoff = d.top_employers[min(2, len(d.top_employers) - 1)].n_postings
            top = [e for e in d.top_employers if e.n_postings >= cutoff]  # top 3, plus anyone tied with #3
            ids = [i for e in top for i in e.posting_ids]
            names = join_and([f"{e.name} ({e.n_postings})" for e in top])
            unknown_share = len(d.unknown_employer_ids) / self.n if self.n else 0
            notes = ([f"{pl(len(d.unknown_employer_ids), 'posting')} ({fmt_pct(unknown_share)}) without an employer name."]
                     if unknown_share > 0.3 else [])
            self._add("demand", "observed", f"Top hiring employers by posting count: {names}.",
                      ids, self.n, [f"employer:{e.name}" for e in top], "limited" if notes else "good", notes)

    def compensation_insights(self):
        sa = self.s.salary
        if sa.disclosed_ids:
            self._add("compensation", "calculated",
                      f"{len(sa.disclosed_ids)} of {pl(self.n, 'posting')} ({pct(len(sa.disclosed_ids), self.n)}) "
                      f"{'discloses' if len(sa.disclosed_ids) == 1 else 'disclose'} an employer salary.",
                      sa.disclosed_ids, self.n, ["salary_disclosed"])
        for g in sa.groups:
            quality, notes = self._salary_quality(g)
            who = "employer-disclosed" if g.source == "employer_disclosed" else "jobs-API estimated (not employer-disclosed)"
            conv = f" (includes {', '.join(g.converted_from)} pay converted x12)" if g.converted_from else ""
            per = PERIOD_WORD[g.period]
            if g.n_postings == 1:
                text = f"One {who} salary is {g.currency} {money(g.median)} {per}{conv}."
            elif g.n_postings < 4:  # quartiles of 2-3 values are not meaningful
                text = (f"Median {who} pay is {g.currency} {money(g.median)} {per}, range "
                        f"{g.currency} {money(g.min)} - {money(g.max)}, from {pl(g.n_postings, 'posting')}{conv}.")
            else:
                text = (f"Median {who} pay is {g.currency} {money(g.median)} {per}, middle 50% "
                        f"{g.currency} {money(g.p25)} - {money(g.p75)}, from {pl(g.n_postings, 'posting')}{conv}.")
            self._add("compensation", "calculated", text, g.posting_ids, self.n,
                      [f"salary_group:{g.source}/{g.currency}/{g.period}"], quality, notes)

    def skill_insights(self, top_n: int = 3):
        sk = self.s.skills
        if not sk.skills:
            return
        coverage = sk.postings_with_skills / self.n if self.n else 0
        notes = ([f"Skills were found in only {sk.postings_with_skills} of {pl(self.n, 'posting')} ({fmt_pct(coverage)})."]
                 if coverage < self.cfg.confidence.min_skill_coverage else [])
        notes += list(self.ctx.skill_quality_notes)
        for st in sk.skills[:top_n]:
            self._add("skills", "calculated",
                      f"{st.skill} is requested in {st.n_postings} of {pl(sk.postings_with_skills, 'posting')} "
                      f"with extracted skills ({fmt_pct(st.share)}).",
                      st.posting_ids, sk.postings_with_skills, [f"skill:{st.skill}"],
                      "limited" if notes else "good", notes)

    # -- recommendations ----------------------------------------------------------
    def recommendations(self) -> Recommendations:
        titles: dict[str, list[str]] = defaultdict(list)
        display: dict[str, str] = {}
        for pid in self.s.posting_ids:
            key = clean(self.by_id[pid].title)
            titles[key].append(pid)
            display.setdefault(key, self.by_id[pid].title.strip())
        key, ids = max(titles.items(), key=lambda kv: (len(kv[1]), -list(titles).index(kv[0])))
        title = TitleRecommendation(
            title=display[key], supporting_posting_ids=ids, support_count=len(ids),
            rationale=f"Most common title: {len(ids)} of {pl(self.n, 'posting')} {'uses' if len(ids) == 1 else 'use'} it.")
        self.claims["title"] = ids[:EXAMPLES_PER_CLAIM]

        band, reason = None, None
        g = primary_disclosed_group(self.s.salary)
        unverified = [x for x in self.s.salary.excluded if x.posting_id in set(self.s.salary.disclosed_ids)]
        if g is None and unverified:
            reason = (f"{pl(len(self.s.salary.disclosed_ids), 'posting')} disclose an employer salary, but the "
                      "currency and pay period of these figures are not verified for this country, so they are "
                      "kept out of the statistics.")
        elif g is None:
            reason = "No posting disclosed an employer salary with a known currency and period."
        elif g.n_postings < self.cfg.salary.min_band_sample:
            reason = (f"Only {pl(g.n_postings, 'employer-disclosed salary', 'employer-disclosed salaries')} with a known period; "
                      f"at least {self.cfg.salary.min_band_sample} are needed for a band.")
        else:
            quality, _ = self._salary_quality(g)
            kind = f"employer-disclosed {g.currency}"
            band = SalaryBand(
                currency=g.currency, period=g.period, low=g.p25, high=g.p75,
                basis=f"Middle 50% of {pl(g.n_postings, kind + ' salary', kind + ' salaries')} ({PERIOD_WORD[g.period]}).",
                supporting_posting_ids=g.posting_ids, support_count=g.n_postings,
                confidence=confidence_for(g.n_postings, quality, self.cfg.confidence))
            self.claims["salary band"] = g.posting_ids[:EXAMPLES_PER_CLAIM]

        skills = [SkillRecommendation(skill=st.skill, share=st.share,
                                      supporting_posting_ids=st.posting_ids, support_count=st.n_postings)
                  for st in self.s.skills.skills[:5]]
        return Recommendations(job_title=title, salary_band=band,
                               salary_band_unavailable_reason=reason, top_skills=skills)

    def outlook(self) -> HiringOutlook:
        d = self.s.demand
        dec = decide_outlook(self.ctx.reported_total, self.n, d.distinct_employers, self.cfg.outlook)
        reported = (f"Adzuna reports {pl(dec.reported_total, 'matching posting')} ({dec.volume} volume)"
                    if dec.reported_total is not None else "Adzuna's total match count was unavailable")
        why = (f"{reported}; the {pl(self.n, 'analysed posting')} come from "
               f"{pl(dec.employers, 'distinct employer')} ({fmt_pct(dec.breadth)} distinct).")
        return HiringOutlook(label=dec.label, reason=why, basis=describe_rule(self.cfg.outlook),
                             supporting_posting_ids=list(self.s.posting_ids), support_count=self.n,
                             confidence=confidence_for(self.n, "limited", self.cfg.confidence),
                             reported_total=dec.reported_total, volume=dec.volume, employer_breadth=dec.breadth)

    # -- notes ----------------------------------------------------------------------
    def build_limitations(self, rec: Recommendations):
        sa, sk, d = self.s.salary, self.s.skills, self.s.demand
        self.limitations.append("Postings show employer demand only; candidate supply is not observed, "
                                "so the hiring outlook is a demand-side heuristic.")
        if self.n < self.cfg.confidence.medium_min_support:
            self.limitations.append(f"Only {pl(self.n, 'posting')} {'was' if self.n == 1 else 'were'} analysed; "
                                    "all findings are directional.")
        disclosed_groups = [g for g in sa.groups if g.source == "employer_disclosed"]
        usable = sum(g.n_postings for g in disclosed_groups)
        self.limitations.append(
            f"{pct(len(sa.disclosed_ids), self.n)} of postings disclose an employer salary; "
            f"{pl(usable, 'posting')} had a known currency and period"
            + (f", in {len(disclosed_groups)} separate currency/period groups that are never combined."
               if len(disclosed_groups) > 1 else "."))
        if sa.predicted_ids:
            self.limitations.append(f"{pl(len(sa.predicted_ids), 'posting')} carry only a jobs-API salary estimate; "
                                    "these are reported separately and never used for the salary band.")
        for reason in ("unknown_period", "unknown_currency"):
            ids = [x.posting_id for x in sa.excluded if x.reason == reason]
            if ids:
                self.limitations.append(f"{pl(len(ids), 'salary', 'salaries')} excluded from statistics: {reason.replace('_', ' ')}.")
        currencies = sorted({g.currency for g in sa.groups})
        if len(currencies) > 1:
            self.limitations.append(f"Pay was advertised in several currencies ({', '.join(currencies)}); "
                                    "they are reported separately and not converted.")
        periods = sorted({g.period for g in sa.groups if g.period != "annual"})
        if periods:
            self.limitations.append(f"Pay quoted {', '.join(PERIOD_WORD[p] for p in periods)} is reported "
                                    "separately; it is not converted to annual.")
        if sk.postings_without_skills_ids:
            self.limitations.append(f"No skills were found in {pl(len(sk.postings_without_skills_ids), 'posting')}.")
        if d.undated_ids:
            self.limitations.append(f"{plural(len(d.undated_ids), 'posting')} without a posting date.")

    def summary(self, rec: Recommendations) -> str:
        sk = self.s.skills
        sample = (f"this run analysed {pl(self.n, 'unique posting')} from "
                  f"{pl(self.s.demand.distinct_employers, 'distinct employer')}")
        if self.ctx.reported_total is not None:
            parts = [f"Adzuna reports {pl(self.ctx.reported_total, 'matching posting')} for {self.ctx.role} in "
                     f"{self.ctx.location} from the last 30 days; {sample}."]
        else:
            parts = [f"For {self.ctx.role} in {self.ctx.location}, {sample}."]
        if rec.salary_band:
            b = rec.salary_band
            parts.append(f"Employer-disclosed pay from {pl(b.support_count, 'posting')} puts the middle 50% at "
                         f"{b.currency} {money(b.low)} - {money(b.high)} {PERIOD_WORD[b.period]}.")
        elif primary_disclosed_group(self.s.salary) is None and self.s.salary.excluded:
            parts.append("Salary figures are present, but their currency and pay period are not verified for this "
                         "country, so no pay statistics are given.")
        else:
            parts.append("Too few postings disclosed an employer salary with a known period to recommend a pay band.")
        if sk.skills:
            top = sk.skills[:3]
            k = sk.postings_with_skills
            coverage = k / self.n if self.n else 0
            if coverage < self.cfg.confidence.min_skill_coverage:
                # Low coverage: give counts with their base so a share is never read as a market-wide figure.
                parts.append(f"Only {k} of {pl(self.n, 'posting')} ({fmt_pct(coverage)}) name a specific skill in "
                             f"their snippet; among them, the most requested are "
                             + join_and([f"{s.skill} ({s.n_postings})" for s in top]) + ".")
            else:
                parts.append(f"Among the {pl(k, 'posting')} that name a specific skill, the most requested are "
                             + join_and([f"{s.skill} ({fmt_pct(s.share)})" for s in top]) + ".")
        return " ".join(parts)

    def evidence(self) -> list[EvidencePosting]:
        supports: dict[str, list[str]] = defaultdict(list)
        for claim, ids in self.claims.items():
            for pid in ids:
                supports[pid].append(claim)
        out = []
        for pid, claims in list(supports.items())[:MAX_EVIDENCE]:
            p = self.by_id[pid]
            out.append(EvidencePosting(id=p.id, title=p.title, company=p.company, location=p.location,
                                       created=p.created, url=p.url, salary_text=salary_text(p), supports=claims))
        return out


def build_brief(stats: MarketStatistics, postings: list[JobPosting], ctx: BriefContext,
                settings: Settings | None = None) -> MarketBrief:
    settings = settings or Settings()
    b = _Builder(stats, postings, ctx, settings)
    b.demand_insights()
    b.compensation_insights()
    b.skill_insights()
    rec = b.recommendations()
    outlook = b.outlook()
    b.build_limitations(rec)

    run_notes = RunNotes(
        request=ctx.request, data_source=ctx.data_source, generated_at=ctx.generated_at,
        attribution=ctx.attribution, adzuna_reported_total=ctx.reported_total,
        relevance_exclusions=[RelevanceExclusion(**x) for x in ctx.relevance_exclusions],
        skill_extraction=ctx.skill_extraction,
        questions_and_answers=[QA(**qa) for qa in ctx.questions_and_answers],
        search_plan=SearchPlanSummary(**ctx.search_plan) if ctx.search_plan else None,
        plan_reviews=[PlanReviewNote(**r) for r in ctx.plan_reviews],
        search_log=[SearchAttempt(**e) for e in ctx.search_log],
        postings_fetched=ctx.postings_fetched,
        duplicates_removed=len(stats.dedupe.duplicates),
        postings_analysed=len(stats.posting_ids),
        analysed_posting_ids=list(stats.posting_ids),
        assumptions=list(ctx.assumptions), limitations=list(ctx.extra_limitations) + b.limitations,
        confidence_rules=settings.confidence,
    )
    brief = MarketBrief(
        data_origin=ctx.data_origin, role=ctx.role, location=ctx.location,
        summary=b.summary(rec), hiring_outlook=outlook, insights=b.insights,
        recommendations=rec, statistics=stats, evidence=b.evidence(), run_notes=run_notes,
    )
    verify_evidence(brief, postings)  # every cited posting must contain the cited data
    return brief
