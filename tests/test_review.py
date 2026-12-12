"""Final-review checks for the offline analysis and brief (SYNTHETIC fixtures)."""

import json
import math

import pytest
from pydantic import ValidationError

from scout.analysis.dedupe import dedupe
from scout.analysis.market import analyse_market
from scout.analysis.salary import analyse_salaries
from scout.analysis.text import fmt_pct
from scout.brief_builder import BriefContext, build_brief
from scout.config import SalaryRules
from scout.evidence_check import EvidenceError, find_evidence_problems, verify_evidence
from scout.models.brief import MarketBrief
from scout.models.posting import Salary
from scout.report.markdown import render_markdown
from tests.synthetic_fixtures import AS_OF, disclosed, market_dataset, posting, predicted


def ctx(**kw):
    base = dict(request="Data Analyst, Bengaluru", role="Data Analyst", location="Bengaluru",
                data_origin="synthetic_fixture", data_source="synthetic fixtures", generated_at=AS_OF,
                postings_fetched=40)
    base.update(kw)
    return BriefContext(**base)


@pytest.fixture
def postings():
    return market_dataset()


@pytest.fixture
def brief(postings):
    return build_brief(analyse_market(postings, AS_OF), postings, ctx())


def mutate(brief, fn):
    d = json.loads(brief.model_dump_json())
    fn(d)
    return d


# 1. Confidence uses each insight's own supporting count ----------------------

def test_confidence_uses_own_support_not_total(brief):
    assert brief.run_notes.postings_analysed == 40  # plenty of postings overall...
    one = next(i for i in brief.insights if i.statement.startswith("One employer-disclosed salary is USD"))
    assert one.support_count == 1 and one.sample_size == 40
    assert one.confidence == "Low"  # ...but this claim rests on 1 posting
    for ins in brief.insights:
        expected = ("High" if ins.support_count >= 30 and ins.data_quality == "good"
                    else "Medium" if ins.support_count >= 10 else "Low")
        assert ins.confidence == expected, ins.id


# 2. Evidence must actually contain the claimed data ----------------------------

def test_insight_citing_postings_outside_its_statistic_is_rejected(brief):
    sql = next(i for i, ins in enumerate(brief.insights) if ins.derived_from == ["skill:SQL"])
    # swap one SQL posting for an analysed posting that is NOT in the SQL statistic (SYN-036 has no skills)
    def fn(d):
        d["insights"][sql]["supporting_posting_ids"][0] = "SYN-036"
    with pytest.raises(ValidationError, match="do not match its source statistics"):
        MarketBrief.model_validate(mutate(brief, fn))


def test_evidence_row_not_backing_its_claim_is_rejected(brief):
    def fn(d):
        d["evidence"][0]["supports"] = ["I6"]  # I6 = the single USD salary, not this posting
    with pytest.raises(ValidationError, match="not among the postings behind claim"):
        MarketBrief.model_validate(mutate(brief, fn))


def test_salary_band_must_be_the_disclosed_groups_middle_50(brief):
    def fn(d):
        d["recommendations"]["salary_band"]["high"] *= 1.5
    with pytest.raises(ValidationError, match="middle 50%"):
        MarketBrief.model_validate(mutate(brief, fn))


def test_evidence_check_opens_postings_and_finds_wrong_data(brief, postings):
    assert find_evidence_problems(brief, postings) == []
    # Tamper with the SOURCE data: SYN-002 no longer lists SQL, and SYN-001's salary becomes predicted.
    tampered = [p.model_copy(update={"skills_raw": ["Excel"]}) if p.id == "SYN-002" else
                p.model_copy(update={"salary": predicted(600_000)}) if p.id == "SYN-001" else p
                for p in postings]
    problems = find_evidence_problems(brief, tampered)
    assert any("SYN-002 cited for skill 'SQL'" in x for x in problems)
    assert any("SYN-001 listed as employer-disclosed" in x for x in problems)
    assert any("SYN-001 cited in salary group employer_disclosed/INR/annual" in x for x in problems)
    with pytest.raises(EvidenceError):
        verify_evidence(brief, tampered)


# 3. Salary disclosure percentage -------------------------------------------------

def test_disclosure_share_counts_disclosed_including_excluded_periods(postings):
    sa = analyse_market(postings, AS_OF).salary
    # 20 annual + 3 monthly + 2 unknown-period + 1 USD + 1 hourly = 27 disclosed; estimates don't count
    assert len(sa.disclosed_ids) == 27 and sa.disclosed_share == 0.675
    assert len(sa.predicted_ids) == 8 and len(sa.no_salary_ids) == 5
    assert len(sa.disclosed_ids) + len(sa.predicted_ids) + len(sa.no_salary_ids) == sa.total_postings


def test_disclosure_share_with_no_postings_is_zero():
    assert analyse_salaries([], SalaryRules()).disclosed_share == 0.0


@pytest.mark.parametrize("fraction,expected", [(0.675, "68%"), (0.665, "67%"), (0.125, "13%"),
                                               (0.0, "0%"), (1.0, "100%"), (2 / 3, "67%")])
def test_percentages_round_half_up(fraction, expected):
    assert fmt_pct(fraction) == expected


def test_disclosure_percentage_in_brief_text(brief):
    disc = next(i for i in brief.insights if i.derived_from == ["salary_disclosed"])
    assert disc.statement == "27 of 40 postings (68%) disclose an employer salary."


# 4. Salary validation -------------------------------------------------------------

@pytest.mark.parametrize("kwargs,msg", [
    (dict(min=0, max=10), "greater than 0"),
    (dict(min=10, max=0), "greater than 0"),
    (dict(min=-5, max=10), "greater than 0"),
    (dict(max=-1), "greater than 0"),
    (dict(min=20, max=10), "min 20.0 > max 10.0"),
    (dict(), "at least one of min/max"),
    (dict(min=None, max=None), "at least one of min/max"),
    (dict(min=math.inf, max=None), "finite number"),
    (dict(min=math.nan, max=10), "finite number"),
])
def test_salary_validation_rejects_bad_values(kwargs, msg):
    with pytest.raises(ValidationError, match=msg):
        Salary(currency="INR", period="annual", source="employer_disclosed", **kwargs)


def test_single_bound_salary_is_allowed():
    assert Salary(min=500, currency="INR", source="employer_disclosed").point_value == 500
    assert Salary(max=700, currency="INR", source="employer_disclosed").point_value == 700


# 5. Dedupe preserves useful fields ----------------------------------------------------

def test_same_id_merge_fills_empty_fields_from_duplicate():
    first = posting("1", company=None, salary=None, url=None, skills_raw=["SQL"])
    second = posting("1", company="Acme (Synthetic)", salary=disclosed(100, 200),
                     url="https://example.invalid/job/1", skills_raw=["SQL", "Python"])
    kept, rep = dedupe([first, second])
    assert len(kept) == 1
    k = kept[0]
    assert k.company == "Acme (Synthetic)" and k.salary == disclosed(100, 200)
    assert k.url == "https://example.invalid/job/1" and k.skills_raw == ["SQL", "Python"]
    assert sorted(rep.duplicates[0].filled_fields) == ["company", "salary", "skills_raw", "url"]
    assert rep.duplicates[0].conflicting_fields == []


def test_same_id_merge_never_overwrites_and_reports_conflicts():
    first = posting("1", salary=disclosed(100, 200))
    second = posting("1", salary=disclosed(300, 400), title="Senior Data Analyst")
    kept, rep = dedupe([first, second])
    assert kept[0].salary == disclosed(100, 200) and kept[0].title == "Data Analyst"
    assert sorted(rep.duplicates[0].conflicting_fields) == ["salary", "title"]


# 6. Monthly -> annual conversion keeps the original and happens once --------------

def test_monthly_conversion_keeps_original_and_is_not_applied_twice():
    ps = [posting("m", salary=disclosed(50_000, 50_000, period="monthly"))]
    first = analyse_salaries(ps, SalaryRules())
    second = analyse_salaries(ps, SalaryRules())  # re-running must not compound the conversion
    assert first == second
    g = first.groups[0]
    assert (g.period, g.median) == ("annual", 600_000)  # x12 once, not 7,200,000
    assert g.converted_from == ["monthly"] and g.converted_posting_ids == ["SYN-m"]
    assert ps[0].salary.period == "monthly" and ps[0].salary.min == 50_000  # source untouched


def test_brief_evidence_shows_original_monthly_figure(postings):
    stats = analyse_market(postings, AS_OF)
    group = next(g for g in stats.salary.groups if g.converted_posting_ids)
    assert group.converted_posting_ids == ["SYN-021", "SYN-022", "SYN-023"]
    original = next(p for p in postings if p.id == "SYN-021").salary
    assert (original.min, original.max, original.period) == (50_000, 60_000, "monthly")


# 7. Outlook thresholds documented; supply not measured -------------------------------

def test_report_states_supply_is_not_measured_and_shows_thresholds(brief):
    md = render_markdown(brief)
    outlook_section = md.split("## Hiring outlook")[1].split("## Key insights")[0]
    assert "candidate supply is not measured" in outlook_section.lower()
    assert "at least 300 matches" in outlook_section and "fewer than 50 reported" in outlook_section
    assert "not independently verified" in outlook_section
    assert any("candidate supply is not observed" in lim for lim in brief.run_notes.limitations)
