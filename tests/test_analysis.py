"""Unit tests for the normalized schema and the analysis modules (SYNTHETIC fixtures)."""

import pytest
from pydantic import ValidationError

from scout.analysis.dedupe import dedupe
from scout.analysis.demand import analyse_demand
from scout.analysis.market import analyse_market
from scout.analysis.salary import analyse_salaries
from scout.analysis.skills import analyse_skills, normalize_skill
from scout.config import SalaryRules
from scout.models.posting import Salary
from tests.synthetic_fixtures import AS_OF, disclosed, market_dataset, posting, predicted

RULES = SalaryRules()


# --- normalized schema --------------------------------------------------------

def test_salary_period_defaults_to_unknown_never_inferred():
    s = Salary(min=50_000, max=60_000, currency="INR", source="employer_disclosed")
    assert s.period == "unknown"


@pytest.mark.parametrize("kwargs", [
    dict(min=10, max=5, currency="INR"),           # min > max
    dict(currency="INR"),                          # no bounds at all
    dict(min=10, max=20, currency="RUPEES"),       # not ISO 4217
    dict(min=-1, max=20, currency="INR"),          # non-positive
])
def test_invalid_salaries_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        Salary(source="employer_disclosed", **kwargs)


def test_posting_requires_id_source_title():
    with pytest.raises(ValidationError):
        posting("x", title="")


# --- salary -------------------------------------------------------------------

def test_missing_salary_is_counted_not_assumed():
    res = analyse_salaries([posting("1"), posting("2", salary=disclosed(10, 20))], RULES)
    assert res.no_salary_ids == ["SYN-1"]
    assert [g.posting_ids for g in res.groups] == [["SYN-2"]]
    assert res.disclosed_share == 0.5


def test_disclosed_and_predicted_never_share_a_group():
    ps = [posting("d1", salary=disclosed(100, 200)), posting("d2", salary=disclosed(300, 400)),
          posting("p1", salary=predicted(1000))]
    res = analyse_salaries(ps, RULES)
    by_source = {g.source: g for g in res.groups}
    assert by_source["employer_disclosed"].posting_ids == ["SYN-d1", "SYN-d2"]
    assert by_source["employer_disclosed"].median == 250  # midpoints 150 and 350
    assert by_source["predicted"].posting_ids == ["SYN-p1"]
    assert res.groups[0].source == "employer_disclosed"  # disclosed listed first


def test_mixed_currencies_are_separate_groups_and_never_converted():
    ps = [posting("i", salary=disclosed(100, 100, currency="INR")),
          posting("u", salary=disclosed(100, 100, currency="USD"))]
    res = analyse_salaries(ps, RULES)
    assert sorted((g.currency, g.n_postings) for g in res.groups) == [("INR", 1), ("USD", 1)]
    assert all(g.median == 100 for g in res.groups)


def test_unknown_period_and_currency_are_excluded_with_reason():
    ps = [posting("np", salary=Salary(min=1, max=2, currency="INR", source="employer_disclosed")),
          posting("nc", salary=Salary(min=1, max=2, period="annual", source="employer_disclosed")),
          posting("ok", salary=disclosed(1, 2))]
    res = analyse_salaries(ps, RULES)
    assert {(x.posting_id, x.reason) for x in res.excluded} == {
        ("SYN-np", "unknown_period"), ("SYN-nc", "unknown_currency")}
    assert [g.posting_ids for g in res.groups] == [["SYN-ok"]]
    assert set(res.disclosed_ids) == {"SYN-np", "SYN-nc", "SYN-ok"}  # still counted as disclosing


def test_monthly_converted_x12_and_flagged_hourly_kept_separate():
    ps = [posting("m", salary=disclosed(50_000, 50_000, period="monthly")),
          posting("a", salary=disclosed(600_000, 600_000)),
          posting("h", salary=disclosed(400, 400, period="hourly"))]
    res = analyse_salaries(ps, RULES)
    annual = next(g for g in res.groups if g.period == "annual")
    hourly = next(g for g in res.groups if g.period == "hourly")
    assert annual.posting_ids == ["SYN-m", "SYN-a"] and annual.median == 600_000
    assert annual.converted_from == ["monthly"]
    assert hourly.posting_ids == ["SYN-h"] and hourly.median == 400


def test_monthly_conversion_can_be_switched_off():
    ps = [posting("m", salary=disclosed(50_000, 50_000, period="monthly"))]
    res = analyse_salaries(ps, SalaryRules(convert_monthly_to_annual=False))
    assert [(g.period, g.median) for g in res.groups] == [("monthly", 50_000)]


def test_quartiles_inclusive_method_and_single_value():
    ps = [posting(str(v), salary=disclosed(v, v)) for v in (10, 20, 30, 40)]
    g = analyse_salaries(ps, RULES).groups[0]
    assert (g.p25, g.median, g.p75, g.min, g.max) == (17.5, 25, 32.5, 10, 40)
    one = analyse_salaries([posting("x", salary=disclosed(7, 9))], RULES).groups[0]
    assert (one.p25, one.median, one.p75) == (8, 8, 8)


# --- skills -------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("Postgres", "PostgreSQL"), ("postgresql", "PostgreSQL"), (" PSQL ", "PostgreSQL"),
    ("PowerBI", "Power BI"), ("k8s", "Kubernetes"), (".NET", ".NET"), ("c++", "C++"),
    ("C#", "C#"), ("Python.", "Python"), ("• SQL", "SQL"), ("node.js", "Node.js"),
])
def test_skill_variants_merge(raw, expected):
    assert normalize_skill(raw) == expected


def test_skill_counted_once_per_posting_with_raw_kept():
    ps = [posting("1", skills_raw=["Postgres", "PostgreSQL", "postgres", "SQL"]),
          posting("2", skills_raw=["psql"]), posting("3", skills_raw=[])]
    res = analyse_skills(ps)
    pg = next(s for s in res.skills if s.skill == "PostgreSQL")
    assert pg.n_postings == 2 and pg.posting_ids == ["SYN-1", "SYN-2"]
    assert pg.variants == sorted(["Postgres", "PostgreSQL", "postgres", "psql"])
    assert pg.share == 1.0  # 2 of 2 postings that had skills
    assert res.postings_without_skills_ids == ["SYN-3"]
    raws = [(m.raw, m.normalized) for m in res.mentions if m.posting_id == "SYN-1"]
    assert ("postgres", "PostgreSQL") in raws and len(raws) == 4  # every mention traceable


def test_unknown_skills_grouped_case_insensitively():
    res = analyse_skills([posting("1", skills_raw=["Snowflake"]), posting("2", skills_raw=["snowflake "])])
    assert [(s.skill, s.n_postings) for s in res.skills] == [("Snowflake", 2)]


# --- duplicates ---------------------------------------------------------------

def test_same_id_is_a_duplicate():
    kept, rep = dedupe([posting("1"), posting("1"), posting("2")])
    assert [p.id for p in kept] == ["SYN-1", "SYN-2"]
    assert [(d.duplicate_id, d.reason) for d in rep.duplicates] == [("SYN-1", "same_id")]


def test_same_content_with_identical_description_is_a_duplicate():
    a = posting("a", description="Analyse sales data.", company="Acme Pvt. Ltd.")
    b = posting("b", description="  analyse SALES data. ", company="ACME")
    kept, rep = dedupe([a, b])
    assert [p.id for p in kept] == ["SYN-a"]
    assert rep.duplicates[0].model_dump() == {
        "duplicate_id": "SYN-b", "kept_id": "SYN-a", "reason": "same_content",
        "filled_fields": [], "conflicting_fields": ["company", "description"],  # first copy's values kept
    }
    assert kept[0].company == "Acme Pvt. Ltd."


def test_identical_openings_without_description_are_kept():
    kept, rep = dedupe([posting("a"), posting("b")])  # same title/company/location, no description
    assert len(kept) == 2 and rep.duplicates == []


# --- demand -------------------------------------------------------------------

def test_demand_counts_employers_recency_and_unknowns():
    ps = market_dataset()
    d = analyse_demand(ps, AS_OF)
    assert d.total_postings == 40
    assert d.distinct_employers == 5
    assert d.unknown_employer_ids == ["SYN-039"]
    assert d.undated_ids == ["SYN-038"]
    assert sum(e.n_postings for e in d.top_employers) == 39


def test_market_analysis_end_to_end_on_synthetic_data():
    ps = market_dataset() + [posting("001")]  # duplicate id appended
    stats = analyse_market(ps, AS_OF)
    assert stats.dedupe.input_count == 41 and stats.dedupe.kept_count == 40
    sa = stats.salary
    assert len(sa.disclosed_ids) == 27 and len(sa.predicted_ids) == 8 and len(sa.no_salary_ids) == 5
    groups = {(g.source, g.currency, g.period): g.n_postings for g in sa.groups}
    assert groups == {("employer_disclosed", "INR", "annual"): 23, ("predicted", "INR", "annual"): 8,
                      ("employer_disclosed", "USD", "annual"): 1, ("employer_disclosed", "INR", "hourly"): 1}
    assert len(sa.excluded) == 2
    assert stats.skills.skills[0].skill == "SQL" and stats.skills.skills[0].n_postings == 38
