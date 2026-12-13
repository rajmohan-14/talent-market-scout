"""Adzuna -> JobPosting mapper. Uses the saved REAL response fixture plus small
hand-written raw records for edge cases. Makes no network calls."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scout.analysis.market import analyse_market
from scout.brief_builder import BriefContext, build_brief
from scout.config import Settings
from scout.evidence_check import find_evidence_problems
from scout.sources.adzuna_mapper import (
    convention_assumption,
    map_job,
    map_response,
    parse_predicted_flag,
    strip_tracking,
)

FIXTURE = Path(__file__).parent / "fixtures" / "adzuna" / "in_data_analyst_bangalore_p1.json"


@pytest.fixture(scope="module")
def real_response():
    return json.loads(FIXTURE.read_text())


def raw(**kw):
    base = {"id": "123", "title": "Data Analyst", "company": {"display_name": "Acme"},
            "location": {"display_name": "Bangalore, Karnataka", "area": ["India", "Karnataka", "Bangalore"]},
            "created": "2026-12-01T10:00:00Z", "description": "Snippet…",
            "redirect_url": "https://www.adzuna.in/details/123", "salary_is_predicted": "0"}
    base.update(kw)
    return base


# --- the real fixture ---------------------------------------------------------

def test_fixture_contains_no_tracking_or_credentials(real_response):
    text = FIXTURE.read_text()
    assert '"adref"' not in text
    for r in real_response["results"]:
        assert "?" not in r["redirect_url"]


def test_public_fixture_is_minimal(real_response):
    allowed = {"id", "title", "created", "contract_time", "contract_type", "salary_min", "salary_max",
               "salary_is_predicted", "redirect_url", "company", "location"}
    for r in real_response["results"]:
        assert set(r) <= allowed
        assert set(r["company"]) == {"display_name"} and set(r["location"]) == {"display_name", "area"}
    assert "mean" not in real_response and "Jobs by Adzuna" in real_response["_attribution"]


def test_real_response_maps_all_ten_postings(real_response):
    postings, report = map_response(real_response, "in", Settings())
    assert report.total == report.mapped == 10 and report.skipped == []
    assert all(isinstance(p.id, str) and p.source == "adzuna" and p.country == "in" for p in postings)
    assert report.salary_disclosed_with_convention == 4
    assert report.salary_missing == 6
    assert report.salary_predicted == 0 and report.salary_dropped == []


def test_real_disclosed_salaries_get_india_convention_and_keep_raw(real_response):
    postings, _ = map_response(real_response, "in", Settings())
    salaried = {p.id: p.salary for p in postings if p.salary}
    assert set(salaried) == {"5955041425", "5918133861", "1712428599", "2853927974"}
    s = salaried["5955041425"]
    assert (s.min, s.max, s.currency, s.period, s.source) == (800000, 1000000, "INR", "annual", "employer_disclosed")
    assert "salary_min=800000" in s.raw_text and "salary_is_predicted='0'" in s.raw_text
    assert "not an official Adzuna guarantee" in s.basis


def test_original_api_fields_preserved_without_tracking(real_response):
    postings, _ = map_response(real_response, "in", Settings())
    p = next(x for x in postings if x.id == "5955041425")
    assert p.raw["salary_min"] == 800000 and p.raw["salary_is_predicted"] == "0"  # original types kept
    assert p.raw["location"]["area"] == ["India", "Karnataka", "Bangalore"]
    assert p.description is None  # removed from the public fixture; mapper copes
    assert "adref" not in p.raw
    assert p.url == p.raw["redirect_url"] == "https://www.adzuna.in/details/5955041425"
    assert p.created == datetime(2026, 11, 6, 8, 53, 55, tzinfo=timezone.utc)


def test_real_response_flows_into_a_valid_traceable_brief(real_response):
    postings, _ = map_response(real_response, "in", Settings())
    as_of = datetime(2026, 12, 12, tzinfo=timezone.utc)
    stats = analyse_market(postings, as_of)
    brief = build_brief(stats, postings, BriefContext(
        request="Data Analyst, Bangalore", role="Data Analyst", location="Bangalore",
        data_origin="live", data_source="Adzuna API (saved test fixture)", generated_at=as_of,
        postings_fetched=10, assumptions=[convention_assumption("in", Settings())]))
    assert find_evidence_problems(brief, postings) == []
    assert brief.statistics.salary.groups[0].posting_ids  # 4 disclosed INR annual salaries
    assert brief.recommendations.salary_band is None  # 4 < min_band_sample (5): no band, reason given
    assert "Only 4 employer-disclosed" in brief.recommendations.salary_band_unavailable_reason
    assert "utm_" not in brief.model_dump_json()


# --- salary_is_predicted representations --------------------------------------

@pytest.mark.parametrize("value,expected", [
    ("0", False), ("1", True), (0, False), (1, True), (False, False), (True, True),
    (" 1 ", True), ("true", True), ("FALSE", False),
    (None, None), ("", None), ("yes", None), (2, None), ("0.5", None),
])
def test_parse_predicted_flag(value, expected):
    assert parse_predicted_flag(value) is expected


@pytest.mark.parametrize("flag", ["0", 0, False])
def test_disclosed_flag_variants_map_to_employer_disclosed(flag):
    p, outcome = map_job(raw(salary_min=500000, salary_max=700000, salary_is_predicted=flag), "in", Settings())
    assert p.salary.source == "employer_disclosed" and outcome == "disclosed_with_convention"


@pytest.mark.parametrize("flag", ["1", 1, True])
def test_predicted_flag_variants_stay_unknown_even_in_india(flag):
    p, outcome = map_job(raw(salary_min=500000, salary_max=700000, salary_is_predicted=flag), "in", Settings())
    s = p.salary
    assert (s.source, s.period, s.currency, outcome) == ("predicted", "unknown", None, "predicted")


@pytest.mark.parametrize("flag", ["0", 0, "1", None])
def test_missing_salary_is_none_whatever_the_flag(flag):
    p, outcome = map_job(raw(salary_is_predicted=flag), "in", Settings())
    assert p.salary is None and outcome == "missing"


def test_salary_with_unrecognised_flag_is_dropped_and_reported():
    postings, report = map_response({"results": [raw(salary_min=1, salary_max=2, salary_is_predicted="maybe")]},
                                    "in", Settings())
    assert postings[0].salary is None
    assert report.salary_dropped == [("123", "dropped: unrecognised salary_is_predicted='maybe'")]
    assert postings[0].raw["salary_min"] == 1  # raw value still traceable


def test_single_bound_and_zero_bound_salaries():
    p, _ = map_job(raw(salary_min=0, salary_max=900000), "in", Settings())  # 0 is not a real bound
    assert (p.salary.min, p.salary.max) == (None, 900000)
    p2, outcome = map_job(raw(salary_min=0, salary_max=0), "in", Settings())
    assert p2.salary is None and outcome == "missing"


# --- convention scope -------------------------------------------------------

def test_convention_can_be_disabled():
    s = Settings(use_adzuna_salary_conventions=False)
    p, outcome = map_job(raw(salary_min=500000, salary_max=700000), "in", s)
    assert (p.salary.period, p.salary.currency, outcome) == ("unknown", None, "disclosed_period_unknown")
    assert "conventions disabled" in p.salary.basis
    assert convention_assumption("in", s) is None


@pytest.mark.parametrize("country", ["gb", "au", "ca"])
def test_convention_does_not_leak_to_other_countries(country):
    p, outcome = map_job(raw(salary_min=50000, salary_max=70000), country, Settings())
    assert (p.salary.source, p.salary.period, p.salary.currency) == ("employer_disclosed", "unknown", None)
    assert outcome == "disclosed_period_unknown" and f"no verified convention for country '{country}'" in p.salary.basis
    assert convention_assumption(country, Settings()) is None


def test_unknown_period_salaries_are_excluded_from_statistics():
    postings, _ = map_response({"results": [raw(id=str(i), description=f"Distinct snippet {i}…",
                                                salary_min=50000, salary_max=70000) for i in range(3)]},
                               "gb", Settings())
    sa = analyse_market(postings, datetime(2026, 12, 12, tzinfo=timezone.utc)).salary
    assert sa.groups == [] and len(sa.disclosed_ids) == 3
    assert {x.reason for x in sa.excluded} == {"unknown_currency"}


def test_assumption_text_separates_period_and_currency_evidence():
    text = convention_assumption("in", Settings())
    assert "4/4" in text and "2/4" in text and "inferred" in text
    assert "not an official Adzuna guarantee" in text and "predicted salaries are not covered" in text


# --- robustness and tracking ---------------------------------------------------

def test_numeric_id_becomes_string_and_bad_records_are_skipped():
    data = {"results": [raw(id=987654321), raw(id=None), raw(title=""), "not-a-dict", raw(id="ok", created="garbage")]}
    postings, report = map_response(data, "in", Settings())
    assert [p.id for p in postings] == ["987654321", "ok"]
    assert postings[1].created is None  # unparseable date -> None, not a crash
    assert [i for i, _ in report.skipped] == [1, 2, 3]


def test_tracking_parameters_and_adref_removed():
    r = raw(redirect_url="https://www.adzuna.in/details/1?utm_medium=api&utm_source=SECRETAPPID#x", adref="eyJ.tok.en")
    p, _ = map_job(r, "in", Settings())
    dumped = p.model_dump_json()
    assert p.url == "https://www.adzuna.in/details/1"
    assert "SECRETAPPID" not in dumped and "adref" not in dumped and "eyJ.tok.en" not in dumped
    assert strip_tracking(None) is None


# --- the observed US convention -------------------------------------------------------

def test_us_disclosed_salary_becomes_annual_usd_with_basis_and_raw_kept():
    p, outcome = map_job(raw(salary_min=120000, salary_max=150000, salary_is_predicted="0"), "us", Settings())
    s = p.salary
    assert (s.period, s.currency, s.source, outcome) == ("annual", "USD", "employer_disclosed", "disclosed_with_convention")
    assert "salary_min=120000" in s.raw_text and "not an official Adzuna guarantee" in s.basis
    assert p.raw["salary_min"] == 120000


def test_us_predicted_salary_stays_unknown_and_separate():
    p, outcome = map_job(raw(salary_min=118841.38, salary_max=118841.38, salary_is_predicted="1"), "us", Settings())
    assert (p.salary.source, p.salary.period, p.salary.currency, outcome) == ("predicted", "unknown", None, "predicted")


@pytest.mark.parametrize("flag", ["0", "1"])
def test_us_missing_salary_values_give_no_salary(flag):
    p, outcome = map_job(raw(salary_is_predicted=flag), "us", Settings())
    assert p.salary is None and outcome == "missing"


def test_us_convention_disabled_leaves_period_and_currency_unknown():
    p, _ = map_job(raw(salary_min=120000, salary_max=150000), "us", Settings(use_adzuna_salary_conventions=False))
    assert (p.salary.period, p.salary.currency) == ("unknown", None)
    assert convention_assumption("us", Settings(use_adzuna_salary_conventions=False)) is None


def test_us_convention_can_be_removed_without_touching_india():
    custom = Settings()
    custom.adzuna_salary_conventions.pop("us")
    us, _ = map_job(raw(salary_min=1, salary_max=2), "us", custom)
    india, _ = map_job(raw(salary_min=1, salary_max=2), "in", custom)
    assert us.salary.currency is None and india.salary.currency == "INR"
    assert "us" in Settings().adzuna_salary_conventions  # default unchanged


def test_us_assumption_states_inference_and_coverage():
    text = convention_assumption("us", Settings())
    assert "annual USD" in text and "7/7 readable" in text
    assert "Inferred, not stated" in text and "'USD' is not written" in text
    assert "7/8 employer-disclosed pages" in text and "1 was unavailable" in text
    assert "not an official Adzuna guarantee" in text


def test_us_statistics_use_only_disclosed_salaries():
    from datetime import datetime, timezone
    records = [raw(id=f"d{i}", description=f"d{i}", salary_min=100000 + i * 10000, salary_max=120000 + i * 10000,
                   salary_is_predicted="0") for i in range(7)]
    records += [raw(id=f"p{i}", description=f"p{i}", salary_min=90000, salary_max=90000, salary_is_predicted="1")
                for i in range(5)]
    postings, _ = map_response({"results": records}, "us", Settings())
    sa = analyse_market(postings, datetime(2026, 12, 12, tzinfo=timezone.utc)).salary
    groups = {(g.source, g.currency, g.period): g for g in sa.groups}
    assert set(groups) == {("employer_disclosed", "USD", "annual")}
    g = groups[("employer_disclosed", "USD", "annual")]
    assert g.n_postings == 7 and set(g.posting_ids) == {f"d{i}" for i in range(7)}
    assert len(sa.predicted_ids) == 5 and {x.posting_id for x in sa.excluded} == {f"p{i}" for i in range(5)}
