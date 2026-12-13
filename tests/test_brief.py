"""MarketBrief schema, traceability validation and Markdown rendering (SYNTHETIC fixtures)."""

import json

import pytest
from pydantic import ValidationError

from scout.analysis.market import analyse_market
from scout.brief_builder import BriefContext, build_brief
from scout.models.brief import MarketBrief
from scout.report.markdown import SYNTHETIC_BANNER, render_markdown
from tests.synthetic_fixtures import AS_OF, disclosed, market_dataset, posting


def ctx(**kw):
    base = dict(request="Data Analyst, Bengaluru", role="Data Analyst", location="Bengaluru",
                data_origin="synthetic_fixture", data_source="synthetic fixtures (tests)",
                generated_at=AS_OF, postings_fetched=41)
    base.update(kw)
    return BriefContext(**base)


@pytest.fixture
def brief():
    ps = market_dataset()
    return build_brief(analyse_market(ps, AS_OF), ps, ctx())


def mutate(brief: MarketBrief, fn) -> dict:
    data = json.loads(brief.model_dump_json())
    fn(data)
    return data


# --- a valid brief ----------------------------------------------------------

def test_builder_produces_valid_traceable_brief(brief):
    assert brief.data_origin == "synthetic_fixture"
    assert brief.hiring_outlook.label in ("Favourable", "Competitive", "Hard to fill")
    known = set(brief.run_notes.analysed_posting_ids)
    for where, ids in brief.referenced_posting_ids().items():
        assert set(ids) <= known, where
    for ins in brief.insights:
        assert ins.support_count == len(ins.supporting_posting_ids)


def test_salary_band_uses_only_employer_disclosed_primary_group(brief):
    band = brief.recommendations.salary_band
    disclosed = set(brief.statistics.salary.disclosed_ids)
    predicted = set(brief.statistics.salary.predicted_ids)
    assert band.source == "employer_disclosed" and band.currency == "INR" and band.period == "annual"
    assert set(band.supporting_posting_ids) <= disclosed
    assert not set(band.supporting_posting_ids) & predicted
    assert band.support_count == 23  # 20 annual + 3 monthly converted


def test_predicted_salary_insight_is_labelled_and_capped(brief):
    pred = [i for i in brief.insights if "estimated" in i.statement]
    assert len(pred) == 1
    assert pred[0].data_quality == "limited" and pred[0].confidence != "High"


def test_no_band_when_too_few_disclosed_salaries():
    ps = [posting(str(i), salary=disclosed(100, 200)) for i in range(3)] + [posting("x")]
    b = build_brief(analyse_market(ps, AS_OF), ps, ctx(postings_fetched=4))
    assert b.recommendations.salary_band is None
    assert "Only 3 employer-disclosed" in b.recommendations.salary_band_unavailable_reason


def test_employers_tied_with_third_place_are_not_dropped(brief):
    top = next(i for i in brief.insights if i.statement.startswith("Top hiring employers"))
    # synthetic data: four employers tie at 8 postings; all four must be named
    for name in ("Alpha Analytics", "Beta Retail", "Delta Health", "Gamma Bank"):
        assert name in top.statement
    assert top.support_count == 32


def test_single_posting_salary_group_is_not_given_quartiles(brief):
    usd = next(i for i in brief.insights if "USD" in i.statement)
    assert usd.statement.startswith("One employer-disclosed salary") and "middle 50%" not in usd.statement


def test_brief_round_trips_through_json(brief):
    again = MarketBrief.model_validate_json(brief.model_dump_json())
    assert again == brief


# --- validation rejects untraceable or inconsistent briefs -------------------

def test_unknown_posting_id_in_insight_is_rejected(brief):
    def fn(d):
        d["insights"][0]["supporting_posting_ids"][0] = "NOT-A-REAL-ID"
    with pytest.raises(ValidationError, match="not analysed"):
        MarketBrief.model_validate(mutate(brief, fn))


def test_unknown_posting_id_in_evidence_is_rejected(brief):
    def fn(d):
        d["evidence"][0]["id"] = "FABRICATED-1"
    with pytest.raises(ValidationError, match="evidence cites posting ids"):
        MarketBrief.model_validate(mutate(brief, fn))


def test_unknown_posting_id_in_statistics_is_rejected(brief):
    def fn(d):
        g = d["statistics"]["salary"]["groups"][0]
        g["posting_ids"][0] = "FABRICATED-2"
    with pytest.raises(ValidationError, match="not analysed"):
        MarketBrief.model_validate(mutate(brief, fn))


def test_support_count_must_match_ids(brief):
    def fn(d):
        d["insights"][0]["support_count"] += 5
    with pytest.raises(ValidationError, match="support_count"):
        MarketBrief.model_validate(mutate(brief, fn))


@pytest.mark.parametrize("label", ["Easy", "favourable", "Hard", ""])
def test_invalid_hiring_outlook_is_rejected(brief, label):
    def fn(d):
        d["hiring_outlook"]["label"] = label
    with pytest.raises(ValidationError):
        MarketBrief.model_validate(mutate(brief, fn))


def test_confidence_that_breaks_the_rules_is_rejected(brief):
    low = next(i for i, ins in enumerate(brief.insights) if ins.confidence != "High")
    def fn(d):
        d["insights"][low]["confidence"] = "High"
    with pytest.raises(ValidationError, match="breaks the rules"):
        MarketBrief.model_validate(mutate(brief, fn))


def test_predicted_salary_band_is_rejected(brief):
    def fn(d):
        d["recommendations"]["salary_band"]["source"] = "predicted"
    with pytest.raises(ValidationError):
        MarketBrief.model_validate(mutate(brief, fn))


def test_band_and_unavailable_reason_together_is_rejected(brief):
    def fn(d):
        d["recommendations"]["salary_band_unavailable_reason"] = "also this"
    with pytest.raises(ValidationError, match="exactly one"):
        MarketBrief.model_validate(mutate(brief, fn))


def test_summary_must_be_two_or_three_sentences(brief):
    def fn(d):
        d["summary"] = "One sentence only."
    with pytest.raises(ValidationError, match="2-3 sentences"):
        MarketBrief.model_validate(mutate(brief, fn))


# --- markdown ----------------------------------------------------------------

def test_markdown_marks_synthetic_data_and_shows_validated_numbers(brief):
    md = render_markdown(brief)
    assert SYNTHETIC_BANNER in md
    assert f"## Hiring outlook: **{brief.hiring_outlook.label}**" in md
    for ins in brief.insights:
        assert f"| {ins.id} |" in md
    band = brief.recommendations.salary_band
    assert f"INR {band.low:,.0f} - {band.high:,.0f} per year" in md


def test_markdown_has_no_banner_for_live_data():
    ps = market_dataset()
    b = build_brief(analyse_market(ps, AS_OF), ps, ctx(data_origin="live"))
    assert SYNTHETIC_BANNER not in render_markdown(b)


# ---- recency is measured from when the data was captured ---------------------------

def test_data_as_of_uses_the_earliest_recorded_window_reference():
    from datetime import datetime, timedelta, timezone

    from scout.nodes.brief import data_as_of
    now = datetime(2026, 12, 13, 6, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 12, 12, 16, 32, tzinfo=timezone.utc)
    log = [{"fetched": 50, "window_reference": t1.isoformat()},
           {"fetched": 10, "window_reference": (t1 + timedelta(hours=1)).isoformat()},
           {"fetched": 0, "window_reference": None}]  # an attempt with no data is ignored
    assert data_as_of(log, now) == (t1, None)


def test_data_as_of_says_so_when_no_reference_was_recorded():
    from datetime import datetime, timezone

    from scout.nodes.brief import data_as_of
    now = datetime(2026, 12, 13, 6, 0, tzinfo=timezone.utc)
    ref, note = data_as_of([{"fetched": 50, "window_reference": None}], now)
    assert ref == now and "No capture time was recorded" in note and "run time" in note
    assert data_as_of([], now) == (now, None)  # nothing fetched: nothing to explain


# ---- skill coverage is stated in the summary ----------------------------------------

def test_summary_gives_skill_counts_with_their_base_when_coverage_is_low():
    ps = [posting(f"{i:02d}", company=f"Co {i} (Synthetic)",
                  skills_raw=(["SQL", "Python"] if i < 3 else [])) for i in range(20)]
    b = build_brief(analyse_market(ps, AS_OF), ps, ctx(postings_fetched=20))
    assert "Only 3 of 20 postings (15%) name a specific skill" in b.summary
    assert "SQL (3)" in b.summary and "%)" not in b.summary.split("name a specific skill")[1]


def test_summary_names_the_skill_base_when_coverage_is_adequate(brief):
    k = brief.statistics.skills.postings_with_skills
    assert k / len(brief.statistics.posting_ids) >= 0.5
    assert f"Among the {k} postings that name a specific skill" in brief.summary


def test_data_as_of_flags_a_run_time_fallback_recorded_by_the_tool():
    from datetime import datetime, timezone

    from scout.nodes.brief import data_as_of
    now = datetime(2026, 12, 13, 6, 0, tzinfo=timezone.utc)
    log = [{"fetched": 10, "window_reference": now.isoformat(),
            "window_note": "the response has no capture time, so the 30-day window was measured from the run time"}]
    ref, note = data_as_of(log, now)
    assert ref == now and "measured from the run time" in note


def test_recency_insight_names_the_run_time_when_capture_time_was_not_usable():
    ps = market_dataset()
    b = build_brief(analyse_market(ps, AS_OF), ps, ctx(recency_from_capture=False))
    assert any("in the 30 days before this run" in i.statement for i in b.insights)
    b2 = build_brief(analyse_market(ps, AS_OF), ps, ctx())
    assert any("before the data was captured" in i.statement for i in b2.insights)
