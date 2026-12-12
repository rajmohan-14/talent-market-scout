"""Hiring outlook rule (every threshold and boundary), title relevance, reported-total
wording, attribution and singular/plural wording."""

import json
import re

import pytest
from pydantic import ValidationError

from scout.analysis.outlook import decide_outlook, describe_rule, volume_band
from scout.analysis.relevance import generalize_title, relevance_reason
from scout.config import OutlookRules
from scout.models.brief import MarketBrief
from tests.graph_helpers import cfg, make_graph, raw_job

RULES = OutlookRules()  # low < 50, high >= 300, broad >= 60% distinct, >= 10 employers


# --- volume bands: both boundaries --------------------------------------------

@pytest.mark.parametrize("reported,band", [
    (None, "unknown"), (0, "low"), (49, "low"), (50, "medium"), (299, "medium"), (300, "high"), (5000, "high"),
])
def test_volume_band_boundaries(reported, band):
    assert volume_band(reported, RULES) == band


# --- the three labels at every boundary -----------------------------------------

@pytest.mark.parametrize("reported,analysed,employers,label", [
    # Hard to fill needs: high volume AND breadth >= 0.6 AND employers >= 10
    (300, 50, 30, "Hard to fill"),   # boundary: exactly 300 reported, 60% distinct
    (299, 50, 30, "Competitive"),    # one below the high-volume threshold
    (300, 50, 29, "Competitive"),    # breadth 58% < 60%
    (300, 10, 6, "Hard to fill"),    # breadth exactly 60%, employers... 6 < 10 -> see next line
    (300, 16, 10, "Hard to fill"),   # breadth 62.5%, exactly 10 employers
    (300, 15, 9, "Favourable"),      # high volume but only 9 employers
    # Favourable: low volume OR fewer than 10 employers
    (49, 50, 45, "Favourable"),      # just under the low-volume threshold
    (50, 50, 45, "Competitive"),     # exactly at the low-volume threshold
    (211, 49, 9, "Favourable"),      # medium volume, 9 employers
    (211, 49, 10, "Competitive"),    # medium volume, exactly 10 employers
    (211, 49, 44, "Competitive"),    # the live Bangalore run
    # unknown volume can never be Hard to fill
    (None, 50, 45, "Competitive"),
    (None, 50, 9, "Favourable"),
    (300, 0, 0, "Favourable"),       # no analysed postings: no employers
])
def test_outlook_labels_at_boundaries(reported, analysed, employers, label):
    expected = label
    if (reported, analysed, employers) == (300, 10, 6):
        expected = "Favourable"  # 60% distinct, but only 6 employers (< 10)
    assert decide_outlook(reported, analysed, employers, RULES).label == expected


def test_outlook_thresholds_are_configurable():
    strict = OutlookRules(high_volume_from=1000)
    assert decide_outlook(300, 50, 30, RULES).label == "Hard to fill"
    assert decide_outlook(300, 50, 30, strict).label == "Competitive"


def test_rule_description_states_limits():
    text = describe_rule(RULES)
    assert "at least 300" in text and "60%" in text and "fewer than 50" in text and "fewer than 10" in text
    assert "not independently verified" in text and "candidate supply is not measured" in text


# --- outlook inside the brief -----------------------------------------------------

def test_brief_outlook_uses_first_attempt_reported_total():
    graph, client = make_graph([25])
    graph.invoke({"request": "Data Analyst, Bangalore"}, cfg("o1"))
    o = graph.get_state(cfg("o1")).values["brief"]["hiring_outlook"]
    # scripted client reports count == results returned (25): low volume -> Favourable
    assert (o["reported_total"], o["volume"], o["label"]) == (25, "low", "Favourable")
    assert o["confidence"] != "High"  # outlook evidence is always treated as limited quality


# --- reported total vs analysed sample wording --------------------------------------

def test_summary_separates_reported_total_from_analysed_sample():
    graph, _ = make_graph([25])
    graph.invoke({"request": "Data Analyst, Bangalore"}, cfg("w1"))
    b = graph.get_state(cfg("w1")).values["brief"]
    assert b["summary"].startswith("Adzuna reports 25 matching postings for Data Analyst in Bangalore "
                                   "from the last 30 days; this run analysed 25 unique postings")
    assert b["run_notes"]["adzuna_reported_total"] == 25
    md = graph.get_state(cfg("w1")).values["report_markdown"]
    assert "reported by the API, not counted or verified by this run" in md


# --- title relevance ------------------------------------------------------------------

@pytest.mark.parametrize("title", ["Data Analyst", "Clinical Data Analyst", "Senior Data Analyst",
                                   "Business Analyst", "Data Scientist", "BI/Data Analyst - Power Platform",
                                   "Data Operation Analyst"])
def test_borderline_titles_are_kept(title):
    assert relevance_reason(title, "Data Analyst") is None


@pytest.mark.parametrize("title", ["Software Engineer", "Sales Executive", "HR Manager"])
def test_clearly_unrelated_titles_are_excluded_with_reason(title):
    assert "shares no word" in relevance_reason(title, "Data Analyst")


def test_seniority_words_do_not_count_as_shared_words():
    assert relevance_reason("Senior Accountant", "Senior Data Analyst") is not None
    assert generalize_title("Senior Data Analyst II") == "Data Analyst"


def test_exclusions_are_recorded_disclosed_and_kept_out_of_statistics():
    batch = [raw_job(f"k{i}") for i in range(22)] + [raw_job("x1", title="Sales Executive"),
                                                     raw_job("x2", title="HR Manager")]
    graph, _ = make_graph([batch])
    graph.invoke({"request": "Data Analyst, Bangalore"}, cfg("rel"))
    state = graph.get_state(cfg("rel")).values
    rn = state["brief"]["run_notes"]
    assert [x["posting_id"] for x in rn["relevance_exclusions"]] == ["x1", "x2"]
    assert "x1" not in rn["analysed_posting_ids"] and rn["postings_analysed"] == 22
    assert any("2 returned postings excluded" in lim for lim in rn["limitations"])
    assert "`x1` Sales Executive" in state["report_markdown"]


def test_brief_rejects_a_posting_both_excluded_and_analysed():
    graph, _ = make_graph([[raw_job(f"k{i}") for i in range(3)] + [raw_job("x1", title="Sales Executive")]])
    graph.invoke({"request": "Data Analyst, Bangalore"}, cfg("rel2"))
    data = graph.get_state(cfg("rel2")).values["brief"]
    data["run_notes"]["relevance_exclusions"][0]["posting_id"] = data["run_notes"]["analysed_posting_ids"][0]
    with pytest.raises(ValidationError, match="both excluded"):
        MarketBrief.model_validate(data)


# --- grammar ---------------------------------------------------------------------------

def test_no_singular_plural_mistakes_in_report():
    batch = [raw_job("s1", salary=(500000, 700000)), raw_job("s2")]
    graph, _ = make_graph([batch, [], []])
    graph.invoke({"request": "Data Analyst, Bangalore"}, cfg("gram"))
    md = graph.get_state(cfg("gram")).values["report_markdown"]
    assert not re.search(r"\b1 (postings|employers|salaries|duplicates|matches|API calls)\b", md), \
        re.findall(r"\b1 \w+s\b", md)
    assert not re.search(r"\b1 of 1 postings\b", md)


def test_attribution_present_only_for_live_data():
    graph, _ = make_graph([25])
    graph.invoke({"request": "Data Analyst, Bangalore"}, cfg("attr"))
    assert graph.get_state(cfg("attr")).values["brief"]["run_notes"]["attribution"] is None  # synthetic
    from scout.nodes.brief import attribution_for
    assert attribution_for("in").startswith("Jobs by Adzuna") and "adzuna.in" in attribution_for("in")
    assert "adzuna.com" in attribution_for("us")


def test_unverified_country_salaries_are_explained_not_called_too_few():
    batch = [raw_job(f"u{i}", title="Software Engineer", salary=(100000, 150000)) for i in range(8)]
    for b in batch:  # gb has no verified salary convention
        b["location"] = {"display_name": "London", "area": ["UK", "London"]}
    graph, _ = make_graph([batch, [], []])
    graph.invoke({"request": "Software Engineer, London"}, cfg("us-sal"))
    state = graph.get_state(cfg("us-sal")).values
    b = state["brief"]
    assert "not verified for this country" in b["summary"]
    assert "not verified for this country" in b["recommendations"]["salary_band_unavailable_reason"]
    assert "Too few" not in b["summary"]
    md = state["report_markdown"]
    assert "Excluded from statistics (unknown currency): 8 salaries, e.g." in md and "+3 more" in md
