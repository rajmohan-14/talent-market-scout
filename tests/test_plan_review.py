"""Second human-in-the-loop pause: approve or edit the search plan before fetching."""

from __future__ import annotations

import pytest
from langgraph.types import Command

from scout.models.brief import MarketBrief
from scout.nodes.plan_review import PLAN_REVIEW_KIND, PlanEditError, parse_plan_reply
from scout.runner import pending_questions, resume_run, start_run
from tests.graph_helpers import cfg, make_graph, nodes_visited


def start_with_review(graph, request, tid):
    return graph.invoke({"request": request, "review_plan": True}, cfg(tid))


# --- parsing the user's reply -----------------------------------------------------------

@pytest.mark.parametrize("reply", [None, "", "y", "Yes", "approve", {"action": "approve"}, {}])
def test_approve_replies(reply):
    assert parse_plan_reply(reply, "Data Analyst", "Bangalore") == {"action": "approve"}


@pytest.mark.parametrize("location", ["", "-", "whole country", "Nationwide", "all"])
def test_whole_country_words_clear_the_location(location):
    out = parse_plan_reply({"action": "edit", "location": location}, "Data Analyst", "Bangalore")
    assert out == {"action": "edit", "title": "Data Analyst", "location": ""}


def test_edit_keeps_unspecified_fields_and_an_unchanged_edit_is_an_approval():
    assert parse_plan_reply({"action": "edit", "title": "BI Analyst"}, "Data Analyst", "Bangalore") == {
        "action": "edit", "title": "BI Analyst", "location": "Bangalore"}
    assert parse_plan_reply({"action": "edit", "title": " Data  Analyst "}, "Data Analyst", "Bangalore") == {
        "action": "approve"}


@pytest.mark.parametrize("reply,needle", [
    ({"action": "edit", "title": "D"}, "2-80"),
    ({"action": "edit", "title": "x" * 81}, "2-80"),
    ({"action": "edit", "title": "Data, Analyst"}, "plain job title"),
    ({"action": "edit", "location": "Pune | Delhi"}, "plain"),
    ({"action": "edit", "location": "y" * 81}, "at most 80"),
    ({"action": "delete"}, "Unknown action"),
    ("maybe", "approve"),
    (["approve"], "Unrecognised"),
])
def test_unusable_replies_are_refused(reply, needle):
    with pytest.raises(PlanEditError, match=needle):
        parse_plan_reply(reply, "Data Analyst", "Bangalore")


# --- the pause in the graph -------------------------------------------------------------

def test_review_pauses_after_planning_and_nothing_is_fetched_before_approval():
    graph, client = make_graph([25])
    start_with_review(graph, "Senior Data Analyst, Bangalore", "rv-approve")
    payload = pending_questions(graph, "rv-approve")
    assert payload["kind"] == PLAN_REVIEW_KIND
    assert payload["current"] == {"title": "Senior Data Analyst", "location": "Bangalore"}
    assert [s["title"] for s in payload["plan"]["steps"]] == ["Senior Data Analyst", "Data Analyst", "Data Analyst"]
    assert client.calls == []  # paused BEFORE any search
    state = resume_run(graph, "rv-approve", "approve")
    assert [c[1]["what"] for c in client.calls] == ["Senior Data Analyst"]
    brief = MarketBrief.model_validate(state["brief"])
    assert [r.decision for r in brief.run_notes.plan_reviews] == ["approved"]
    assert "- **Search plan review:** plan approved as drafted" in state["report_markdown"]


def test_path_includes_the_review_node_only_when_asked():
    graph, _ = make_graph([25])
    assert "approve_plan" not in nodes_visited(graph, {"request": "Data Analyst, Bangalore"}, "rv-off")
    graph, _ = make_graph([25])
    path = nodes_visited(graph, {"request": "Data Analyst, Bangalore", "review_plan": True}, "rv-on")
    assert path[:3] == ["intake", "plan_search", "__interrupt__"]
    rest = [n for c in graph.stream(Command(resume="approve"), cfg("rv-on"), stream_mode="updates") for n in c]
    assert rest[:2] == ["approve_plan", "fetch"]


def test_edit_rebuilds_the_plan_and_the_analysis_follows_the_edited_title():
    graph, client = make_graph([25])
    start_with_review(graph, "Senior Data Analyst, Bangalore", "rv-edit")
    state = resume_run(graph, "rv-edit", {"action": "edit", "title": "Business Analyst", "location": "Pune"})
    assert [(c[1]["what"], c[1].get("where")) for c in client.calls] == [("Business Analyst", "Pune")]
    assert (state["role"], state["location"]) == ("Business Analyst", "Pune")
    brief = MarketBrief.model_validate(state["brief"])
    rv = brief.run_notes.plan_reviews[0]
    assert rv.decision == "edited" and (rv.title_before, rv.title_after) == ("Senior Data Analyst", "Business Analyst")
    assert "title 'Senior Data Analyst' → 'Business Analyst'" in rv.note and "location 'Bangalore' → 'Pune'" in rv.note
    assert [(s.title, s.location) for s in brief.run_notes.search_plan.steps] == [
        ("Business Analyst", "Pune"), ("Business Analyst", "")]
    assert brief.role == "Business Analyst"


def test_edit_to_the_whole_country_and_retries_still_follow_the_new_plan():
    graph, client = make_graph([5, 5, 5])
    start_with_review(graph, "Senior Data Analyst, Bangalore", "rv-country")
    resume_run(graph, "rv-country", {"action": "edit", "location": "whole country"})
    assert [(c[1]["what"], c[1].get("where")) for c in client.calls] == [
        ("Senior Data Analyst", None), ("Data Analyst", None)]  # title widened; nothing else left, no 3rd call


def test_an_unusable_edit_inside_the_graph_falls_back_to_the_drafted_plan_and_says_so():
    graph, client = make_graph([25])
    start_with_review(graph, "Data Analyst, Bangalore", "rv-bad")
    state = resume_run(graph, "rv-bad", {"action": "edit", "title": "x"})
    assert [c[1]["what"] for c in client.calls] == ["Data Analyst"]
    note = state["plan_reviews"][0]["note"]
    assert state["plan_reviews"][0]["decision"] == "approved" and "edit ignored" in note


def test_both_pauses_on_one_thread_clarification_first_then_the_plan():
    graph, client = make_graph([25])
    start_with_review(graph, "Engineer, Texas", "rv-both")
    first = pending_questions(graph, "rv-both")
    assert "round" in first and first.get("kind") != PLAN_REVIEW_KIND
    resume_run(graph, "rv-both", {"role": "Software Engineer", "location": "Whole state of Texas"})
    second = pending_questions(graph, "rv-both")
    assert second["kind"] == PLAN_REVIEW_KIND and second["current"] == {"title": "Software Engineer", "location": "Texas"}
    assert client.calls == []
    state = resume_run(graph, "rv-both", "approve")
    assert state["brief"] is not None and len(state["clarification_answers"]) == 2 and len(state["plan_reviews"]) == 1
    assert pending_questions(graph, "rv-both") is None


def test_no_results_report_records_the_review_too():
    graph, _ = make_graph([[], [], []])
    start_with_review(graph, "Data Analyst, Bangalore", "rv-empty")
    state = resume_run(graph, "rv-empty", "approve")
    assert state["brief"] is None and "Search plan review:** plan approved as drafted" in state["report_markdown"]


def test_start_run_helper_passes_the_flag():
    graph, client = make_graph([25])
    start_run(graph, "Data Analyst, Bangalore", "rv-helper", review_plan=True)
    assert pending_questions(graph, "rv-helper")["kind"] == PLAN_REVIEW_KIND and client.calls == []
