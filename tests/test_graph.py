"""Milestone 2 tests: the real compiled StateGraph, run offline with a fake job source."""

import pytest

from scout.config import Settings
from scout.deps import Dependencies, FetchResult
from scout.graph import build_graph, route_after_fetch, route_after_intake
from scout.runner import NoPendingQuestionError, pending_questions, resume_run, start_run


class FakeJobSource:
    """Returns `per_call[i]` postings on call i; ids can repeat to test dedupe."""

    def __init__(self, per_call, id_prefix_per_call=True):
        self.per_call = list(per_call)
        self.calls = []
        self.id_prefix_per_call = id_prefix_per_call

    def __call__(self, plan):
        i = len(self.calls)
        self.calls.append(plan)
        n = self.per_call[min(i, len(self.per_call) - 1)]
        prefix = f"c{i}" if self.id_prefix_per_call else "same"
        return FetchResult(postings=[{"id": f"{prefix}-{k}"} for k in range(n)])


def make_graph(source=None):
    source = source or FakeJobSource([25])
    return build_graph(Dependencies(settings=Settings(), job_source=source)), source


def nodes_visited(graph, inp, thread_id):
    cfg = {"configurable": {"thread_id": thread_id}}
    return [node for upd in graph.stream(inp, cfg, stream_mode="updates") for node in upd]


# --- Decision 1: clarify or skip ------------------------------------------

def test_clear_request_skips_clarification():
    graph, _ = make_graph()
    path = nodes_visited(graph, {"request": "Data Analyst, Bangalore"}, "t-clear")
    assert path == ["intake", "plan_search", "fetch", "analyse", "write_brief"]
    state = graph.get_state({"configurable": {"thread_id": "t-clear"}}).values
    assert (state["role"], state["location"], state["country"]) == ("Data Analyst", "Bangalore", "in")
    assert state.get("clarification_rounds", 0) == 0
    assert state["brief"]["postings_analysed"] == 25


def test_ambiguous_request_pauses_with_targeted_questions():
    graph, source = make_graph()
    result = start_run(graph, "Engineer, Texas", "t-amb")
    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert [q["field"] for q in payload["questions"]] == ["role", "location"]
    assert 1 <= len(payload["questions"]) <= 3
    assert graph.get_state({"configurable": {"thread_id": "t-amb"}}).next == ("ask_user",)
    assert source.calls == []  # nothing fetched before the user answers


def test_resume_on_same_thread_completes_with_answers():
    graph, _ = make_graph()
    start_run(graph, "Engineer, Texas", "t-resume")
    final = resume_run(graph, "t-resume", {"role": "Software Engineer", "location": "Austin"})
    assert "__interrupt__" not in final
    assert (final["role"], final["location"], final["country"]) == ("Software Engineer", "Austin", "us")
    assert [qa["answer"] for qa in final["clarification_answers"]] == ["Software Engineer", "Austin"]
    assert final["clarification_rounds"] == 1
    assert final["brief"]["role"] == "Software Engineer"


def test_whole_state_answer_keeps_state_level_location():
    graph, _ = make_graph()
    start_run(graph, "Engineer, Texas", "t-state")
    final = resume_run(graph, "t-state", {"role": "Civil Engineer", "location": "whole state"})
    assert (final["role"], final["location"]) == ("Civil Engineer", "Texas")


def test_resume_on_wrong_thread_is_rejected_and_paused_run_survives():
    graph, _ = make_graph()
    start_run(graph, "Engineer, Texas", "t-owner")
    with pytest.raises(NoPendingQuestionError):
        resume_run(graph, "t-other", {"role": "Software Engineer"})
    assert pending_questions(graph, "t-owner") is not None  # original still paused


def test_vague_answer_triggers_second_round_for_that_field_only():
    graph, _ = make_graph()
    start_run(graph, "Engineer, Texas", "t-vague")
    second = resume_run(graph, "t-vague", {"role": "not sure", "location": "Dallas"})
    payload = second["__interrupt__"][0].value
    assert payload["round"] == 2
    assert [q["field"] for q in payload["questions"]] == ["role"]


def test_clarification_stops_after_max_rounds_and_records_assumption():
    graph, _ = make_graph()
    start_run(graph, "Engineer, Texas", "t-giveup")
    resume_run(graph, "t-giveup", {"role": "idk", "location": "whole state"})
    final = resume_run(graph, "t-giveup", {"role": "whatever"})
    assert "__interrupt__" not in final
    assert final["clarification_rounds"] == 2
    assert any("left generic" in a for a in final["assumptions"])
    assert final["brief"]["run_notes"]["assumptions"] == final["assumptions"]


def test_missing_location_is_asked_for():
    graph, _ = make_graph()
    result = start_run(graph, "Data Analyst", "t-noloc")
    assert [q["field"] for q in result["__interrupt__"][0].value["questions"]] == ["location"]


# --- Decision 2: enough postings or fetch again -----------------------------

def test_enough_postings_first_time_means_no_broadening():
    graph, source = make_graph(FakeJobSource([25]))
    start_run(graph, "Data Analyst, Bangalore", "t-enough")
    state = graph.get_state({"configurable": {"thread_id": "t-enough"}}).values
    assert len(source.calls) == 1
    assert len(state["search_log"]) == 1
    assert state["analysis"]["insufficient_data"] is False


def test_too_few_postings_broadens_at_most_twice_then_continues():
    graph, source = make_graph(FakeJobSource([5, 5, 5]))
    path = nodes_visited(graph, {"request": "Data Analyst, Bangalore"}, "t-thin")
    assert path == ["intake", "plan_search", "fetch", "broaden", "fetch",
                    "broaden", "fetch", "analyse", "write_brief"]
    state = graph.get_state({"configurable": {"thread_id": "t-thin"}}).values
    log = state["search_log"]
    assert [e["attempt"] for e in log] == [1, 2, 3]
    assert [e["total_unique"] for e in log] == [5, 10, 15]
    assert [e["max_days_old"] for e in log] == [30, 60, 90]  # each retry widens
    assert state["analysis"]["insufficient_data"] is True
    assert state["brief"]["insufficient_data"] is True


def test_broadening_stops_as_soon_as_enough():
    graph, source = make_graph(FakeJobSource([5, 30]))
    start_run(graph, "Data Analyst, Bangalore", "t-recover")
    state = graph.get_state({"configurable": {"thread_id": "t-recover"}}).values
    assert len(source.calls) == 2
    assert state["broaden_count"] == 1
    assert state["analysis"]["insufficient_data"] is False


def test_duplicates_across_attempts_are_removed_and_logged():
    graph, _ = make_graph(FakeJobSource([8, 8, 8], id_prefix_per_call=False))
    start_run(graph, "Data Analyst, Bangalore", "t-dupes")
    log = graph.get_state({"configurable": {"thread_id": "t-dupes"}}).values["search_log"]
    assert [e["duplicates_removed"] for e in log] == [0, 8, 8]
    assert [e["total_unique"] for e in log] == [8, 8, 8]


# --- Routers are pure functions of state ------------------------------------

def test_route_after_intake():
    assert route_after_intake({"ambiguities": [{"field": "role", "reason": "generic"}]}) == "generate_questions"
    assert route_after_intake({"ambiguities": []}) == "plan_search"


def test_route_after_fetch():
    limits = Settings().search
    enough = [{"id": i} for i in range(limits.min_relevant_postings)]
    assert route_after_fetch({"postings": enough, "broaden_count": 0}, limits) == "analyse"
    assert route_after_fetch({"postings": [], "broaden_count": 0}, limits) == "broaden"
    assert route_after_fetch({"postings": [], "broaden_count": 1}, limits) == "broaden"
    assert route_after_fetch({"postings": [], "broaden_count": 2}, limits) == "analyse"
