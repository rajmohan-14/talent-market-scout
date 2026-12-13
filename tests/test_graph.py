"""The real compiled StateGraph: routing, clarification pause/resume, retry limit.
Runs offline: real search_jobs tool over a scripted fake client (SYNTHETIC postings)."""

import pytest

from scout.config import Settings
from scout.graph import route_after_fetch, route_after_intake
from scout.runner import NoPendingQuestionError, pending_questions, resume_run, start_run
from tests.graph_helpers import cfg, make_graph, nodes_visited

# --- Decision 1: clarify or skip ------------------------------------------

def test_clear_request_skips_clarification():
    graph, client = make_graph([25])
    path = nodes_visited(graph, {"request": "Data Analyst, Bangalore"}, "t-clear")
    assert path == ["intake", "plan_search", "fetch", "prepare_analysis", "extract_skills", "analyse", "write_brief"]
    state = graph.get_state(cfg("t-clear")).values
    assert (state["role"], state["location"], state["country"]) == ("Data Analyst", "Bangalore", "in")
    assert state.get("clarification_rounds", 0) == 0
    assert state["brief"]["run_notes"]["postings_analysed"] == 25
    assert len(client.calls) == 1


def test_ambiguous_request_pauses_with_targeted_questions():
    graph, client = make_graph()
    result = start_run(graph, "Engineer, Texas", "t-amb")
    payload = result["__interrupt__"][0].value
    assert [q["field"] for q in payload["questions"]] == ["role", "location"]
    assert 1 <= len(payload["questions"]) <= 3
    assert graph.get_state(cfg("t-amb")).next == ("ask_user",)
    assert client.calls == []  # nothing fetched before the user answers


def test_resume_on_same_thread_completes_with_answers():
    graph, client = make_graph()
    start_run(graph, "Engineer, Texas", "t-resume")
    final = resume_run(graph, "t-resume", {"role": "Software Engineer", "location": "Austin"})
    assert "__interrupt__" not in final
    assert (final["role"], final["location"], final["country"]) == ("Software Engineer", "Austin", "us")
    assert [qa["answer"] for qa in final["clarification_answers"]] == ["Software Engineer", "Austin"]
    assert final["brief"]["role"] == "Software Engineer"
    assert client.calls[0] == ("us", {"what": "Software Engineer", "where": "Austin",
                                      "results_per_page": 50, "max_days_old": 30})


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
    assert pending_questions(graph, "t-owner") is not None


def test_vague_answer_triggers_second_round_for_that_field_only():
    graph, _ = make_graph()
    start_run(graph, "Engineer, Texas", "t-vague")
    second = resume_run(graph, "t-vague", {"role": "not sure", "location": "Dallas"})
    payload = second["__interrupt__"][0].value
    assert payload["round"] == 2 and [q["field"] for q in payload["questions"]] == ["role"]


def test_clarification_stops_after_max_rounds_and_records_assumption():
    graph, _ = make_graph()
    start_run(graph, "Engineer, Texas", "t-giveup")
    resume_run(graph, "t-giveup", {"role": "idk", "location": "whole state"})
    final = resume_run(graph, "t-giveup", {"role": "whatever"})
    assert "__interrupt__" not in final and final["clarification_rounds"] == 2
    assert any("left generic" in a for a in final["assumptions"])
    assert set(final["assumptions"]) <= set(final["brief"]["run_notes"]["assumptions"])


def test_missing_location_is_asked_for():
    graph, _ = make_graph()
    result = start_run(graph, "Data Analyst", "t-noloc")
    assert [q["field"] for q in result["__interrupt__"][0].value["questions"]] == ["location"]


# --- Decision 2: enough postings or broaden -----------------------------------

def test_enough_postings_first_time_means_no_broadening():
    graph, client = make_graph([25])
    start_run(graph, "Data Analyst, Bangalore", "t-enough")
    state = graph.get_state(cfg("t-enough")).values
    assert len(client.calls) == 1 and len(state["search_log"]) == 1
    assert state["analysis"]["insufficient_data"] is False


def test_too_few_postings_broadens_twice_title_then_location():
    graph, client = make_graph([5, 5, 5])
    path = nodes_visited(graph, {"request": "Senior Data Analyst, Bangalore"}, "t-thin")
    assert path == ["intake", "plan_search", "fetch", "broaden", "fetch", "broaden", "fetch",
                    "prepare_analysis", "extract_skills", "analyse", "write_brief"]
    log = graph.get_state(cfg("t-thin")).values["search_log"]
    assert [c[1]["what"] for c in client.calls] == ["Senior Data Analyst", "Data Analyst", "Data Analyst"]
    assert [c[1].get("where") for c in client.calls] == ["Bangalore", "Bangalore", None]  # last = whole country
    assert [e["max_days_old"] for e in log] == [30, 30, 30]  # the 30-day window is never widened
    assert [e["total_unique"] for e in log] == [5, 10, 15]
    state = graph.get_state(cfg("t-thin")).values
    assert state["analysis"]["insufficient_data"] is True
    lims = " ".join(state["brief"]["run_notes"]["limitations"])
    assert "below the target of 20" in lims and "widened beyond 'Bangalore'" in lims


def test_nothing_left_to_widen_sends_no_request():
    graph, client = make_graph([5, 5, 5])
    start_run(graph, "Data Analyst, Bangalore", "t-exhaust")  # title can't be broadened
    log = graph.get_state(cfg("t-exhaust")).values["search_log"]
    assert len(client.calls) == 2  # initial + location widened; third attempt skipped
    assert log[2]["errors"] == ["nothing left to broaden; no request sent"] and log[2]["api_calls"] == 0


def test_broadening_stops_as_soon_as_enough():
    graph, client = make_graph([5, 30])
    start_run(graph, "Senior Data Analyst, Bangalore", "t-recover")
    state = graph.get_state(cfg("t-recover")).values
    assert len(client.calls) == 2 and state["broaden_count"] == 1
    assert state["analysis"]["insufficient_data"] is False


def test_duplicates_across_attempts_are_removed_and_logged():
    same = [f"dup-{k}" for k in range(8)]
    graph, _ = make_graph([same, same, same])
    start_run(graph, "Senior Data Analyst, Bangalore", "t-dupes")
    log = graph.get_state(cfg("t-dupes")).values["search_log"]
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


# --- streaming runner (used by the web UI) ---------------------------------------------

def test_stream_run_reports_each_node_and_the_pause_then_resumes_same_thread():
    import pytest as _pytest

    from scout.runner import NoPendingQuestionError, pending_questions, stream_resume, stream_run
    graph, _ = make_graph()
    seen = []
    state = stream_run(graph, "Engineer, Texas", "stream-1", lambda node, upd: seen.append(node))
    assert seen[:3] == ["intake", "generate_questions", "__interrupt__"]
    assert pending_questions(graph, "stream-1") is not None and state.get("brief") is None
    seen.clear()
    final = stream_resume(graph, "stream-1", {"role": "Software Engineer", "location": "Austin"},
                          lambda node, upd: seen.append(node))
    assert seen[0] == "ask_user" and "fetch" in seen and seen[-1] == "write_brief"
    assert final["brief"] is not None and final["role"] == "Software Engineer"
    with _pytest.raises(NoPendingQuestionError):
        stream_resume(graph, "stream-1", {}, lambda *a: None)  # finished, not paused
