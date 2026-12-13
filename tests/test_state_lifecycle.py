"""State accumulation, the full clarification lifecycle, the retry limit, and what
the final brief can see. Real graph + real tool over a scripted fake client."""

from langgraph.types import Command

from tests.graph_helpers import cfg, make_graph, raw_job


def ids(n, prefix):
    return [f"{prefix}{k}" for k in range(n)]


def test_second_fetch_adds_to_first_instead_of_overwriting():
    first, second = ids(6, "a"), ids(7, "b")
    graph, _ = make_graph([first, second, []])
    graph.invoke({"request": "Senior Data Analyst, Bangalore"}, cfg("merge"))
    collected = [p["id"] for p in graph.get_state(cfg("merge")).values["postings"]]
    assert collected == first + second and len(set(collected)) == 13


def test_overlapping_batches_keep_one_copy_of_each_posting():
    graph, _ = make_graph([ids(6, "a"), ids(6, "a") + ids(4, "b"), []])
    graph.invoke({"request": "Senior Data Analyst, Bangalore"}, cfg("overlap"))
    state = graph.get_state(cfg("overlap")).values
    assert len(state["postings"]) == 10
    assert (state["search_log"][1]["duplicates_removed"], state["search_log"][1]["new_unique"]) == (6, 4)


def test_clarification_lifecycle_end_to_end():
    graph, client = make_graph([25])
    paused = graph.invoke({"request": "Engineer, Texas"}, cfg("life"))
    assert "__interrupt__" in paused and client.calls == []
    resumed_path = [node for upd in graph.stream(
        Command(resume={"role": "Software Engineer", "location": "Austin"}), cfg("life"), stream_mode="updates")
        for node in upd]
    assert resumed_path == ["ask_user", "intake", "plan_search", "fetch", "prepare_analysis", "extract_skills", "analyse", "write_brief"]
    country, params = client.calls[0]
    assert (country, params["what"], params["where"]) == ("us", "Software Engineer", "Austin")


def test_retry_limit_is_one_fetch_plus_two_retries():
    graph, client = make_graph([3, 3, 3, 50])
    graph.invoke({"request": "Senior Data Analyst, Bangalore"}, cfg("limit"))
    state = graph.get_state(cfg("limit")).values
    assert len(client.calls) == 3 and state["broaden_count"] == 2  # 4th batch never requested
    assert [e["attempt"] for e in state["search_log"]] == [1, 2, 3]
    a = state["analysis"]
    assert (a["posting_count"], a["target_postings"], a["fetch_attempts"], a["insufficient_data"]) == (9, 20, 3, True)


def test_appended_fields_retain_history_across_iterations():
    graph, _ = make_graph([3, 3, 3])
    graph.invoke({"request": "Engineer, Texas", "assumptions": ["seeded by caller"]}, cfg("hist"))
    graph.invoke(Command(resume={"role": "not sure", "location": "Dallas"}), cfg("hist"))
    final = graph.invoke(Command(resume={"role": "idk"}), cfg("hist"))
    assert [(qa["round"], qa["field"]) for qa in final["clarification_answers"]] == [(1, "role"), (1, "location"), (2, "role")]
    assert final["assumptions"][0] == "seeded by caller"
    assert any("left generic" in a for a in final["assumptions"][1:])
    assert [e["attempt"] for e in final["search_log"]] == [1, 2, 3]
    assert [e["total_unique"] for e in final["search_log"]] == [3, 6, 6]  # 3rd attempt: nothing left to widen


def test_brief_exposes_insufficient_data_and_full_run_history():
    graph, _ = make_graph([4, 4, 4])
    graph.invoke({"request": "Engineer, Texas"}, cfg("brief"))
    final = graph.invoke(Command(resume={"role": "Civil Engineer", "location": "whole state"}), cfg("brief"))
    notes = final["brief"]["run_notes"]
    assert final["analysis"]["insufficient_data"] is True
    assert notes["postings_analysed"] == 8
    assert [e["strategy"].split(":")[0] for e in notes["search_log"]] == ["initial", "retry 1", "retry 2"]
    assert [qa["answer"] for qa in notes["questions_and_answers"]] == ["Civil Engineer", "whole state"]
    assert any("below the target of 20" in x for x in notes["limitations"])
    assert "Search log" in final["report_markdown"]


def test_old_postings_are_dropped_by_the_date_check():
    batch = [raw_job("new1"), raw_job("old1", days_old=45), raw_job("old2", days_old=400)]
    graph, _ = make_graph([batch, [], []])
    graph.invoke({"request": "Data Analyst, Bangalore"}, cfg("dates"))
    state = graph.get_state(cfg("dates")).values
    assert [p["id"] for p in state["postings"]] == ["new1"]
    assert state["search_log"][0]["dropped_too_old"] == 2
