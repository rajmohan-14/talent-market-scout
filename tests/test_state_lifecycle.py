"""Verification pass: state accumulation, the full clarification lifecycle,
the retry limit, and what the final brief can see."""

from langgraph.types import Command

from scout.config import Settings
from scout.deps import Dependencies, FetchResult
from scout.graph import build_graph
from scout.runner import start_run


class ScriptedSource:
    """Returns a scripted list of posting ids per call and records every plan."""

    def __init__(self, batches):
        self.batches = batches
        self.calls = []

    def __call__(self, plan):
        ids = self.batches[min(len(self.calls), len(self.batches) - 1)]
        self.calls.append(plan)
        return FetchResult(postings=[{"id": i, "title": plan["titles"][0]} for i in ids])


def build(source):
    return build_graph(Dependencies(settings=Settings(), job_source=source))


def cfg(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def ids(n, prefix):
    return [f"{prefix}{k}" for k in range(n)]


# 1. fetch merges new postings into the existing collection ----------------

def test_second_fetch_adds_to_first_instead_of_overwriting():
    first, second = ids(6, "a"), ids(7, "b")  # disjoint batches, 13 < 20 target
    graph = build(ScriptedSource([first, second, []]))
    start_run(graph, "Data Analyst, Bangalore", "merge")
    postings = graph.get_state(cfg("merge")).values["postings"]
    collected = [p["id"] for p in postings]
    assert collected == first + second  # both batches, original order kept
    assert len(set(collected)) == len(collected)  # no duplicates


def test_overlapping_batches_keep_one_copy_of_each_posting():
    graph = build(ScriptedSource([ids(6, "a"), ids(6, "a") + ids(4, "b"), []]))
    start_run(graph, "Data Analyst, Bangalore", "overlap")
    state = graph.get_state(cfg("overlap")).values
    assert len(state["postings"]) == 10
    assert state["search_log"][1]["duplicates_removed"] == 6
    assert state["search_log"][1]["new_unique"] == 4


# 2. Full clarification lifecycle ------------------------------------------

def test_clarification_lifecycle_end_to_end():
    source = ScriptedSource([ids(25, "p")])
    graph = build(source)

    paused = graph.invoke({"request": "Engineer, Texas"}, cfg("life"))
    assert "__interrupt__" in paused
    assert source.calls == []  # nothing fetched before clarification
    assert graph.get_state(cfg("life")).next == ("ask_user",)

    resumed_path = [
        node
        for update in graph.stream(
            Command(resume={"role": "Software Engineer", "location": "Austin"}),
            cfg("life"),
            stream_mode="updates",
        )
        for node in update
    ]
    # Resume re-enters ask_user, loops back to intake, then the search proceeds.
    assert resumed_path == ["ask_user", "intake", "plan_search", "fetch", "analyse", "write_brief"]

    # The answers reached the search: the plan sent to the job source uses them.
    assert len(source.calls) == 1
    assert source.calls[0]["titles"] == ["Software Engineer"]
    assert source.calls[0]["location"] == "Austin"
    assert source.calls[0]["country"] == "us"


# 3. Retry limit: 1 initial fetch + exactly 2 broadening retries -----------

def test_retry_limit_is_one_fetch_plus_two_retries():
    source = ScriptedSource([ids(3, "a"), ids(3, "b"), ids(3, "c"), ids(50, "never")])
    graph = build(source)
    start_run(graph, "Data Analyst, Bangalore", "limit")
    state = graph.get_state(cfg("limit")).values
    assert len(source.calls) == 3  # the 4th scripted batch is never requested
    assert state["broaden_count"] == 2
    assert [e["attempt"] for e in state["search_log"]] == [1, 2, 3]
    assert state["analysis"] == {
        "posting_count": 9,
        "target_postings": 20,
        "fetch_attempts": 3,
        "insufficient_data": True,
    }


# 4. Reducer fields keep earlier entries across iterations -----------------

def test_appended_fields_retain_history_across_iterations():
    source = ScriptedSource([ids(3, "a"), ids(3, "b"), ids(3, "c")])
    graph = build(source)
    # Seed an assumption in the input to prove later writes append, not replace.
    graph.invoke({"request": "Engineer, Texas", "assumptions": ["seeded by caller"]}, cfg("hist"))
    graph.invoke(Command(resume={"role": "not sure", "location": "Dallas"}), cfg("hist"))
    final = graph.invoke(Command(resume={"role": "idk"}), cfg("hist"))

    # clarification_answers: round 1 (2 answers) + round 2 (1 answer)
    rounds = [(qa["round"], qa["field"]) for qa in final["clarification_answers"]]
    assert rounds == [(1, "role"), (1, "location"), (2, "role")]

    # assumptions: the seeded entry survives, intake's give-up note is appended
    assert final["assumptions"][0] == "seeded by caller"
    assert any("left generic" in a for a in final["assumptions"][1:])

    # search_log: one entry per fetch across the retry loop
    assert [e["attempt"] for e in final["search_log"]] == [1, 2, 3]
    assert [e["total_unique"] for e in final["search_log"]] == [3, 6, 9]


# 5. The final brief sees insufficient-data status and search history ------

def test_brief_exposes_insufficient_data_and_full_run_history():
    source = ScriptedSource([ids(4, "a"), ids(4, "b"), ids(4, "c")])
    graph = build(source)
    graph.invoke({"request": "Engineer, Texas"}, cfg("brief"))
    final = graph.invoke(
        Command(resume={"role": "Civil Engineer", "location": "whole state"}), cfg("brief")
    )
    brief = final["brief"]
    notes = brief["run_notes"]
    assert brief["insufficient_data"] is True
    assert brief["postings_analysed"] == 12
    assert notes["fetch_attempts"] == 3
    assert notes["search_log"] == final["search_log"]
    assert [e["strategy"].split(":")[0] for e in notes["search_log"]] == ["initial", "retry 1", "retry 2"]
    assert [qa["answer"] for qa in notes["clarification"]] == ["Civil Engineer", "whole state"]
