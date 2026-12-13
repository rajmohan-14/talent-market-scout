"""Long-term memory: preferences remembered across runs with a LangGraph Store."""

from __future__ import annotations

from langgraph.store.memory import InMemoryStore

from scout.graph import build_graph
from scout.memory import DEFAULT_USER, forget_preferences, load_preferences, namespace, open_store
from tests.graph_helpers import make_deps, raw_job


def graph_with(store, batches=(25,)):
    deps, client = make_deps(list(batches))
    return build_graph(deps, store=store), client


def run(graph, request, tid, user=None):
    conf = {"configurable": {"thread_id": tid, **({"user_id": user} if user else {})}}
    return graph.invoke({"request": request}, conf)


def notes(state):
    return " ".join(state.get("intake_notes", []))


def test_a_stated_currency_is_saved_and_used_by_a_later_run_that_omits_it():
    store = InMemoryStore()
    first = run(graph_with(store)[0], "Data Analyst, Bangalore | Currency: INR", "m1")
    assert first["currency"] == "INR" and "Saved for later runs: currency 'INR'" in notes(first)
    saved = load_preferences(store, DEFAULT_USER)["currency"]
    assert saved["value"] == "INR" and saved["from_request"] == "Data Analyst, Bangalore | Currency: INR"

    second = run(graph_with(store)[0], "Business Analyst, Mumbai", "m2")  # new graph, new thread, same store
    assert second["currency"] == "INR"
    assert "Currency 'INR' applied from your saved preferences" in notes(second)
    assert any("applied from your saved preferences" in a for a in second["brief"]["run_notes"]["assumptions"])
    # a remembered value is not re-saved as if it had been stated
    assert load_preferences(store, DEFAULT_USER)["currency"]["from_request"] == saved["from_request"]


def test_a_stated_value_always_wins_and_replaces_the_saved_one():
    store = InMemoryStore()
    run(graph_with(store)[0], "Data Analyst, Bangalore | Currency: INR", "w1")
    state = run(graph_with(store)[0], "Data Analyst, Bangalore | Currency: USD", "w2")
    assert state["currency"] == "USD" and "applied from your saved" not in notes(state)
    assert load_preferences(store, DEFAULT_USER)["currency"]["value"] == "USD"


def test_work_mode_is_remembered_but_never_overrides_a_conflict():
    store = InMemoryStore()
    run(graph_with(store)[0], "Data Analyst, Bangalore | Work mode: remote", "wm1")
    assert load_preferences(store, DEFAULT_USER)["work_mode"]["value"] == "remote"
    later = run(graph_with(store)[0], "Data Analyst, Pune", "wm2")
    assert later["work_mode"] == "remote" and "Work mode 'remote' applied from your saved preferences" in notes(later)
    # a request that states two work modes is a conflict: memory must not settle it; the user is asked
    graph = graph_with(store)[0]
    paused = run(graph, "Data Analyst, Pune, remote or on-site", "wm3")
    asked = graph.get_state({"configurable": {"thread_id": "wm3"}}).tasks[0].interrupts[0].value
    assert "work_mode" in [q["field"] for q in asked["questions"]]
    assert "applied from your saved preferences" not in notes(paused)


def test_nothing_inferred_is_saved():
    store = InMemoryStore()
    run(graph_with(store)[0], "Data Analyst, Bangalore", "inf")  # country inferred, no currency or work mode stated
    assert load_preferences(store, DEFAULT_USER) == {}


def test_preferences_are_kept_per_user():
    store = InMemoryStore()
    run(graph_with(store)[0], "Data Analyst, Bangalore | Currency: INR", "u1", user="raj")
    other = run(graph_with(store)[0], "Data Analyst, Pune", "u2", user="someone-else")
    assert other["currency"] is None and "saved preferences" not in notes(other)
    assert load_preferences(store, "raj")["currency"]["value"] == "INR"


def test_without_a_store_memory_is_off():
    state = run(graph_with(None)[0], "Data Analyst, Bangalore | Currency: INR", "off")
    assert state["currency"] == "INR" and "Saved for later runs" not in notes(state)


def test_forget_removes_every_preference():
    store = InMemoryStore()
    run(graph_with(store)[0], "Data Analyst, Bangalore | Work mode: remote | Currency: INR", "f1")
    assert forget_preferences(store) == 2 and load_preferences(store, DEFAULT_USER) == {}
    assert store.search(namespace(DEFAULT_USER)) == []


def test_sqlite_store_keeps_preferences_between_separate_runs(tmp_path):
    path = tmp_path / "memory.sqlite"
    with open_store(path) as store:  # first process
        run(graph_with(store)[0], "Data Analyst, Bangalore | Currency: INR", "p1")
    with open_store(path) as store:  # a later, separate process
        state = run(graph_with(store)[0], "Data Analyst, Pune", "p2")
    assert state["currency"] == "INR" and "applied from your saved preferences" in notes(state)


def test_brief_says_when_pay_is_not_in_the_preferred_currency():
    jobs = [raw_job(f"c{i:02d}", salary=(900000 + i * 10000, 1300000 + i * 10000)) for i in range(25)]
    state = run(graph_with(None, [jobs])[0], "Data Analyst, Bangalore | Currency: USD", "cur")
    lims = " ".join(state["brief"]["run_notes"]["limitations"])
    assert "Preferred currency is USD, but the employer-disclosed pay in these postings is in INR" in lims
    same = run(graph_with(None, [jobs])[0], "Data Analyst, Bangalore | Currency: INR", "cur2")
    assert "Preferred currency" not in " ".join(same["brief"]["run_notes"]["limitations"])
