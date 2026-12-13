"""The search plan is drafted in full before fetching (title variants, locations, dates, target),
and retries follow it step by step, with no extra API calls compared to the old behaviour."""

from __future__ import annotations

import pytest

from scout.config import Settings
from scout.models.brief import MarketBrief
from scout.nodes.search import broaden, plan_search
from scout.runner import start_run
from tests.graph_helpers import cfg, make_graph


def plan_for(role, location, seniority=None, settings=None):
    state = {"role": role, "location": location, "country": "in", "seniority": seniority}
    return plan_search(state, settings or Settings())["search_plan"]


def steps(plan):
    return [(s["titles"][0], s["location"]) for s in plan["steps"]]


@pytest.mark.parametrize("role,location,seniority,expected", [
    ("Senior Data Analyst", "Bangalore", None,
     [("Senior Data Analyst", "Bangalore"), ("Data Analyst", "Bangalore"), ("Data Analyst", "")]),
    ("Data Analyst", "Bangalore", "senior",  # seniority from the request text is added to the title
     [("Senior Data Analyst", "Bangalore"), ("Data Analyst", "Bangalore"), ("Data Analyst", "")]),
    ("Data Analyst", "Bangalore", None, [("Data Analyst", "Bangalore"), ("Data Analyst", "")]),
    ("Senior Data Analyst", "", None, [("Senior Data Analyst", ""), ("Data Analyst", "")]),
    ("Data Analyst", "", None, [("Data Analyst", "")]),
])
def test_plan_lists_every_step_up_front(role, location, seniority, expected):
    plan = plan_for(role, location, seniority)
    assert steps(plan) == expected
    assert plan["title_variants"] == list(dict.fromkeys(t for t, _ in expected))
    assert plan["locations"] == list(dict.fromkeys(loc for _, loc in expected))
    assert plan["max_days_old"] == 30 and plan["target_postings"] == 20
    assert (plan["titles"], plan["location"], plan["step"]) == ([expected[0][0]], expected[0][1], 0)


def test_plan_never_has_more_steps_than_allowed_retries():
    s = Settings()
    one_retry = s.model_copy(update={"search": s.search.model_copy(update={"max_broaden_retries": 1})})
    plan = plan_for("Senior Data Analyst", "Bangalore", settings=one_retry)
    assert steps(plan) == [("Senior Data Analyst", "Bangalore"), ("Data Analyst", "Bangalore")]


def test_broaden_moves_to_the_next_planned_step_then_stops():
    plan = plan_for("Senior Data Analyst", "Bangalore")
    state = {"search_plan": plan, "broaden_count": 0}
    seen = []
    for _ in range(3):
        out = broaden(state)
        state = {"search_plan": out["search_plan"], "broaden_count": out["broaden_count"]}
        p = state["search_plan"]
        seen.append((p.get("exhausted", False), p["titles"][0], p["location"], p["strategy"]))
    assert seen[0] == (False, "Data Analyst", "Bangalore", "retry 1: broader title 'Data Analyst' (seniority words removed)")
    assert seen[1] == (False, "Data Analyst", "", "retry 2: widened location from 'Bangalore' to the whole country")
    assert seen[2][0] is True and "nothing left to widen" in seen[2][3]
    assert state["search_plan"]["steps"] == plan["steps"]  # the plan itself never changes


def test_the_brief_shows_the_plan_and_the_attempts_follow_it():
    graph, client = make_graph([5, 5, 5])
    start_run(graph, "Senior Data Analyst, Bangalore", "plan-brief")
    state = graph.get_state(cfg("plan-brief")).values
    brief = MarketBrief.model_validate(state["brief"])
    plan = brief.run_notes.search_plan
    assert plan.title_variants == ["Senior Data Analyst", "Data Analyst"]
    assert plan.locations == ["Bangalore", ""]
    assert [(s.title, s.location) for s in plan.steps] == [
        ("Senior Data Analyst", "Bangalore"), ("Data Analyst", "Bangalore"), ("Data Analyst", "")]
    # every attempt that ran is the planned step with the same number, and no extra request was made
    ran = [(a.titles[0], a.location) for a in brief.run_notes.search_log]
    assert ran == [(s.title, s.location) for s in plan.steps]
    assert len(client.calls) == 3
    md = state["report_markdown"]
    assert "Search plan (drafted before fetching)" in md and "title variants 'Senior Data Analyst' → 'Data Analyst'" in md
    assert md.index("Search plan (drafted") < md.index("**Search log:**")


def test_a_clear_run_with_enough_postings_uses_only_the_first_step():
    graph, client = make_graph([25])
    start_run(graph, "Data Analyst, Bangalore", "plan-enough")
    brief = MarketBrief.model_validate(graph.get_state(cfg("plan-enough")).values["brief"])
    assert len(brief.run_notes.search_plan.steps) == 2 and len(brief.run_notes.search_log) == 1
    assert len(client.calls) == 1
    assert "(no seniority words to drop, so one title)" in graph.get_state(cfg("plan-enough")).values["report_markdown"]


def test_no_results_report_also_shows_the_plan():
    graph, _ = make_graph([[], [], []])
    start_run(graph, "Data Analyst, Bangalore", "plan-empty")
    state = graph.get_state(cfg("plan-empty")).values
    assert state["brief"] is None and "Search plan (drafted before fetching)" in state["report_markdown"]


def test_briefs_without_a_plan_still_validate():  # e.g. the committed samples, made before this field existed
    from pathlib import Path

    from scout.report.markdown import render_markdown
    for name in ("data-analyst-bangalore", "engineer-texas"):
        d = Path("samples") / name
        b = MarketBrief.model_validate_json((d / "brief.json").read_text())
        assert b.run_notes.search_plan is None
        assert render_markdown(b).strip() == (d / "brief.md").read_text().strip()
