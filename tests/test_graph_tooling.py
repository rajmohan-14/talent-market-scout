"""Model-driven tool calling inside the graph, its guardrails and fallbacks,
the no-results path, and the saved REAL Adzuna response run through the graph."""

import json
from pathlib import Path

from langchain_core.messages import AIMessage

from scout.evidence_check import find_evidence_problems
from scout.models.brief import MarketBrief
from scout.models.posting import JobPosting
from scout.sources.adzuna_client import FetchOutcome
from tests.graph_helpers import NOW, FakeToolModel, cfg, make_deps, make_graph, tool_call_reply

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "adzuna" / "in_data_analyst_bangalore_p1.json").read_text())


def run(graph, request, tid):
    graph.invoke({"request": request}, cfg(tid))
    return graph.get_state(cfg(tid)).values


# --- the model chooses the tool call ----------------------------------------

def test_model_tool_call_drives_the_search():
    model = FakeToolModel(lambda m: tool_call_reply(title="Data Analyst", location="Bangalore", country="in"))
    graph, client = make_graph([25], llm=model)
    state = run(graph, "Data Analyst, Bangalore", "m1")
    assert [t.name for t in model.bound_tools] == ["search_jobs"]  # the tool really was bound
    entry = state["search_log"][0]
    assert entry["chosen_by"] == "model" and entry["guardrail_notes"] == []
    assert client.calls[0][1]["what"] == "Data Analyst"
    prompt = json.loads(model.seen[0][1].content)
    assert prompt["plan"]["title"] == "Data Analyst" and prompt["plan"]["country"] == "in"


def test_model_may_reword_title_but_not_change_market_or_budget():
    model = FakeToolModel(lambda m: tool_call_reply(title="Business Data Analyst", location="Mumbai",
                                                    country="in", max_days_old=7, results_per_page=10))
    graph, client = make_graph([25], llm=model)
    state = run(graph, "Data Analyst, Bangalore", "m2")
    params = client.calls[0][1]
    assert params == {"what": "Business Data Analyst", "where": "Bangalore", "results_per_page": 50, "max_days_old": 30}
    notes = state["search_log"][0]["guardrail_notes"]
    assert any("reworded title" in n for n in notes)
    assert any("location='Mumbai'; kept plan value 'Bangalore'" in n for n in notes)
    assert any("max_days_old=7" in n for n in notes) and any("results_per_page=10" in n for n in notes)


def test_only_the_first_of_several_tool_calls_is_executed():
    first = {"title": "Data Analyst", "location": "Bangalore", "country": "in"}
    second = {"title": "BI Analyst", "location": "Bangalore", "country": "in"}
    reply = AIMessage(content="", tool_calls=[
        {"name": "search_jobs", "args": first, "id": "a", "type": "tool_call"},
        {"name": "search_jobs", "args": second, "id": "b", "type": "tool_call"}])
    graph, client = make_graph([25], llm=FakeToolModel(lambda m: reply))
    state = run(graph, "Data Analyst, Bangalore", "m3")
    assert len(client.calls) == 1
    assert "model made 2 calls; only the first was used" in state["search_log"][0]["guardrail_notes"]


def test_fallbacks_when_model_fails():
    def boom(m):
        raise TimeoutError("groq timed out")
    cases = {
        "error": (FakeToolModel(boom), "plan (model error: TimeoutError)"),
        "no call": (FakeToolModel(lambda m: AIMessage(content="Here are some jobs!")), "plan (model made no search_jobs call)"),
        "bad args": (FakeToolModel(lambda m: tool_call_reply(title="", country="zz")), "plan (model arguments invalid: ValidationError)"),
    }
    for name, (model, expected) in cases.items():
        graph, client = make_graph([25], llm=model)
        state = run(graph, "Data Analyst, Bangalore", f"f-{name}")
        assert state["search_log"][0]["chosen_by"] == expected, name
        assert client.calls[0][1]["what"] == "Data Analyst", name  # planned arguments used
        assert state["brief"] is not None, name  # the run still completes


# --- errors and empty results ------------------------------------------------

def test_no_postings_gives_a_no_results_report_not_an_invented_brief():
    graph, client = make_graph([0, 0, 0])
    state = run(graph, "Senior Data Analyst, Bangalore", "empty")
    assert state["brief"] is None and len(client.calls) == 3
    md = state["report_markdown"]
    assert "No brief could be produced" in md and "3 search attempt(s)" in md
    assert "Median" not in md and "Hiring outlook" not in md


def test_tool_error_is_logged_and_run_continues():
    deps, client = make_deps([25])
    client.search = lambda country, params, use_cache=True: FetchOutcome(
        None, False, None, 1, "Adzuna rate limit hit (HTTP 429); not retried to protect the call budget")
    from scout.graph import build_graph
    graph = build_graph(deps)
    state = run(graph, "Data Analyst, Bangalore", "err")
    assert all("429" in e["errors"][0] for e in state["search_log"][:2])
    assert state["brief"] is None and "429" in state["report_markdown"]


# --- every insight traceable --------------------------------------------------

def test_brief_from_graph_is_valid_and_evidence_checked():
    graph, _ = make_graph([25])
    state = run(graph, "Data Analyst, Bangalore", "ev")
    brief = MarketBrief.model_validate(state["brief"])
    postings = [JobPosting.model_validate(p) for p in state["postings"]]
    assert find_evidence_problems(brief, postings) == []
    for ins in brief.insights:
        assert ins.supporting_posting_ids and ins.confidence in ("High", "Medium", "Low")
    assert brief.data_origin == "synthetic_fixture"


def test_skills_only_from_text_actually_in_snippets():
    graph, _ = make_graph([25])
    state = run(graph, "Data Analyst, Bangalore", "sk")
    for p in state["postings"]:
        for skill in p["skills_raw"]:
            assert skill in p["description"]


# --- the saved REAL Adzuna response through the whole graph --------------------

def test_real_adzuna_fixture_through_the_graph():
    deps, client = make_deps()
    client.search = lambda country, params, use_cache=True: FetchOutcome(FIXTURE, True, "2026-12-12T11:23:00+00:00", 0)
    from scout.graph import build_graph
    graph = build_graph(deps)
    state = run(graph, "Data Analyst, Bangalore", "real")
    log = state["search_log"]
    assert log[0]["fetched"] == 10 and log[0]["cache_hit"] is True and log[0]["api_calls"] == 0
    kept = [p["id"] for p in state["postings"]]
    assert all(p["created"] >= "2026-11-12" for p in state["postings"])  # 30-day rule held
    brief = MarketBrief.model_validate(state["brief"])
    assert set(brief.run_notes.analysed_posting_ids) == set(kept)
    assert find_evidence_problems(brief, [JobPosting.model_validate(p) for p in state["postings"]]) == []
    # All 4 salaried fixture postings are older than 30 days, so none survive the date check:
    # no salary statistics, and the India salary convention is (correctly) not cited.
    assert kept == ["5969568911", "5983734064", "5989783492", "5987239980"]
    assert brief.statistics.salary.groups == [] and brief.recommendations.salary_band is None
    assert not any("convention" in a for a in brief.run_notes.assumptions)
    assert log[0]["dropped_too_old"] == 6
    assert "utm_" not in state["report_markdown"] and "REDACTED" not in state["report_markdown"]


# ---- a response without a capture time is disclosed in the brief -------------------

def test_missing_capture_time_is_stated_in_the_brief_run_notes():
    from scout.graph import build_graph
    from scout.sources.adzuna_client import FetchOutcome
    from scout.sources.adzuna_tool import make_search_jobs_tool
    from tests.graph_helpers import cfg, make_deps, raw_job

    class NoCaptureTimeClient:
        def search(self, country, params):
            jobs = [raw_job(f"nc{i:02d}") for i in range(25)]
            return FetchOutcome({"count": 25, "results": jobs}, cache_hit=False, captured_at=None, api_calls=1)

    deps, _ = make_deps()
    deps.search_tool = make_search_jobs_tool(NoCaptureTimeClient(), deps.settings, now=NOW)
    graph = build_graph(deps)
    graph.invoke({"request": "Data Analyst, Bangalore"}, cfg("no-capture"))
    brief = graph.get_state(cfg("no-capture")).values["brief"]
    attempt = brief["run_notes"]["search_log"][0]
    assert "has no capture time" in attempt["window_note"]
    assert any("Attempt 1: the response has no capture time" in x for x in brief["run_notes"]["limitations"])
    # recency statistics use the same, disclosed reference, and the insight says "this run"
    assert brief["statistics"]["demand"]["as_of"].startswith(NOW.isoformat()[:19])
    assert any("Recency figures are measured from the run time" in x for x in brief["run_notes"]["limitations"])
    assert any("before this run" in i["statement"] for i in brief["insights"])
    assert not any("before the data was captured" in i["statement"] for i in brief["insights"])
