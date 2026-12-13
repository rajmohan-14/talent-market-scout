"""Web API journeys against the REAL graph with a scripted Adzuna client (synthetic postings, no network)."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from scout.web.app import create_app
from scout.web.runs import MAX_ACTIVE_RUNS, RunManager
from tests.graph_helpers import make_deps, raw_job

SECRET = "sk-test-secret-value-123"


def sync(fn):  # run the graph inline so each request finishes deterministically
    fn()


def never(fn):  # leave runs "running" (for in-progress journeys)
    pass


def client_for(batches=(25,), executor=sync, deps_hook=None, make=None):
    clients = []

    def make_deps_fn():
        deps, scripted = make_deps(batches)
        if deps_hook:
            deps_hook(deps)
        clients.append(scripted)
        return deps, lambda: len(scripted.calls)

    manager = RunManager(make or make_deps_fn, executor=executor, secrets=lambda: [SECRET])
    status = lambda: {"credentials": {"adzuna": True, "groq": False}, "model": None,  # noqa: E731
                      "adzuna": {"remaining": 22, "reserve": 6, "per_run_cap": 0, "cache_only": True}}
    return TestClient(create_app(manager, status)), manager, clients


FORM = {"role": "Data Analyst", "location": "Bangalore"}


# --- journey 1: clear request goes straight through ---------------------------------------

def test_clear_request_runs_to_a_finished_brief_with_real_stages():
    api, manager, clients = client_for()
    r = api.post("/api/runs", json=FORM)
    assert r.status_code == 201
    run = api.get(f"/api/runs/{r.json()['thread_id']}").json()
    assert run["status"] == "done" and run["questions"] is None
    stages = {s["key"]: s["state"] for s in run["stages"]}
    assert stages == {"intake": "done", "clarification": "skipped", "planning": "done", "fetching": "done",
                      "analysis": "done", "report": "done"}
    assert run["search_attempts"][0]["fetched"] == 25 and run["search_attempts"][0]["new_unique"] == 25
    assert run["brief"]["run_notes"]["postings_analysed"] == 25
    assert run["adzuna_calls_this_run"] == len(clients[0].calls) == 1
    titles = [e["title"] for e in run["events"]]
    assert titles[0] == "Run started" and "Search attempt 1" in titles and titles[-1] == "Report written"
    planned = next(e for e in run["events"] if e["title"] == "Search planned")
    assert "title variants 'Data Analyst'" in planned["detail"] and "2 planned step(s)" in planned["detail"]
    plan = run["brief"]["run_notes"]["search_plan"]
    assert [s["location"] for s in plan["steps"]] == ["Bangalore", ""]


def test_exports_are_exactly_the_backend_output():
    api, manager, _ = client_for()
    tid = api.post("/api/runs", json=FORM).json()["thread_id"]
    values = manager.get(tid).graph.get_state({"configurable": {"thread_id": tid}}).values
    j = api.get(f"/api/runs/{tid}/report.json")
    assert j.status_code == 200 and j.text == json.dumps(values["brief"], indent=2, ensure_ascii=False)
    assert "attachment" in j.headers["content-disposition"]
    md = api.get(f"/api/runs/{tid}/report.md")
    assert md.status_code == 200 and md.text == values["report_markdown"]


def test_postings_view_has_metadata_only_and_supports_links():
    api, _, _ = client_for()
    tid = api.post("/api/runs", json=FORM).json()["thread_id"]
    data = api.get(f"/api/runs/{tid}/postings").json()
    rows = data["postings"]
    assert len(rows) == 25 and "attribution" in data  # None for synthetic data; "Jobs by Adzuna..." for live
    assert set(rows[0]) == {"id", "title", "employer", "location", "created", "source_url", "salary",
                            "skills_found_in_snippet", "status", "supports"}
    assert "Synthetic snippet" not in json.dumps(data)  # no descriptions
    assert any("I1" in r["supports"] for r in rows)


# --- journey 2: ambiguous request pauses, answers resume the SAME thread -------------------

def test_ambiguous_request_pauses_with_real_questions_and_resumes_same_thread():
    api, manager, clients = client_for()
    r = api.post("/api/runs", json={"role": "Engineer", "location": "Texas"}).json()
    tid = r["thread_id"]
    assert r["status"] == "needs_input"
    fields = [q["field"] for q in r["questions"]["questions"]]
    assert fields == ["role", "location"] and r["questions"]["round"] == 1
    assert {s["key"]: s["state"] for s in r["stages"]}["clarification"] == "waiting"
    assert clients[0].calls == []  # nothing fetched before the answers

    done = api.post(f"/api/runs/{tid}/answers",
                    json={"answers": {"role": "Software Engineer", "location": "Whole state of Texas"}}).json()
    assert done["thread_id"] == tid and done["status"] == "done"
    assert {s["key"]: s["state"] for s in done["stages"]}["clarification"] == "done"
    state = manager.get(tid).graph.get_state({"configurable": {"thread_id": tid}}).values
    assert state["role"] == "Software Engineer" and state["location"] == "Texas"
    assert [qa["answer"] for qa in state["clarification_answers"]] == ["Software Engineer", "Whole state of Texas"]
    assert done["answered_rounds"][0]["answers"]["role"] == "Software Engineer"
    assert clients[0].calls[0][1]["what"] == "Software Engineer"


def test_vague_answer_asks_again_on_the_same_thread():
    api, _, _ = client_for()
    tid = api.post("/api/runs", json={"role": "Engineer", "location": "Texas"}).json()["thread_id"]
    again = api.post(f"/api/runs/{tid}/answers", json={"answers": {"role": "not sure", "location": "Austin"}}).json()
    assert again["status"] == "needs_input" and again["questions"]["round"] == 2
    assert [q["field"] for q in again["questions"]["questions"]] == ["role"]


def test_answering_a_run_that_is_not_paused_is_refused():
    api, _, _ = client_for()
    tid = api.post("/api/runs", json=FORM).json()["thread_id"]
    r = api.post(f"/api/runs/{tid}/answers", json={"answers": {"role": "x"}})
    assert r.status_code == 409 and "not waiting for answers" in r.json()["detail"]


def test_unexpected_answer_fields_are_rejected():
    api, _, _ = client_for()
    tid = api.post("/api/runs", json={"role": "Engineer", "location": "Texas"}).json()["thread_id"]
    r = api.post(f"/api/runs/{tid}/answers", json={"answers": {"salary": "lots"}})
    assert r.status_code == 422 and "salary" in r.json()["detail"]


def test_unknown_or_expired_run_is_404_with_an_explanation():
    api, _, _ = client_for()
    for path in ("", "/postings", "/report.json", "/report.md"):
        r = api.get(f"/api/runs/web-doesnotexist{path}")
        assert r.status_code == 404 and "restarts" in r.json()["detail"]
    assert api.post("/api/runs/web-doesnotexist/answers", json={"answers": {}}).status_code == 404


# --- optional details reach the intake as request text ------------------------------------

def test_optional_details_are_interpreted_by_the_existing_intake():
    api, manager, clients = client_for()
    r = api.post("/api/runs", json={**FORM, "seniority": "senior", "work_mode": "remote", "currency": "inr"}).json()
    assert r["request"] == "Data Analyst, Bangalore | Seniority: senior | Work mode: remote | Currency: INR"
    state = manager.get(r["thread_id"]).graph.get_state({"configurable": {"thread_id": r["thread_id"]}}).values
    assert (state["seniority"], state["work_mode"], state["currency"]) == ("senior", "remote", "INR")
    assert clients[0].calls[0][1]["what"] == "Senior Data Analyst"


@pytest.mark.parametrize("body,needle", [
    ({"role": "D", "location": "Bangalore"}, "at least 2"),
    ({"role": "Data Analyst", "location": ""}, "at least 2"),
    ({"role": "Data Analyst, Bangalore", "location": "Bangalore"}, "only the job title"),
    ({"role": "Data | Analyst", "location": "Bangalore"}, "not allowed"),
    ({"role": "<script>", "location": "Bangalore"}, "not allowed"),
    ({**FORM, "currency": "XYZ"}, "unsupported currency"),
    ({**FORM, "work_mode": "moon"}, "remote"),
    ({**FORM, "seniority": "wizard"}, "senior"),
    ({"role": "x" * 81, "location": "Bangalore"}, "at most 80"),
])
def test_invalid_input_is_rejected_with_a_reason(body, needle):
    api, _, clients = client_for()
    r = api.post("/api/runs", json=body)
    assert r.status_code == 422 and needle in json.dumps(r.json())
    assert clients == []  # nothing was started


def test_seniority_conflicting_with_the_role_text_is_rejected():
    api, _, _ = client_for()
    r = api.post("/api/runs", json={"role": "Junior Data Analyst", "location": "Bangalore", "seniority": "senior"})
    assert r.status_code == 422 and "junior" in r.json()["detail"]


# --- failures --------------------------------------------------------------------------

def test_a_crash_inside_the_graph_becomes_an_error_state_with_secrets_redacted():
    def boom(deps):
        def explode(*a, **k):
            raise RuntimeError(f"upstream failed with key {SECRET}")
        deps.search_tool = type("T", (), {"name": "search_jobs", "invoke": staticmethod(explode)})()
    api, _, _ = client_for(deps_hook=boom)
    r = api.post("/api/runs", json=FORM).json()
    run = api.get(f"/api/runs/{r['thread_id']}").json()
    assert run["status"] == "error" and SECRET not in json.dumps(run) and "[redacted]" in run["error"]
    assert {s["key"]: s["state"] for s in run["stages"]}["fetching"] == "failed"  # where it actually stopped
    assert api.get(f"/api/runs/{r['thread_id']}/report.md").status_code == 409


def test_missing_credentials_are_reported_before_anything_starts():
    def make():
        raise RuntimeError("ADZUNA_APP_ID / ADZUNA_APP_KEY not set (see .env.example).")
    api, _, _ = client_for(make=make)
    r = api.post("/api/runs", json=FORM)
    assert r.status_code == 503 and "ADZUNA_APP_ID" in r.json()["detail"]


def test_no_postings_gives_no_results_status_and_markdown_only():
    api, _, _ = client_for(batches=([], [], []))
    tid = api.post("/api/runs", json=FORM).json()["thread_id"]
    run = api.get(f"/api/runs/{tid}").json()
    assert run["status"] == "no_results" and run["brief"] is None and run["has_report"]
    assert len(run["search_attempts"]) == 3  # one fetch + two broadened retries
    assert api.get(f"/api/runs/{tid}/report.json").status_code == 404
    assert api.get(f"/api/runs/{tid}/report.md").status_code == 200


def test_in_progress_run_has_no_report_yet_and_concurrent_runs_are_capped():
    api, _, _ = client_for(executor=never)
    tids = [api.post("/api/runs", json=FORM).json()["thread_id"] for _ in range(MAX_ACTIVE_RUNS)]
    run = api.get(f"/api/runs/{tids[0]}").json()
    assert run["status"] == "running" and run["stages"][0]["state"] == "active"
    assert api.get(f"/api/runs/{tids[0]}/report.json").status_code == 409
    assert api.get(f"/api/runs/{tids[0]}/postings").status_code == 409
    r = api.post("/api/runs", json=FORM)
    assert r.status_code == 429


def test_default_background_executor_finishes_the_run():
    api, _, _ = client_for(executor=None)
    tid = api.post("/api/runs", json=FORM).json()["thread_id"]
    for _ in range(200):
        status = api.get(f"/api/runs/{tid}").json()["status"]
        if status != "running":
            break
        time.sleep(0.02)
    assert status == "done"


# --- status and samples -------------------------------------------------------------------

def test_status_reports_configuration_without_secret_values():
    api, _, _ = client_for()
    s = api.get("/api/status").json()
    assert s["credentials"] == {"adzuna": True, "groq": False} and s["adzuna"]["cache_only"] is True


def test_samples_are_listed_and_clearly_labelled_as_examples():
    api, _, _ = client_for()
    listing = api.get("/api/samples").json()
    assert {s["name"] for s in listing["samples"]} == {"data-analyst-bangalore", "engineer-texas"}
    assert "Example" in listing["label"]
    texas = api.get("/api/samples/engineer-texas").json()
    assert texas["label"].startswith("Example") and "not a live result" in texas["label"]
    assert texas["brief"]["run_notes"]["postings_analysed"] == 50
    assert len(texas["clarifying_questions_and_answers"]) == 2
    from scout.web.app import SAMPLES
    dl = api.get("/api/samples/engineer-texas/brief.md")
    assert dl.status_code == 200 and dl.text == (SAMPLES / "engineer-texas" / "brief.md").read_text()


@pytest.mark.parametrize("path", ["/api/samples/..%2F..%2Fetc", "/api/samples/nope", "/api/samples/engineer-texas/run.py",
                                  "/api/samples/..%2Fscout/brief.json"])
def test_sample_paths_are_whitelisted(path):
    api, _, _ = client_for()
    assert api.get(path).status_code in (404, 422)


def test_index_and_static_assets_are_served():
    api, _, _ = client_for()
    assert api.get("/").status_code == 200
    assert api.get("/static/index.html").status_code == 200


def test_raw_job_helper_is_synthetic():  # guard: these tests never touch real postings
    assert "Synthetic" in raw_job("x")["company"]["display_name"]


# --- second pause: approve or edit the search plan ------------------------------------------

def test_plan_review_pauses_before_fetching_then_approval_resumes_the_same_thread():
    api, manager, clients = client_for()
    r = api.post("/api/runs", json={**FORM, "review_plan": True}).json()
    tid = r["thread_id"]
    assert r["status"] == "needs_input" and r["questions"]["kind"] == "plan_review"
    assert r["questions"]["current"] == {"title": "Data Analyst", "location": "Bangalore"}
    stages = {s["key"]: s["state"] for s in r["stages"]}
    assert stages["planning"] == "waiting" and stages["clarification"] == "skipped" and stages["fetching"] == "pending"
    assert clients[0].calls == []
    done = api.post(f"/api/runs/{tid}/answers", json={"answers": {"action": "approve"}}).json()
    assert done["thread_id"] == tid and done["status"] == "done" and done["plan_decisions"] == [{"action": "approve"}]
    assert {s["key"]: s["state"] for s in done["stages"]}["planning"] == "done"
    assert done["brief"]["run_notes"]["plan_reviews"][0]["decision"] == "approved"
    assert "Plan approved" in [e["title"] for e in done["events"]]


def test_plan_edit_is_validated_then_applied():
    api, manager, clients = client_for()
    tid = api.post("/api/runs", json={**FORM, "review_plan": True}).json()["thread_id"]
    bad = api.post(f"/api/runs/{tid}/answers", json={"answers": {"action": "edit", "title": "X"}})
    assert bad.status_code == 422 and "2-80" in bad.json()["detail"]
    extra = api.post(f"/api/runs/{tid}/answers", json={"answers": {"action": "edit", "salary": "1"}})
    assert extra.status_code == 422 and "salary" in extra.json()["detail"]
    assert api.get(f"/api/runs/{tid}").json()["status"] == "needs_input"  # still paused after refusals
    done = api.post(f"/api/runs/{tid}/answers",
                    json={"answers": {"action": "edit", "title": "BI Analyst", "location": ""}}).json()
    assert done["status"] == "done" and clients[0].calls[0][1]["what"] == "BI Analyst"
    assert "where" not in clients[0].calls[0][1]  # whole country
    assert done["brief"]["role"] == "BI Analyst"
    assert done["brief"]["run_notes"]["plan_reviews"][0]["decision"] == "edited"


def test_ambiguous_request_with_review_pauses_twice_on_one_thread():
    api, _, clients = client_for()
    r = api.post("/api/runs", json={"role": "Engineer", "location": "Texas", "review_plan": True}).json()
    tid = r["thread_id"]
    assert r["questions"].get("kind") != "plan_review" and {s["key"]: s["state"] for s in r["stages"]}["clarification"] == "waiting"
    second = api.post(f"/api/runs/{tid}/answers",
                      json={"answers": {"role": "Software Engineer", "location": "Whole state of Texas"}}).json()
    assert second["status"] == "needs_input" and second["questions"]["kind"] == "plan_review"
    stages = {s["key"]: s["state"] for s in second["stages"]}
    assert stages["clarification"] == "done" and stages["planning"] == "waiting"
    done = api.post(f"/api/runs/{tid}/answers", json={"answers": {"action": "approve"}}).json()
    assert done["status"] == "done" and done["thread_id"] == tid and len(done["answered_rounds"]) == 1
    assert clients[0].calls[0][1]["what"] == "Software Engineer"


# --- long-term memory (LangGraph Store) through the API ------------------------------------

def test_preferences_are_remembered_across_runs_and_can_be_forgotten():
    from langgraph.store.memory import InMemoryStore
    store = InMemoryStore()

    def make():
        deps, scripted = make_deps((25,))
        return deps, lambda: len(scripted.calls)
    manager = RunManager(make, executor=sync, store=store)
    api = TestClient(create_app(manager, lambda: {}))
    assert api.get("/api/preferences").json() == {"memory": True, "user": "local-user", "preferences": {}}
    api.post("/api/runs", json={**FORM, "currency": "INR"})
    prefs = api.get("/api/preferences").json()["preferences"]
    assert prefs["currency"]["value"] == "INR"
    later = api.post("/api/runs", json={"role": "Business Analyst", "location": "Mumbai"}).json()
    assert any("applied from your saved preferences" in a for a in later["brief"]["run_notes"]["assumptions"])
    assert api.delete("/api/preferences").json() == {"removed": 1}
    assert api.get("/api/preferences").json()["preferences"] == {}


def test_preferences_endpoints_when_memory_is_off():
    api, _, _ = client_for()
    assert api.get("/api/preferences").json() == {"memory": False, "preferences": {}}
    assert api.delete("/api/preferences").status_code == 409
