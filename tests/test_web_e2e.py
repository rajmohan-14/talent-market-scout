"""Browser journeys through the real dashboard, API and graph (headless Chrome via Playwright).

The backend is the real app and graph with a scripted Adzuna client serving SYNTHETIC postings,
so no network or API budget is used. Skipped when Playwright or Chrome is not installed.
"""

from __future__ import annotations

import os
import shutil
import socket
import threading
import time

import pytest

playwright = pytest.importorskip("playwright.sync_api")
CHROME = os.environ.get("CHROME_PATH") or shutil.which("google-chrome") or shutil.which("chromium")
if not CHROME:
    pytest.skip("Chrome not available", allow_module_level=True)

import uvicorn  # noqa: E402

from scout.web.app import create_app  # noqa: E402
from scout.web.runs import RunManager  # noqa: E402
from tests.graph_helpers import make_deps, raw_job  # noqa: E402

SHOTS = os.environ.get("UI_SHOTS")  # set to a folder to save screenshots for review


def synthetic_jobs(title="Data Analyst"):
    jobs = []
    for i in range(30):
        salary = (900000 + i * 20000, 1400000 + i * 25000) if i % 4 == 0 else None
        jobs.append(raw_job(f"s{i:02d}", title=title, salary=salary,
                            company={"display_name": f"Employer {i % 9} (Synthetic)"},
                            description=["SQL and Python, dashboards in Power BI…", "Tableau, SQL, Excel reporting…",
                                         "Python, Airflow and AWS pipelines…", "Stakeholder updates…"][i % 4]))
    return jobs


class SlowTool:
    """Delays each search a little so the 'running' state is observable in the browser."""

    def __init__(self, tool, delay):
        self.tool, self.delay, self.name = tool, delay, tool.name

    def invoke(self, *a, **k):
        time.sleep(self.delay)
        return self.tool.invoke(*a, **k)


class TitleFollowingClient:
    """Like Adzuna, returns postings whose titles match the query (first call only; later calls empty)."""

    def __init__(self):
        self.calls = []

    def search(self, country, params, use_cache=True):
        from scout.sources.adzuna_client import FetchOutcome
        from tests.graph_helpers import NOW
        jobs = synthetic_jobs(params.get("what", "Data Analyst")) if not self.calls else []
        self.calls.append((country, dict(params)))
        return FetchOutcome(data={"count": 640, "results": jobs}, cache_hit=False,
                            captured_at=NOW.isoformat(), api_calls=1)


def make_manager(fail=False, store=None):
    def make():
        from scout.sources.adzuna_tool import make_search_jobs_tool
        from tests.graph_helpers import NOW
        deps, _ = make_deps()
        scripted = TitleFollowingClient()
        deps.search_tool = SlowTool(make_search_jobs_tool(scripted, deps.settings, now=NOW), 0.6)
        if fail:
            def boom(*a, **k):
                raise RuntimeError("Adzuna request timed out after 15s")
            deps.search_tool.invoke = boom
        return deps, lambda: len(scripted.calls)
    return RunManager(make, store=store)


def status():
    return {"credentials": {"adzuna": True, "groq": True}, "model": "scripted (test)", "fallback_model": None,
            "adzuna": {"remaining": 22, "reserve": 6, "per_run_cap": 0, "reserve_allowed": False, "cache_only": True}}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(app):
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return server, f"http://127.0.0.1:{port}"


@pytest.fixture(scope="module")
def base_url():
    server, url = serve(create_app(make_manager(), status))
    yield url
    server.should_exit = True


@pytest.fixture(scope="module")
def failing_url():
    server, url = serve(create_app(make_manager(fail=True), status))
    yield url
    server.should_exit = True


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        yield b
        b.close()


@pytest.fixture
def page(browser):
    ctx = browser.new_context(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
    pg = ctx.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    # JS errors fail the test; "Failed to load resource" lines are the expected 4xx answers some journeys trigger
    pg.on("console", lambda m: errors.append(m.text)
          if m.type == "error" and not m.text.startswith("Failed to load resource") else None)
    yield pg
    ctx.close()
    assert errors == [], f"browser errors: {errors}"


def shot(page, name, full=True):
    if SHOTS:
        os.makedirs(SHOTS, exist_ok=True)
        page.screenshot(path=os.path.join(SHOTS, f"{name}.png"), full_page=full)


# --- journeys ---------------------------------------------------------------------------

def test_clear_request_shows_progress_then_a_dashboard_with_evidence_and_exports(page, base_url):
    page.goto(base_url)
    shot(page, "01-empty", full=False)
    page.fill("#role", "Data Analyst")
    page.fill("#location", "Bangalore")
    page.uncheck("#review_plan")
    page.click("#start-btn")
    page.wait_for_selector(".stage.is-active")  # real running state, from the polled run record
    assert page.is_disabled("#start-btn")
    shot(page, "02-running", full=False)
    page.wait_for_selector(".result-title", timeout=20000)
    assert page.inner_text(".result-title").replace(" ", "") == "DataAnalyst·Bangalore"
    assert page.locator(".stage.is-done").count() == 5 and page.locator(".stage.is-skipped").count() == 1
    assert "30" in page.inner_text(".kpi >> nth=0")  # postings analysed, from the brief
    page.wait_for_selector("#postings-rows tr")
    assert page.locator("#postings-rows tr").count() == 10  # first page
    page.click("#postings-more")
    assert page.locator("#postings-rows tr").count() == 30
    page.fill("#postings-filter", "Employer 3")
    assert 0 < page.locator("#postings-rows tr").count() < 30
    page.fill("#postings-filter", "")
    shot(page, "03-dashboard")

    # evidence drawer for the first insight lists the real supporting postings
    page.click('[data-ev="insight"] >> nth=0')
    page.wait_for_selector("#drawer:not([hidden]) .ev")
    assert page.locator("#drawer .ev").count() == 30
    assert "Synthetic" in page.inner_text("#drawer .ev >> nth=0")
    shot(page, "04-evidence", full=False)
    page.keyboard.press("Escape")
    assert page.is_hidden("#drawer")

    # skill bar -> its postings; tooltip shows text only
    page.hover('[data-ev="skill"] >> nth=0')
    assert page.is_visible("#tooltip")
    page.click('[data-ev="skill"] >> nth=0')
    page.wait_for_selector("#drawer:not([hidden])")
    page.click("#drawer-close")

    # exports are the backend's files
    run_id = page.evaluate("location.hash").split("=", 1)[1]
    with page.expect_download() as dl:
        page.click('[data-export="json"]')
    body = open(dl.value.path()).read()
    assert body == page.request.get(f"{base_url}/api/runs/{run_id}/report.json").text()
    with page.expect_download() as dl:
        page.click('[data-export="md"]')
    assert open(dl.value.path()).read() == page.request.get(f"{base_url}/api/runs/{run_id}/report.md").text()


def test_ambiguous_request_pauses_for_answers_and_resumes_the_same_thread(page, base_url):
    page.goto(base_url)
    page.fill("#role", "Engineer")
    page.fill("#location", "Texas")
    page.uncheck("#review_plan")
    page.click("#start-btn")
    page.wait_for_selector("#clarify-form")
    run_id = page.evaluate("location.hash").split("=", 1)[1]
    labels = page.locator(".question label").all_inner_texts()
    assert len(labels) == 2 and "Engineer" in labels[0] and "Texas" in labels[1]
    assert page.locator(".stage.is-waiting").count() == 1
    shot(page, "05-clarify", full=False)
    page.fill("#ans-0", "Software Engineer")
    page.fill("#ans-1", "Whole state of Texas")
    page.click("#clarify-submit")
    page.wait_for_selector(".result-title", timeout=20000)
    assert page.evaluate("location.hash").split("=", 1)[1] == run_id  # same thread throughout
    assert "Software Engineer" in page.inner_text(".result-title")
    notes = page.inner_text(".notes")
    assert "Software Engineer" in notes and "Whole state of Texas" in notes
    page.click(".notes summary:has-text('Search plan')")
    plan = page.inner_text(".notes")
    assert "drafted before fetching" in plan and "Step 1" in plan and "Texas" in plan


def test_client_and_server_validation_messages(page, base_url):
    page.goto(base_url)
    page.click("#start-btn")
    assert "job title" in page.inner_text("#role-error") and page.inner_text("#location-error")
    page.fill("#role", "Data Analyst, Bangalore")
    page.fill("#location", "Bangalore")
    page.uncheck("#review_plan")
    page.click("#start-btn")
    assert "only the job title" in page.inner_text("#role-error")
    page.fill("#role", "Junior Data Analyst")
    page.click("summary")
    page.select_option("#seniority", "senior")
    page.click("#start-btn")
    page.wait_for_selector("#form-error:not(:empty)")
    assert "junior" in page.inner_text("#form-error")  # server-side rule, shown in the form


def test_failed_run_shows_where_it_stopped_and_offers_a_restart(page, failing_url):
    page.goto(failing_url)
    page.fill("#role", "Data Analyst")
    page.fill("#location", "Bangalore")
    page.uncheck("#review_plan")
    page.click("#start-btn")
    page.wait_for_selector(".banner.is-error", timeout=20000)
    assert "timed out" in page.inner_text(".banner.is-error")
    assert page.locator(".stage.is-failed").count() == 1
    page.click('[data-action="reset"]')
    assert page.is_visible("#empty-state") and not page.is_disabled("#start-btn")


def test_unknown_run_link_is_explained(page, base_url):
    page.goto(f"{base_url}/#run=web-gone")
    page.wait_for_selector(".banner.is-error")
    assert "no longer available" in page.inner_text(".banner.is-error")


def test_examples_are_labelled_and_render_the_committed_samples(page, base_url):
    page.goto(f"{base_url}/#examples")
    page.wait_for_selector(".example-flag")
    assert "not a live result" in page.inner_text(".example-flag")
    page.click('[data-sample="engineer-texas"]')
    page.wait_for_function("document.querySelector('.result-title')?.innerText.includes('Software Engineer')")
    assert "50" in page.inner_text(".kpi >> nth=0")
    page.wait_for_selector("#postings-rows tr")
    shot(page, "06-example-texas")
    href = page.get_attribute('[data-export="md"]', "href")
    assert href == "/api/samples/engineer-texas/brief.md"


def test_mobile_layout_has_no_horizontal_overflow(browser, base_url):
    ctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2)
    page = ctx.new_page()
    page.goto(f"{base_url}/#examples")
    page.wait_for_selector(".result-title")
    page.wait_for_selector("#postings-rows tr")
    overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    shot(page, "07-mobile-example")
    assert page.is_hidden(".rail")  # examples view shows only the example on a phone
    page.goto(base_url)
    shot(page, "08-mobile-empty", full=False)
    page.fill("#role", "Data Analyst")
    page.fill("#location", "Bangalore")
    page.uncheck("#review_plan")
    page.click("#start-btn")
    page.wait_for_selector("#postings-rows tr", timeout=20000)
    overflow_live = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    height = page.evaluate("document.documentElement.scrollHeight")
    shot(page, "09-mobile-dashboard")
    ctx.close()
    assert overflow <= 0 and overflow_live <= 0
    assert height < 9000  # stacked insights + paginated postings keep the page readable


# --- routing: the URL hash decides the view (direct edits, back/forward) ---------------------

def visible_view(page):
    return "examples" if page.is_visible("#view-examples") else "research" if page.is_visible("#view-research") else None


def test_direct_hash_changes_in_an_open_tab_switch_views(page, base_url):
    page.goto(base_url)
    page.wait_for_selector("#empty-state")
    page.evaluate("location.hash = 'examples'")
    page.wait_for_selector(".example-flag")
    assert visible_view(page) == "examples" and page.get_attribute("#tab-examples", "aria-selected") == "true"
    page.evaluate("location.hash = 'research'")
    page.wait_for_selector("#empty-state")
    assert visible_view(page) == "research" and page.get_attribute("#tab-research", "aria-selected") == "true"


def test_back_and_forward_move_between_research_and_examples(page, base_url):
    page.goto(base_url)
    page.wait_for_selector("#empty-state")
    page.click("#tab-examples")
    page.wait_for_selector(".example-flag")
    assert page.evaluate("location.hash") == "#examples"
    page.go_back()
    page.wait_for_selector("#empty-state")
    assert visible_view(page) == "research"
    page.go_forward()
    page.wait_for_selector(".example-flag")
    assert visible_view(page) == "examples"
    page.click("#tab-research")
    page.wait_for_selector("#empty-state")  # the view follows the hashchange event
    assert page.evaluate("location.hash") == "#research" and visible_view(page) == "research"
    page.go_back()
    page.wait_for_selector(".example-flag")
    assert page.evaluate("location.hash") == "#examples" and visible_view(page) == "examples"


def test_empty_state_shortcut_adds_a_history_entry(page, base_url):
    page.goto(base_url)
    page.click("[data-goto=examples]")
    page.wait_for_selector(".example-flag")
    page.go_back()
    page.wait_for_selector("#empty-state")
    assert visible_view(page) == "research"


def test_back_from_examples_returns_to_the_same_run_without_starting_another(page, base_url):
    page.goto(base_url)
    page.fill("#role", "Data Analyst")
    page.fill("#location", "Bangalore")
    page.uncheck("#review_plan")
    page.click("#start-btn")
    page.wait_for_selector(".result-title", timeout=20000)
    run_hash = page.evaluate("location.hash")
    starts = []
    page.on("request", lambda r: starts.append(r.url) if r.method == "POST" and r.url.endswith("/api/runs") else None)
    page.click("#tab-examples")
    page.wait_for_selector(".example-flag")
    page.go_back()
    page.wait_for_function(f"location.hash === {run_hash!r}")
    page.wait_for_selector("#view-research .result-title")
    assert visible_view(page) == "research" and "Bangalore" in page.inner_text("#result-slot .result-title")
    page.go_forward()
    page.wait_for_selector(".example-flag")
    page.click("#tab-research")  # the Research tab returns to the run, not an empty form
    assert page.evaluate("location.hash") == run_hash
    page.wait_for_selector("#result-slot .result-title")
    assert starts == []  # navigation never starts a new run


def test_unknown_run_hash_typed_into_an_open_tab_is_explained(page, base_url):
    page.goto(base_url)
    page.wait_for_selector("#empty-state")
    page.evaluate("location.hash = 'run=web-gone'")
    page.wait_for_selector(".banner.is-error")
    assert "no longer available" in page.inner_text(".banner.is-error")


def test_plan_review_is_on_by_default_and_supports_approve_and_edit(page, base_url):
    page.goto(base_url)
    assert page.is_checked("#review_plan")
    page.fill("#role", "Senior Data Analyst")
    page.fill("#location", "Bangalore")
    page.click("#start-btn")
    page.wait_for_selector(".plan-steps")
    run_hash = page.evaluate("location.hash")
    assert page.locator(".plan-steps li").count() == 3
    assert page.locator(".stage.is-waiting .stage-label").inner_text() == "Search plan"
    shot(page, "10-plan-review", full=False)
    page.click("#plan-edit-btn")
    page.fill("#plan-title", "X")
    page.click("#clarify-submit")
    assert "2 characters" in page.inner_text("#clarify-error")  # checked in the browser first
    page.fill("#plan-title", "BI Analyst")
    page.fill("#plan-location", "")
    page.click("#clarify-submit")
    page.wait_for_selector(".result-title", timeout=20000)
    assert page.evaluate("location.hash") == run_hash  # same thread
    assert "BI Analyst" in page.inner_text(".result-title")
    page.click(".notes summary:has-text('Search plan')")
    assert "plan edited by the user" in page.inner_text(".notes")


def test_plan_review_approve_goes_straight_to_the_brief(page, base_url):
    page.goto(base_url)
    page.fill("#role", "Data Analyst")
    page.fill("#location", "Bangalore")
    page.click("#start-btn")
    page.wait_for_selector(".plan-steps")
    page.click("#clarify-submit")  # "Approve and fetch"
    page.wait_for_selector(".result-title", timeout=20000)
    assert page.locator(".stage.is-done").count() == 5


def test_remembered_currency_is_shown_and_can_be_forgotten(page):
    from langgraph.store.memory import InMemoryStore
    server, url = serve(create_app(make_manager(store=InMemoryStore()), status))
    try:
        page.goto(url)
        assert page.is_hidden("#memory")  # nothing remembered yet
        page.fill("#role", "Data Analyst")
        page.fill("#location", "Bangalore")
        page.click("summary")
        page.fill("#currency", "INR")
        page.uncheck("#review_plan")
        page.click("#start-btn")
        page.wait_for_selector(".result-title", timeout=20000)
        page.wait_for_selector("#memory:not([hidden])")
        assert "currency INR" in page.inner_text("#memory")
        page.click("#forget-btn")
        page.wait_for_selector("#memory", state="hidden")
    finally:
        server.should_exit = True
