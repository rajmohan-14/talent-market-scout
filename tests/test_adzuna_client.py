"""Adzuna client + @tool, tested with httpx.MockTransport (no network, no real calls)."""

import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from scout.config import Settings
from scout.sources.adzuna_client import AdzunaClient, BudgetExceeded, CallBudget
from scout.sources.adzuna_tool import SearchJobsArgs, make_search_jobs_tool

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "adzuna" / "in_data_analyst_bangalore_p1.json").read_text())
APP_ID, APP_KEY = "TESTAPPID123", "TESTKEY_abcdef0123456789"
NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def make_client(tmp_path, handler, used=0, total=25, reserve=6, run_cap=3, retries=1, allow_reserve=False):
    ledger = tmp_path / "usage.log"
    ledger.write_text("".join(f"adzuna\t2026-12-12T00:00:00+00:00\tprior\n" for _ in range(used)))
    budget = CallBudget(ledger=ledger, total=total, reserve=reserve, run_cap=run_cap, allow_reserve=allow_reserve)
    return AdzunaClient(app_id=APP_ID, app_key=APP_KEY, budget=budget, cache_dir=tmp_path / "cache",
                        transport=httpx.MockTransport(handler), max_http_retries=retries, sleep=lambda s: None)


def ok_handler(requests):
    def handler(request: httpx.Request):
        requests.append(request)
        body = json.loads(json.dumps(FIXTURE))
        body["results"][0]["redirect_url"] += f"?utm_source={APP_ID}"  # echo the app id like Adzuna does
        body["results"][0]["adref"] = "eyJ.tracking.token"
        return httpx.Response(200, json=body)
    return handler


def status_handler(requests, *codes):
    seq = list(codes)
    def handler(request):
        requests.append(request)
        code = seq.pop(0) if seq else codes[-1]
        if code == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(code, json={"exception": "X"})
    return handler


# --- request shape, scrubbing, counting ---------------------------------------

def test_request_parameters_and_credentials_only_in_query(tmp_path):
    reqs = []
    client = make_client(tmp_path, ok_handler(reqs))
    out = client.search("in", {"what": "data analyst", "where": "bangalore", "results_per_page": 50, "max_days_old": 30})
    q = reqs[0].url.params
    assert reqs[0].url.path == "/v1/api/jobs/in/search/1"
    assert (q["what"], q["where"], q["results_per_page"], q["max_days_old"]) == ("data analyst", "bangalore", "50", "30")
    assert q["app_id"] == APP_ID and q["content-type"] == "application/json"
    assert out.api_calls == 1 and not out.cache_hit and out.error is None


def test_response_and_cache_are_scrubbed(tmp_path):
    client = make_client(tmp_path, ok_handler([]))
    out = client.search("in", {"what": "x"})
    stored = "".join(p.read_text() for p in (tmp_path / "cache").glob("*.json"))
    for blob in (json.dumps(out.data), stored):
        assert APP_ID not in blob and APP_KEY not in blob
        assert '"adref"' not in blob and "utm_source=" not in blob
    assert json.dumps({"what": "x"}) in stored or '"what": "x"' in stored  # params cached, without credentials


def test_cache_hit_makes_no_request_and_records_nothing(tmp_path):
    reqs = []
    client = make_client(tmp_path, ok_handler(reqs))
    first = client.search("in", {"what": "data analyst"})
    second = client.search("in", {"what": "data analyst"})
    assert len(reqs) == 1 and client.budget.used() == 1
    assert second.cache_hit and second.api_calls == 0 and second.captured_at == first.captured_at
    assert second.data == first.data


def test_different_params_are_a_cache_miss(tmp_path):
    reqs = []
    client = make_client(tmp_path, ok_handler(reqs))
    client.search("in", {"what": "data analyst"})
    client.search("in", {"what": "data scientist"})
    assert len(reqs) == 2 and client.budget.used() == 2


def test_expired_cache_is_refetched(tmp_path):
    reqs = []
    client = make_client(tmp_path, ok_handler(reqs))
    client.cache_ttl_hours = 0
    client.search("in", {"what": "a"})
    client.search("in", {"what": "a"})
    assert len(reqs) == 2


# --- budget ---------------------------------------------------------------------

def test_budget_refuses_to_touch_the_reserve(tmp_path):
    reqs = []
    client = make_client(tmp_path, ok_handler(reqs), used=19)  # 6 left, all reserved
    with pytest.raises(BudgetExceeded, match="6 are reserved"):
        client.search("in", {"what": "a"})
    assert reqs == [] and client.budget.used() == 19


def test_last_non_reserved_call_is_allowed(tmp_path):
    reqs = []
    client = make_client(tmp_path, ok_handler(reqs), used=18)  # 7 left -> 1 usable
    client.search("in", {"what": "a"})
    assert len(reqs) == 1 and client.budget.remaining() == 6


def test_reserve_can_be_spent_only_when_explicitly_allowed(tmp_path):
    reqs = []
    client = make_client(tmp_path, ok_handler(reqs), used=19, allow_reserve=True)
    client.search("in", {"what": "a"})
    assert len(reqs) == 1


def test_exhausted_allowance_refused_even_with_reserve_allowed(tmp_path):
    client = make_client(tmp_path, ok_handler([]), used=25, allow_reserve=True)
    with pytest.raises(BudgetExceeded, match="exhausted"):
        client.search("in", {"what": "a"})


def test_per_run_cap(tmp_path):
    reqs = []
    client = make_client(tmp_path, ok_handler(reqs), run_cap=1)
    client.search("in", {"what": "a"})
    with pytest.raises(BudgetExceeded, match="Per-run"):
        client.search("in", {"what": "b"})
    assert len(reqs) == 1


# --- errors ---------------------------------------------------------------------

def test_429_is_not_retried_and_is_counted(tmp_path):
    reqs = []
    client = make_client(tmp_path, status_handler(reqs, 429))
    out = client.search("in", {"what": "a"})
    assert len(reqs) == 1 and out.api_calls == 1 and "429" in out.error and "not retried" in out.error


def test_server_error_retried_once_then_succeeds(tmp_path):
    reqs = []
    seq = [500]
    def handler(request):
        reqs.append(request)
        return httpx.Response(seq.pop(0)) if seq else httpx.Response(200, json={"results": [], "count": 0})
    client = make_client(tmp_path, handler)
    out = client.search("in", {"what": "a"})
    assert len(reqs) == 2 and out.api_calls == 2 and out.error is None and client.budget.used() == 2


def test_timeout_then_server_error_gives_up_after_retry(tmp_path):
    reqs = []
    client = make_client(tmp_path, status_handler(reqs, "timeout", 503))
    out = client.search("in", {"what": "a"})
    assert len(reqs) == 2 and "HTTP 503" in out.error and "gave up after 2" in out.error


@pytest.mark.parametrize("code,text", [(401, "credentials"), (403, "credentials"), (400, "rejected the request")])
def test_client_errors_are_explained_and_not_retried(tmp_path, code, text):
    reqs = []
    client = make_client(tmp_path, status_handler(reqs, code))
    out = client.search("in", {"what": "a"})
    assert len(reqs) == 1 and text in out.error


def test_errors_never_contain_credentials(tmp_path):
    def handler(request):
        raise httpx.ConnectError(f"failed to reach {request.url}", request=request)  # message includes the URL!
    client = make_client(tmp_path, handler, retries=0)
    out = client.search("in", {"what": "a"})
    assert APP_KEY not in out.error and APP_ID not in out.error and "ConnectError" in out.error


def test_unsupported_country_is_refused_without_a_call(tmp_path):
    reqs = []
    client = make_client(tmp_path, ok_handler(reqs))
    with pytest.raises(Exception, match="Unsupported"):
        client.search("xx", {"what": "a"})
    assert reqs == []


# --- the @tool ------------------------------------------------------------------

def test_tool_schema_limits_arguments():
    with pytest.raises(Exception):
        SearchJobsArgs(title="Data Analyst", country="in", results_per_page=51)
    with pytest.raises(Exception):
        SearchJobsArgs(title="Data Analyst", country="in", max_days_old=60)
    with pytest.raises(Exception):
        SearchJobsArgs(title="Data Analyst", country="zz")
    a = SearchJobsArgs(title="  Data   Analyst ", location=" Bangalore ", country="IN")
    assert (a.title, a.location, a.country, a.max_days_old, a.results_per_page) == ("Data Analyst", "Bangalore", "in", 30, 50)


def test_tool_is_a_langchain_tool_with_json_schema(tmp_path):
    t = make_search_jobs_tool(make_client(tmp_path, ok_handler([])), Settings(), now=NOW)
    schema = t.tool_call_schema.model_json_schema()
    assert t.name == "search_jobs" and set(schema["properties"]) >= {"title", "location", "country"}
    assert schema["properties"]["results_per_page"]["maximum"] == 50


def test_tool_call_returns_content_and_artifact_with_recent_postings_only(tmp_path):
    reqs = []
    t = make_search_jobs_tool(make_client(tmp_path, ok_handler(reqs)), Settings(), now=NOW)
    msg = t.invoke({"type": "tool_call", "id": "call_1", "name": "search_jobs",
                    "args": {"title": "Data Analyst", "location": "Bangalore", "country": "in"}})
    art = msg.artifact
    assert msg.tool_call_id == "call_1" and "postings from the last 30 days" in msg.content
    assert art["fetched"] == 10 and art["available_total"] == FIXTURE["count"] and art["api_calls"] == 1
    # fixture postings dated within 30 days of 2026-12-12 are kept, older ones dropped
    kept_dates = [p["created"] for p in art["postings"]]
    assert all(d >= "2026-11-12" for d in kept_dates)
    assert art["dropped_too_old"] == 10 - len(kept_dates) and art["dropped_too_old"] > 0
    assert reqs[0].url.params["max_days_old"] == "30" and reqs[0].url.params["results_per_page"] == "50"


def test_tool_reports_budget_refusal_as_error_not_exception(tmp_path):
    t = make_search_jobs_tool(make_client(tmp_path, ok_handler([]), used=19), Settings(), now=NOW)
    msg = t.invoke({"type": "tool_call", "id": "c", "name": "search_jobs",
                    "args": {"title": "Data Analyst", "location": "Bangalore", "country": "in"}})
    assert msg.artifact["error"].startswith("Refused") and msg.artifact["postings"] == []


def test_request_urls_with_credentials_are_never_logged(tmp_path, caplog):
    import logging
    logging.getLogger().setLevel(logging.DEBUG)  # simulate an app turning on verbose logging
    with caplog.at_level(logging.DEBUG):
        make_client(tmp_path, ok_handler([])).search("in", {"what": "a"})
    assert APP_KEY not in caplog.text and APP_ID not in caplog.text


# ---- 30-day window is measured from the response's capture time ------------------

from datetime import timedelta  # noqa: E402

from scout.sources.adzuna_client import FetchOutcome  # noqa: E402
from scout.sources.adzuna_tool import recency_reference  # noqa: E402


class StubClient:
    """Returns the fixture as a cached response captured at a fixed time (no network)."""

    def __init__(self, captured_at):
        self.captured_at = captured_at

    def search(self, country, params):
        return FetchOutcome(json.loads(json.dumps(FIXTURE)), cache_hit=True,
                            captured_at=self.captured_at, api_calls=0)


def _kept(captured_at, now):
    t = make_search_jobs_tool(StubClient(captured_at), Settings(), now=now)
    msg = t.invoke({"type": "tool_call", "id": "c", "name": "search_jobs",
                    "args": {"title": "Data Analyst", "location": "Bangalore", "country": "in"}})
    return msg.artifact


def test_recency_reference_uses_capture_time_and_falls_back_to_now():
    later = NOW + timedelta(days=3)
    assert recency_reference(NOW.isoformat(), later) == NOW
    assert recency_reference(None, later) == later
    assert recency_reference("saved fixture", later) == later      # not a timestamp
    assert recency_reference("2026-12-12T00:00:00", later) == NOW   # naive -> UTC
    # a capture time in the future (clock skew) never moves the window forward
    assert recency_reference((later + timedelta(days=1)).isoformat(), later) == later


def test_cached_rerun_days_later_keeps_the_same_postings_as_the_original_run():
    original = _kept(NOW.isoformat(), NOW)
    rerun = _kept(NOW.isoformat(), NOW + timedelta(days=10))
    assert [p["id"] for p in rerun["postings"]] == [p["id"] for p in original["postings"]]
    assert rerun["dropped_too_old"] == original["dropped_too_old"]
    # measured from the rerun's clock instead, more postings would have dropped out
    from_now = _kept(None, NOW + timedelta(days=10))
    assert len(from_now["postings"]) < len(original["postings"])
    # every kept posting is within 30 days of the capture time
    assert all(p["created"] >= (NOW - timedelta(days=30)).isoformat()[:10] for p in rerun["postings"])
