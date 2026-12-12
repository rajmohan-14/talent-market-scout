"""Shared helpers: run the REAL graph and REAL search_jobs tool against a scripted
fake Adzuna client (SYNTHETIC postings) and an optional fake tool-calling model."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage

from scout.config import Settings
from scout.deps import Dependencies
from scout.graph import build_graph
from scout.sources.adzuna_client import FetchOutcome
from scout.sources.adzuna_tool import make_search_jobs_tool

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def raw_job(jid: str, title: str = "Data Analyst", days_old: int = 2, salary: tuple | None = None, **kw) -> dict:
    job = {
        "id": jid, "title": title,
        "company": {"display_name": f"Employer {sum(map(ord, jid)) % 6} (Synthetic)"},
        "location": {"display_name": "Bangalore, Karnataka", "area": ["India", "Karnataka", "Bangalore"]},
        "created": (NOW - timedelta(days=days_old)).isoformat().replace("+00:00", "Z"),
        "description": f"Synthetic snippet {jid}: SQL and Python, dashboards in Power BI…",
        "redirect_url": f"https://example.invalid/details/{jid}",
        "salary_is_predicted": "0",
    }
    if salary:
        job["salary_min"], job["salary_max"] = salary
    job.update(kw)
    return job


class ScriptedClient:
    """Stands in for AdzunaClient. batches[i] is used for call i: an int n gives n new
    synthetic jobs; a list gives exactly those raw jobs (or ids)."""

    def __init__(self, batches):
        self.batches = list(batches)
        self.calls: list[tuple[str, dict]] = []

    def search(self, country, params, use_cache=True):
        i = len(self.calls)
        self.calls.append((country, dict(params)))
        batch = self.batches[min(i, len(self.batches) - 1)]
        title = params.get("what", "Data Analyst")  # like Adzuna, results match the query
        if isinstance(batch, int):
            results = [raw_job(f"c{i}-{k}", title=title) for k in range(batch)]
        else:
            results = [raw_job(b, title=title) if isinstance(b, str) else b for b in batch]
        return FetchOutcome(data={"count": len(results), "results": results}, cache_hit=False,
                            captured_at=NOW.isoformat(), api_calls=1)


class FakeToolModel:
    """Minimal chat model: bind_tools() returns itself; invoke() returns respond(messages)."""

    def __init__(self, respond):
        self.respond, self.bound_tools, self.seen = respond, None, []

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = tools
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        return self.respond(messages)


def tool_call_reply(**args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": args, "id": "call_1", "type": "tool_call"}])


def make_deps(batches=(25,), llm=None, settings: Settings | None = None):
    settings = settings or Settings()
    client = ScriptedClient(batches)
    tool = make_search_jobs_tool(client, settings, now=NOW)
    deps = Dependencies(settings=settings, search_tool=tool, llm=llm, data_origin="synthetic_fixture",
                        now=lambda: NOW)
    return deps, client


def make_graph(batches=(25,), llm=None, settings=None):
    deps, client = make_deps(batches, llm, settings)
    return build_graph(deps), client


def cfg(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def nodes_visited(graph, inp, thread_id):
    return [node for upd in graph.stream(inp, cfg(thread_id), stream_mode="updates") for node in upd]
