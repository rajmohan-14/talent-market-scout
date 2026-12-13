"""Run registry for the web UI: one LangGraph thread per research run.

Each run gets its own compiled graph and MemorySaver (built from the same
`build_graph` the CLI uses) and is kept in memory under its thread_id, so
answering the clarification resumes exactly the paused thread. The graph runs
in a background thread via `stream_run` / `stream_resume`; every finished node
updates the run record, and the UI polls that record. Progress shown in the UI
is therefore derived only from nodes that have actually completed.

Runs live in process memory: restarting the server forgets them (the API then
answers 404 and the UI says the run is no longer available).
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from scout.app_support import public_postings
from scout.deps import Dependencies
from scout.graph import build_graph
from scout.nodes.plan_review import PLAN_REVIEW_KIND
from scout.runner import NoPendingQuestionError, pending_questions, stream_resume, stream_run

# Display stages, in order, and the graph nodes that belong to each.
STAGES = [
    ("intake", "Intake", ("intake",)),
    ("clarification", "Clarification", ("generate_questions", "ask_user")),
    ("planning", "Search plan", ("plan_search", "approve_plan")),
    ("fetching", "Fetching postings", ("fetch", "broaden")),
    ("analysis", "Analysis", ("prepare_analysis", "extract_skills", "analyse")),
    ("report", "Report", ("write_brief",)),
]
MAX_ACTIVE_RUNS = 3
MAX_KEPT_RUNS = 50


class RunNotFoundError(KeyError):
    pass


class RunNotPausedError(RuntimeError):
    pass


class TooManyRunsError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class RunRecord:
    thread_id: str
    request: str
    form: dict
    graph: Any
    calls_used: Callable[[], int]
    created_at: str = field(default_factory=_now)
    status: str = "running"  # running | needs_input | done | no_results | error
    nodes_done: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    search_attempts: list[dict] = field(default_factory=list)
    skill_batches: list[dict] = field(default_factory=list)
    questions: dict | None = None
    answered_rounds: list[dict] = field(default_factory=list)  # clarification rounds only
    plan_decisions: list[dict] = field(default_factory=list)  # what was sent at the plan-review pause
    review_plan: bool = False
    clarification_needed: bool | None = None  # from intake's own ambiguity check
    error: str | None = None
    result: dict | None = None
    finished_at: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class RunManager:
    """Starts, resumes and reports on runs. `make_deps()` returns (Dependencies, calls_used_fn) per run."""

    def __init__(self, make_deps: Callable[[], tuple[Dependencies, Callable[[], int]]],
                 max_concurrency: int | None = None,
                 executor: Callable[[Callable[[], None]], None] | None = None,
                 secrets: Callable[[], list[str]] = lambda: [],
                 store=None):
        self._make_deps = make_deps
        self.store = store  # LangGraph Store shared by every run (long-term memory); None = memory off
        self._max_concurrency = max_concurrency
        self._execute = executor or (lambda fn: threading.Thread(target=fn, daemon=True).start())
        self._secrets = secrets
        self._runs: dict[str, RunRecord] = {}
        self._lock = threading.Lock()

    # ---- public operations --------------------------------------------------
    def start(self, request: str, form: dict, review_plan: bool = False) -> RunRecord:
        with self._lock:
            active = sum(1 for r in self._runs.values() if r.status == "running")
            if active >= MAX_ACTIVE_RUNS:
                raise TooManyRunsError(f"{active} runs are already in progress; wait for one to finish.")
            self._evict_old()
        deps, calls_used = self._make_deps()  # may raise (e.g. missing credentials) before anything starts
        thread_id = f"web-{uuid.uuid4().hex[:12]}"
        record = RunRecord(thread_id=thread_id, request=request, form=form, graph=build_graph(deps, store=self.store),
                           calls_used=calls_used, review_plan=review_plan)
        with self._lock:
            self._runs[thread_id] = record
        self._event(record, "Run started", request)
        self._execute(lambda: self._drive(record, lambda cb: stream_run(
            record.graph, request, thread_id, cb, self._max_concurrency, review_plan=review_plan)))
        return record

    def answer(self, thread_id: str, answers: dict) -> RunRecord:
        """Resume the paused thread. For a plan review, `answers` is the validated decision dict."""
        record = self.get(thread_id)
        with record.lock:
            if record.status != "needs_input" or record.questions is None:
                raise RunNotPausedError(f"Run '{thread_id}' is not waiting for answers (status: {record.status}).")
            asked = record.questions
            record.status = "running"
            if asked.get("kind") == PLAN_REVIEW_KIND:
                record.plan_decisions.append(dict(answers))
            else:
                record.answered_rounds.append({"round": asked["round"], "questions": asked["questions"],
                                               "answers": dict(answers)})
            record.questions = None
        if asked.get("kind") == PLAN_REVIEW_KIND:
            self._event(record, "Plan approved" if answers.get("action") == "approve" else "Plan edited",
                        "" if answers.get("action") == "approve"
                        else f"title '{answers.get('title')}' · location '{answers.get('location') or 'whole country'}'")
        else:
            self._event(record, "Answers received", f"round {asked['round']}")
        self._execute(lambda: self._drive(record, lambda cb: stream_resume(
            record.graph, thread_id, answers, cb, self._max_concurrency)))
        return record

    def get(self, thread_id: str) -> RunRecord:
        with self._lock:
            record = self._runs.get(thread_id)
        if record is None:
            raise RunNotFoundError(thread_id)
        return record

    # ---- execution ----------------------------------------------------------
    def _drive(self, record: RunRecord, step: Callable[[Callable[[str, Any], None]], dict]) -> None:
        try:
            values = step(lambda node, update: self._on_update(record, node, update))
            payload = pending_questions(record.graph, record.thread_id)
            with record.lock:
                if payload is not None:
                    record.status, record.questions = "needs_input", payload
                else:
                    record.result = values
                    record.status = "done" if values.get("brief") else "no_results"
                    record.finished_at = _now()
        except NoPendingQuestionError as e:  # defensive: answer() already checks
            self._fail(record, str(e))
        except Exception as e:  # noqa: BLE001 - any failure must reach the UI, not kill the thread silently
            self._fail(record, f"{type(e).__name__}: {e}")
        if record.status == "needs_input" and record.questions.get("kind") == PLAN_REVIEW_KIND:
            self._event(record, "Plan review needed", "approve or edit the search plan before fetching")
        elif record.status == "needs_input":
            self._event(record, "Clarification needed", f"{len(record.questions['questions'])} question(s)")
        elif record.status in ("done", "no_results"):
            self._event(record, "Report written" if record.status == "done" else "No usable postings found",
                        "")

    def _fail(self, record: RunRecord, message: str) -> None:
        for secret in self._secrets():
            message = message.replace(secret, "[redacted]")
        with record.lock:
            record.status, record.error, record.finished_at = "error", message[:500], _now()
        self._event(record, "Run failed", message[:200])

    def _on_update(self, record: RunRecord, node: str, update: Any) -> None:
        if node == "__interrupt__":
            return  # handled after the stream ends, from the checkpoint itself
        update = update or {}
        with record.lock:
            record.nodes_done.append(node)
        if node == "intake":
            amb = update.get("ambiguities") or []
            with record.lock:
                record.clarification_needed = bool(amb)  # intake's own decision, not a guess
            role, loc = update.get("role"), update.get("location")
            self._event(record, "Request interpreted",
                        f"role {role or '?'} · location {loc or '?'} · country {update.get('country') or '?'}"
                        + (f" · {len(amb)} unclear field(s)" if amb else ""))
        elif node == "plan_search":
            plan = update.get("search_plan") or {}
            steps = plan.get("steps") or []
            self._event(record, "Search planned",
                        f"title variants {' → '.join(repr(t) for t in plan.get('title_variants') or plan.get('titles', []))}; "
                        f"locations {' → '.join(x or 'whole country' for x in plan.get('locations') or [plan.get('location', '')])}; "
                        f"last {plan.get('max_days_old')} days, target {plan.get('target_postings')} postings"
                        + (f"; {len(steps)} planned step(s)" if steps else ""))
        elif node == "approve_plan":
            for r in update.get("plan_reviews", []):
                self._event(record, "Search plan " + ("approved" if r.get("decision") == "approved" else "edited"),
                            r.get("note", ""))
        elif node == "broaden":
            plan = update.get("search_plan") or {}
            self._event(record, "Search broadened", plan.get("strategy", ""))
        elif node == "fetch":
            for entry in update.get("search_log", []):
                attempt = {k: entry.get(k) for k in (
                    "attempt", "strategy", "titles", "location", "fetched", "dropped_too_old",
                    "duplicates_removed", "new_unique", "total_unique", "errors", "cache_hit",
                    "api_calls", "available_total", "chosen_by")}
                with record.lock:
                    record.search_attempts.append(attempt)
                source = "no request" if not entry.get("chosen_by") else (
                    "cache" if entry.get("cache_hit") else f"{entry.get('api_calls', 0)} API call(s)")
                self._event(record, f"Search attempt {entry.get('attempt')}",
                            f"{entry.get('fetched', 0)} returned · {entry.get('new_unique', 0)} new · "
                            f"{entry.get('total_unique', 0)} unique so far ({source})"
                            + (f" · error: {entry['errors'][0]}" if entry.get("errors") else ""))
        elif node == "extract_skills":
            for b in update.get("skill_batches", []):
                batch = {"batch_index": b.get("batch_index"), "size": b.get("size"), "status": b.get("status"),
                         "model_kept": b.get("model_kept"), "errors": b.get("errors", [])}
                with record.lock:
                    record.skill_batches.append(batch)
                self._event(record, f"Skill batch {int(b.get('batch_index', 0)) + 1}",
                            f"{b.get('size')} postings · {b.get('status')}")
        elif node == "analyse":
            a = update.get("analysis") or {}
            self._event(record, "Analysis complete", f"{a.get('posting_count', 0)} postings analysed")

    def _event(self, record: RunRecord, title: str, detail: str) -> None:
        with record.lock:
            record.events.append({"at": _now(), "title": title, "detail": detail})

    def _evict_old(self) -> None:
        finished = [r for r in self._runs.values() if r.status in ("done", "no_results", "error")]
        while len(self._runs) >= MAX_KEPT_RUNS and finished:
            oldest = min(finished, key=lambda r: r.created_at)
            finished.remove(oldest)
            self._runs.pop(oldest.thread_id, None)

    # ---- views --------------------------------------------------------------
    def stages(self, record: RunRecord) -> list[dict]:
        """Stage states derived only from completed nodes and the run status."""
        done_nodes = set(record.nodes_done)
        out, active_given = [], False
        for key, label, nodes in STAGES:
            reviewing = record.status == "needs_input" and (record.questions or {}).get("kind") == PLAN_REVIEW_KIND
            if key == "clarification":
                if record.status == "needs_input" and not reviewing:
                    state = "waiting"
                elif record.answered_rounds:
                    state = "done" if "plan_search" in done_nodes else "started"
                elif record.clarification_needed is False:
                    state = "skipped"  # intake found nothing unclear
                else:
                    state = "pending"
            elif key == "planning":
                state = "waiting" if reviewing else ("done" if "plan_search" in done_nodes and (
                    not record.review_plan or "approve_plan" in done_nodes) else "pending")
            elif key == "fetching":
                state = "done" if "prepare_analysis" in done_nodes else (
                    "started" if "fetch" in done_nodes else "pending")
            elif key == "analysis":
                state = "done" if "analyse" in done_nodes else (
                    "started" if done_nodes & {"prepare_analysis", "extract_skills"} else "pending")
            else:
                state = "done" if done_nodes & set(nodes) else "pending"
            if not active_given and state in ("pending", "started"):
                # the first unfinished stage is where the graph is working now, or where it stopped
                if record.status == "running":
                    state, active_given = "active", True
                elif record.status == "error":
                    state, active_given = "failed", True
            out.append({"key": key, "label": label, "state": state})
        return out

    def snapshot(self, record: RunRecord) -> dict:
        with record.lock:
            result = record.result or {}
            view = {
                "thread_id": record.thread_id,
                "request": record.request,
                "form": record.form,
                "status": record.status,
                "created_at": record.created_at,
                "finished_at": record.finished_at,
                "error": record.error,
                "questions": record.questions,
                "answered_rounds": list(record.answered_rounds),
                "plan_decisions": list(record.plan_decisions),
                "review_plan": record.review_plan,
                "events": list(record.events),
                "search_attempts": list(record.search_attempts),
                "skill_batches": sorted(record.skill_batches, key=lambda b: b["batch_index"] or 0),
                "adzuna_calls_this_run": record.calls_used(),
                "brief": result.get("brief"),
                "has_report": bool(result.get("report_markdown")),
            }
        view["stages"] = self.stages(record)
        return view

    def postings(self, record: RunRecord) -> dict:
        with record.lock:
            result = record.result
        if result is None:
            raise RunNotPausedError("Postings are available once the run has finished.")
        return public_postings(result)

    def report(self, record: RunRecord) -> tuple[dict | None, str]:
        with record.lock:
            result = record.result
        if result is None:
            raise RunNotPausedError("The report is available once the run has finished.")
        return result.get("brief"), result.get("report_markdown") or ""
