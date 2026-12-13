"""Thin helpers for starting and resuming runs (used by the CLI, UI and tests).

Resuming needs the SAME thread_id as the paused run: the checkpointer looks up
the saved state by thread_id. Command(resume=...) on an unknown thread does not
fail by itself; it silently starts a new, empty run. resume_run() guards
against that by checking that the thread is actually paused.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import Command


class NoPendingQuestionError(RuntimeError):
    """Raised when resuming a thread that is not waiting for clarification."""


def _config(thread_id: str, max_concurrency: int | None = None) -> dict:
    config: dict = {"configurable": {"thread_id": thread_id}}
    if max_concurrency:
        config["max_concurrency"] = max_concurrency  # caps parallel Send batches (LLM rate limits)
    return config


def pending_questions(graph, thread_id: str) -> dict | None:
    """Return the interrupt payload if this thread is paused, else None."""
    snapshot = graph.get_state(_config(thread_id))
    for task in snapshot.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def start_run(graph, request: str, thread_id: str, max_concurrency: int | None = None) -> dict[str, Any]:
    return graph.invoke({"request": request}, _config(thread_id, max_concurrency))


def resume_run(graph, thread_id: str, answers: Any, max_concurrency: int | None = None) -> dict[str, Any]:
    if pending_questions(graph, thread_id) is None:
        raise NoPendingQuestionError(
            f"Thread '{thread_id}' is not waiting for answers; "
            "resume with the thread_id of the paused run."
        )
    return graph.invoke(Command(resume=answers), _config(thread_id, max_concurrency))
