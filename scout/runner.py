"""Thin helpers for starting and resuming runs (used by the CLI, UI and tests).

Resuming needs the SAME thread_id as the paused run: the checkpointer looks up
the saved state by thread_id. Command(resume=...) on an unknown thread does not
fail by itself; it silently starts a new, empty run. resume_run() guards
against that by checking that the thread is actually paused.
"""

from __future__ import annotations

from typing import Any, Callable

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


def _input(request: str, review_plan: bool) -> dict[str, Any]:
    return {"request": request, "review_plan": True} if review_plan else {"request": request}


def start_run(graph, request: str, thread_id: str, max_concurrency: int | None = None,
              review_plan: bool = False) -> dict[str, Any]:
    """review_plan=True adds the second pause: approve or edit the search plan before fetching."""
    return graph.invoke(_input(request, review_plan), _config(thread_id, max_concurrency))


def resume_run(graph, thread_id: str, answers: Any, max_concurrency: int | None = None) -> dict[str, Any]:
    if pending_questions(graph, thread_id) is None:
        raise NoPendingQuestionError(
            f"Thread '{thread_id}' is not waiting for answers; "
            "resume with the thread_id of the paused run."
        )
    return graph.invoke(Command(resume=answers), _config(thread_id, max_concurrency))


def _stream(graph, graph_input: Any, thread_id: str, on_update: Callable[[str, Any], None],
            max_concurrency: int | None) -> dict[str, Any]:
    """Run until the graph finishes or pauses, reporting each node's update as it completes."""
    config = _config(thread_id, max_concurrency)
    for chunk in graph.stream(graph_input, config, stream_mode="updates"):
        for node, update in chunk.items():
            on_update(node, update)  # "__interrupt__" is reported too when the graph pauses
    return graph.get_state(_config(thread_id)).values


def stream_run(graph, request: str, thread_id: str, on_update: Callable[[str, Any], None],
               max_concurrency: int | None = None, review_plan: bool = False) -> dict[str, Any]:
    """Like start_run, but calls on_update(node, update) after every node (used by the web UI)."""
    return _stream(graph, _input(request, review_plan), thread_id, on_update, max_concurrency)


def stream_resume(graph, thread_id: str, answers: Any, on_update: Callable[[str, Any], None],
                  max_concurrency: int | None = None) -> dict[str, Any]:
    """Like resume_run, with per-node updates. Refuses a thread that is not paused."""
    if pending_questions(graph, thread_id) is None:
        raise NoPendingQuestionError(
            f"Thread '{thread_id}' is not waiting for answers; "
            "resume with the thread_id of the paused run."
        )
    return _stream(graph, Command(resume=answers), thread_id, on_update, max_concurrency)
