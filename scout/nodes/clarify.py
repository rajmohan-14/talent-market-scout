"""Human-in-the-loop: generate_questions and ask_user are deliberately separate.

When a run resumes after interrupt(), LangGraph re-executes the interrupted
node FROM ITS FIRST LINE; interrupt() then returns the resume value instead of
pausing. Anything before interrupt() in the same node therefore runs twice.
Keeping question generation (an LLM call from Milestone 3) in its own node means
the questions are produced once, saved in the checkpoint, and ask_user only
reads them, so re-running ask_user is cheap and deterministic.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from scout.config import Settings
from scout.state import QAPair, Question, ScoutState


def _question_for(amb: dict, state: ScoutState) -> str:
    role, location = state.get("role"), state.get("location")
    match amb["field"], amb["reason"]:
        case "role", "missing":
            return "Which role are you hiring for (job title)?"
        case "role", _:
            return (f"'{role}' covers several disciplines. Which kind do you mean "
                    "(e.g. software, civil, mechanical, electrical, data)?")
        case "location", "missing":
            return "Which city or region should the market brief cover?"
        case "location", _:
            return (f"Should I cover the whole of {location}, or a specific city "
                    "(e.g. Austin, Dallas, Houston)? Reply 'whole state' or a city name.")
        case "country", "unsupported_country":
            return (f"Job data is not available for the country of '{location}'. Which country should the "
                    "brief cover instead (e.g. India, United States, United Kingdom)?")
        case "country", _:
            return f"Which country is '{location}' in?"
        case "work_mode", _:
            return ("Your request mentions both remote and on-site work. Which should the brief focus on: "
                    "remote, hybrid or on-site?")
    return f"Can you clarify the {amb['field']}?"


def generate_questions(state: ScoutState, settings: Settings) -> dict:
    ambiguities = state.get("ambiguities", [])[: settings.clarify.max_questions]
    questions: list[Question] = [
        {"field": a["field"], "question": _question_for(a, state)} for a in ambiguities
    ]
    return {"clarifying_questions": questions}


def _normalise_answers(response: Any, questions: list[Question]) -> dict[str, str]:
    """Accept {field: answer}, a list in question order, or a single string."""
    if isinstance(response, dict):
        return {q["field"]: str(response.get(q["field"], "")) for q in questions}
    if isinstance(response, (list, tuple)):
        padded = list(response) + [""] * len(questions)
        return {q["field"]: str(padded[i]) for i, q in enumerate(questions)}
    if isinstance(response, str) and len(questions) == 1:
        return {questions[0]["field"]: response}
    return {q["field"]: "" for q in questions}  # unusable -> treated as vague


def ask_user(state: ScoutState) -> dict:
    questions = state["clarifying_questions"]
    round_no = state.get("clarification_rounds", 0) + 1

    # Pauses the graph here. The payload is what the caller sees under
    # result["__interrupt__"]. On resume, interrupt() returns Command(resume=...).
    response = interrupt({"round": round_no, "questions": questions})

    answers = _normalise_answers(response, questions)
    qa: list[QAPair] = [
        {"round": round_no, "field": q["field"], "question": q["question"],
         "answer": answers[q["field"]]}
        for q in questions
    ]
    return {"clarification_answers": qa, "clarification_rounds": round_no}
