"""Batched LLM skill extraction with LangGraph's Send API.

    fetch --(enough?)--> prepare_analysis --Send x N--> extract_skills (parallel) --> analyse

prepare_analysis  - drops clearly unrelated titles, splits the remaining
                    postings into batches of `analysis_batch_size` (50).
dispatch_batches  - conditional edge returning one Send per batch, so LangGraph
                    runs extract_skills once per batch in the same step, in
                    parallel. No batches -> straight to analyse.
extract_skills    - one structured-output call per batch (posting_id -> skills),
                    then Python validation, then a union with the dictionary
                    matcher (both only accept words present in the text). On failure it tries the fallback
                    model, then rule-based matching, and RECORDS which happened;
                    a failed batch is never silently treated as "no skills".
Results land in state["skill_batches"] (append reducer). analyse waits for all
batches, sorts them by batch_index and merges, so completion order never
changes the outcome.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from scout.analysis.relevance import relevance_reason
from scout.analysis.skill_extraction import extract_known_skills
from scout.analysis.skill_validation import validate_batch
from scout.analysis.skills import normalize_skill, skill_key
from scout.deps import Dependencies
from scout.models.skills import SKILLS_SYSTEM_PROMPT, SkillBatchExtraction
from scout.state import ScoutState


def prepare_analysis(state: ScoutState, deps: Dependencies) -> dict:
    size = deps.settings.search.analysis_batch_size
    relevant, exclusions = [], []
    for p in state.get("postings", []):
        reason = relevance_reason(p["title"], state["role"])
        if reason:
            exclusions.append({"posting_id": p["id"], "title": p["title"], "reason": reason})
        else:
            relevant.append({"id": p["id"], "title": p["title"], "text": p.get("description") or ""})
    batches = [{"batch_index": i // size, "batch_count": (len(relevant) + size - 1) // size,
                "postings": relevant[i:i + size]} for i in range(0, len(relevant), size)]
    return {"relevance_exclusions": exclusions, "analysis_batches": batches}


def dispatch_batches(state: ScoutState):
    """Conditional edge: fan out one Send per batch, or skip extraction when there is nothing to send."""
    batches = state.get("analysis_batches", [])
    if not batches:
        return "analyse"
    return [Send("extract_skills", batch) for batch in batches]


def _call_model(llm: Any, postings: list[dict]) -> SkillBatchExtraction:
    structured = llm.with_structured_output(SkillBatchExtraction, method="json_schema")
    payload = [{"posting_id": p["id"], "title": p["title"], "text": p["text"]} for p in postings]
    out = structured.invoke([SystemMessage(SKILLS_SYSTEM_PROMPT), HumanMessage(json.dumps(payload))])
    return out if isinstance(out, SkillBatchExtraction) else SkillBatchExtraction.model_validate(out)


def _rules(postings: list[dict]) -> dict[str, list[str]]:
    return {p["id"]: extract_known_skills(p["text"]) for p in postings}


def extract_skills(batch: dict, deps: Dependencies) -> dict:
    """Runs once per Send. `batch` is the Send payload, not the full graph state."""
    postings = batch["postings"]
    with_text = [p for p in postings if p["text"].strip()]
    result = {"batch_index": batch["batch_index"], "size": len(postings), "status": None, "errors": [],
              "skills": {p["id"]: [] for p in postings}, "rule_fallback_ids": [], "rejected": [],
              "unknown_ids": [], "no_text_ids": [p["id"] for p in postings if not p["text"].strip()]}
    if not with_text:
        result["status"] = "no_text"
        return {"skill_batches": [result]}

    models = [(name, m) for name, m in (("primary model", deps.skills_llm),
                                        ("fallback model", deps.skills_fallback_llm)) if m is not None]
    if not models:
        result["status"] = "rules (no model configured)"
        result["skills"].update(_rules(with_text))
        return {"skill_batches": [result]}

    output, used = None, None
    for name, model in models:
        try:
            output, used = _call_model(model, with_text), name
            break
        except Exception as e:  # timeout, rate limit, malformed or schema-violating output
            result["errors"].append(f"{name}: {type(e).__name__}")

    if output is None:
        result["status"] = "failed; rule-based fallback"
        result["skills"].update(_rules(with_text))
        result["rule_fallback_ids"] = [p["id"] for p in with_text]
        return {"skill_batches": [result]}

    checked = validate_batch(output, with_text)
    result["status"] = "model" if used == "primary model" else "fallback model"
    result["skills"].update(checked["skills"])
    result["model_kept"] = sum(len(v) for v in checked["skills"].values())  # model skills that passed validation
    # Union with the dictionary matcher: both only accept words that are in the text, so this adds recall
    # (known skills the model overlooked) without any risk of invented skills.
    added = 0
    for p in with_text:
        have = {normalize_skill(x) or skill_key(x) for x in result["skills"][p["id"]]}
        for found in extract_known_skills(p["text"]):
            key = normalize_skill(found) or skill_key(found)
            if key not in have:
                have.add(key)
                result["skills"][p["id"]].append(found)
                added += 1
    result["dictionary_added"] = added
    result["rejected"], result["unknown_ids"] = checked["rejected"], checked["unknown_ids"]
    if checked["missing_ids"]:  # the model skipped some postings: match those by rules, and say so
        missing = [p for p in with_text if p["id"] in set(checked["missing_ids"])]
        result["skills"].update(_rules(missing))
        result["rule_fallback_ids"] = checked["missing_ids"]
        result["errors"].append(f"model returned no entry for {len(missing)} posting(s)")
    return {"skill_batches": [result]}


def merge_skill_batches(batches: list[dict], batch_size: int) -> tuple[dict[str, list[str]], dict]:
    """Deterministic merge: sort by batch_index, then combine. Returns (skills_by_id, summary)."""
    ordered = sorted(batches, key=lambda b: b["batch_index"])
    skills: dict[str, list[str]] = {}
    for b in ordered:
        skills.update(b["skills"])
    statuses: dict[str, int] = {}
    for b in ordered:
        statuses[b["status"]] = statuses.get(b["status"], 0) + 1
    rejected = [r for b in ordered for r in b["rejected"]]
    summary = {
        "batch_size": batch_size,
        "batches": len(ordered),
        "postings": sum(b["size"] for b in ordered),
        "statuses": statuses,
        "failed_batches": [{"batch_index": b["batch_index"], "errors": b["errors"]}
                           for b in ordered if b["status"] == "failed; rule-based fallback"],
        "rule_fallback_posting_ids": [pid for b in ordered for pid in b["rule_fallback_ids"]],
        "no_text_posting_ids": [pid for b in ordered for pid in b["no_text_ids"]],
        "rejected_count": len(rejected),
        "model_kept": sum(b.get("model_kept", 0) for b in ordered),
        "dictionary_added": sum(b.get("dictionary_added", 0) for b in ordered),
        "rejected_examples": rejected[:10],
        "unknown_ids_from_model": sorted({pid for b in ordered for pid in b["unknown_ids"]}),
    }
    return skills, summary
