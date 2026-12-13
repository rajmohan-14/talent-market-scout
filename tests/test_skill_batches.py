"""Batched LLM skill extraction with LangGraph Send. Groq is replaced by fake
structured-output models; postings are SYNTHETIC. No network calls."""

import json
import random
import threading
import time
from pathlib import Path

import pytest
from langchain_core.exceptions import OutputParserException

from scout.analysis.skill_validation import locate_skill, validate_batch
from scout.evidence_check import find_evidence_problems
from scout.graph import build_graph
from scout.models.brief import MarketBrief
from scout.models.posting import JobPosting
from scout.models.skills import PostingSkills, SkillBatchExtraction
from tests.graph_helpers import cfg, make_deps, raw_job

SAMPLES = Path(__file__).parent.parent / "samples"


class FakeSkillModel:
    """with_structured_output() -> self; invoke() reads the batch payload and returns respond(payload)."""

    def __init__(self, respond, delay=None):
        self.respond, self.delay = respond, delay
        self.calls, self.batch_sizes, self.completed = 0, [], []
        self._lock = threading.Lock()

    def with_structured_output(self, schema, **kwargs):
        assert schema is SkillBatchExtraction
        return self

    def invoke(self, messages):
        payload = json.loads(messages[-1].content)
        with self._lock:
            self.calls += 1
            self.batch_sizes.append(len(payload))
        if self.delay:
            time.sleep(self.delay(payload))
        out = self.respond(payload)
        with self._lock:
            self.completed.append(payload[0]["posting_id"])
        return out


def echo_literal(extra=()):
    """Return the words really in each snippet ('SQL', 'Python', 'Power BI') plus `extra` guesses."""
    def respond(payload):
        return SkillBatchExtraction(postings=[
            PostingSkills(posting_id=p["posting_id"], skills=["SQL", "Python", "Power BI", *extra])
            for p in payload])
    return respond


def failing(exc):
    def respond(payload):
        raise exc
    return respond


def settings_with_batch_size(size):
    from scout.config import Settings
    s = Settings()
    return s.model_copy(update={"search": s.search.model_copy(update={"analysis_batch_size": size})})


def run(n_postings=None, batch=None, skills_llm=None, fallback=None, request="Data Analyst, Bangalore", tid="t",
        batch_size=50):
    # Most tests here pin a batch size of 50 so the 1 / 50 / 200 / 201-posting scenarios read naturally;
    # the shipped default (25, sized for Groq's free-tier token limit) is tested separately below.
    jobs = batch if batch is not None else [raw_job(f"p{i:03d}") for i in range(n_postings)]
    deps, _ = make_deps([jobs, [], []], settings=settings_with_batch_size(batch_size) if batch_size else None)
    deps.skills_llm, deps.skills_fallback_llm = skills_llm, fallback
    graph = build_graph(deps)
    graph.invoke({"request": request}, cfg(tid))
    return graph.get_state(cfg(tid)).values


# --- batch sizes --------------------------------------------------------------------

def test_default_batch_size_is_25_for_the_groq_free_tier():
    from scout.config import Settings
    assert Settings().search.analysis_batch_size == 25
    model = FakeSkillModel(echo_literal())
    state = run(50, skills_llm=model, tid="default-size", batch_size=None)   # shipped default settings
    assert sorted(model.batch_sizes) == [25, 25]
    ext = state["analysis"]["skill_extraction"]
    assert ext["batch_size"] == 25 and ext["batches"] == 2 and ext["postings"] == 50


def test_model_and_list_contributions_are_counted_separately():
    model = FakeSkillModel(echo_literal())
    state = run(10, skills_llm=model, tid="contrib")
    ext = state["analysis"]["skill_extraction"]
    assert ext["model_kept"] > 0 and "dictionary_added" in ext


@pytest.mark.parametrize("n,expected_batches", [(1, [1]), (50, [50]), (200, [50, 50, 50, 50]),
                                                (201, [50, 50, 50, 50, 1]), (260, [50, 50, 50, 50, 50, 10])])
def test_postings_are_split_into_batches_of_50(n, expected_batches):
    model = FakeSkillModel(echo_literal())
    state = run(n, skills_llm=model, tid=f"n{n}")
    assert sorted(model.batch_sizes, reverse=True) == expected_batches and model.calls == len(expected_batches)
    assert sorted(b["size"] for b in state["skill_batches"]) == sorted(expected_batches)
    ext = state["analysis"]["skill_extraction"]
    assert (ext["batches"], ext["postings"], ext["statuses"]) == (len(expected_batches), n, {"model": len(expected_batches)})
    sql = next(s for s in state["analysis"]["statistics"]["skills"]["skills"] if s["skill"] == "SQL")
    assert sql["n_postings"] == n  # every posting counted, once each, across all batches


def test_201_postings_end_to_end_brief_is_valid_and_traceable():
    model = FakeSkillModel(echo_literal(extra=("Snowflake",)))  # one hallucinated skill per posting
    state = run(201, skills_llm=model, tid="n201-brief")
    brief = MarketBrief.model_validate(state["brief"])
    postings = [JobPosting.model_validate(p) for p in state["postings"]]
    assert brief.run_notes.postings_analysed == 201 and len(state["skill_batches"]) == 5
    assert find_evidence_problems(brief, postings) == []
    skills = {s.skill for s in brief.statistics.skills.skills}
    assert skills == {"SQL", "Python", "Power BI"} and "Snowflake" not in skills
    assert brief.run_notes.skill_extraction["rejected_count"] == 201
    assert "5 batches of up to 50" in state["report_markdown"]


# --- parallel completion order does not matter --------------------------------------------

def test_completion_order_does_not_change_the_merge():
    def slow_first(payload):  # batch 0 finishes last, batch 4 first
        return 0.05 * (5 - int(payload[0]["posting_id"][1:]) // 50)
    ordered = FakeSkillModel(echo_literal())
    shuffled = FakeSkillModel(echo_literal(), delay=slow_first)
    a = run(230, skills_llm=ordered, tid="ord-a")
    b = run(230, skills_llm=shuffled, tid="ord-b")
    assert shuffled.completed != sorted(shuffled.completed)  # really finished out of order
    assert [p["skills_raw"] for p in a["postings"]] == [p["skills_raw"] for p in b["postings"]]
    assert a["analysis"]["statistics"]["skills"] == b["analysis"]["statistics"]["skills"]


def test_random_delays_still_give_identical_results():
    rnd = random.Random(7)
    results = [run(120, skills_llm=FakeSkillModel(echo_literal(), delay=lambda p: rnd.random() / 50), tid=f"rnd{i}")
               for i in range(3)]
    assert all(r["analysis"]["statistics"]["skills"] == results[0]["analysis"]["statistics"]["skills"] for r in results)


# --- Python validation of model output -------------------------------------------------------

def test_duplicate_skills_in_one_posting_count_once():
    batch = [raw_job("d1", description="We need SQL, more SQL, and sql again.")]
    model = FakeSkillModel(lambda p: SkillBatchExtraction(postings=[PostingSkills(posting_id="d1", skills=["SQL", "sql", "SQL"])]))
    state = run(batch=batch, skills_llm=model, tid="dup")
    assert next(p for p in state["postings"] if p["id"] == "d1")["skills_raw"] == ["SQL"]


def test_aliases_accepted_only_when_another_spelling_is_in_the_text():
    batch = [raw_job("a1", description="Stack: Postgres on k8s, deployed with Docker.")]
    model = FakeSkillModel(lambda p: SkillBatchExtraction(postings=[
        PostingSkills(posting_id="a1", skills=["PostgreSQL", "Kubernetes", "Docker", "MySQL"])]))
    state = run(batch=batch, skills_llm=model, tid="alias")
    assert next(p for p in state["postings"] if p["id"] == "a1")["skills_raw"] == ["Postgres", "k8s", "Docker"]
    stats = {s["skill"] for s in state["analysis"]["statistics"]["skills"]["skills"]}
    assert stats == {"PostgreSQL", "Kubernetes", "Docker"}  # MySQL: not in the text, rejected
    rej = state["analysis"]["skill_extraction"]["rejected_examples"]
    assert rej == [{"posting_id": "a1", "skill": "MySQL", "reason": "not found in the posting text"}]


def test_hallucinated_skills_never_reach_statistics_and_are_recorded():
    model = FakeSkillModel(echo_literal(extra=("Snowflake", "Kubernetes", "Leadership")))
    state = run(10, skills_llm=model, tid="hallu")
    stats = {s["skill"] for s in state["analysis"]["statistics"]["skills"]["skills"]}
    assert stats == {"SQL", "Python", "Power BI"}
    assert state["analysis"]["skill_extraction"]["rejected_count"] == 30
    assert any("rejected because they do not appear" in x for x in state["brief"]["run_notes"]["limitations"])


def test_invented_and_skipped_posting_ids():
    def respond(payload):
        ids = [p["posting_id"] for p in payload]
        return SkillBatchExtraction(postings=[PostingSkills(posting_id="FAKE-ID", skills=["SQL"])] +
                                    [PostingSkills(posting_id=i, skills=["SQL"]) for i in ids[1:]])  # skips ids[0]
    state = run(5, skills_llm=FakeSkillModel(respond), tid="ids")
    ext = state["analysis"]["skill_extraction"]
    assert ext["unknown_ids_from_model"] == ["FAKE-ID"]
    assert ext["rule_fallback_posting_ids"] == ["p000"]  # skipped posting matched by rules, and recorded
    assert next(p for p in state["postings"] if p["id"] == "p000")["skills_raw"] == ["SQL", "Python", "Power BI"]
    assert "FAKE-ID" not in {p["id"] for p in state["postings"]}


@pytest.mark.parametrize("skill,text,expected", [
    ("SQL", "Strong sql skills", ("sql", "literal")),
    ("C++", "Modern C++ and C#", ("C++", "literal")),
    ("R", "R&D lab", (None, "not found in the posting text")),
    ("R", "Python or R for statistics", ("R", "literal")),
    ("PostgreSQL", "We use Postgres", ("Postgres", "alias")),
    ("Snowflake", "SQL and Python", (None, "not found in the posting text")),
    ("experience building scalable data pipelines end to end", "experience building scalable data pipelines end to end",
     (None, "not a skill-like phrase")),
])
def test_locate_skill(skill, text, expected):
    assert locate_skill(skill, text) == expected


def test_validate_batch_unit():
    out = SkillBatchExtraction(postings=[PostingSkills(posting_id="x", skills=["SQL", "Rust"])])
    res = validate_batch(out, [{"id": "x", "text": "SQL only"}, {"id": "y", "text": "Python"}])
    assert res["skills"] == {"x": ["SQL"]} and res["missing_ids"] == ["y"]
    assert res["rejected"] == [{"posting_id": "x", "skill": "Rust", "reason": "not found in the posting text"}]


# --- failures ------------------------------------------------------------------------------

def test_malformed_output_uses_the_fallback_model():
    primary = FakeSkillModel(failing(OutputParserException("not JSON")))
    backup = FakeSkillModel(echo_literal())
    state = run(60, skills_llm=primary, fallback=backup, tid="fb")
    ext = state["analysis"]["skill_extraction"]
    assert ext["statuses"] == {"fallback model": 2} and ext["failed_batches"] == []
    assert any("used the fallback model" in x for x in state["brief"]["run_notes"]["limitations"])


@pytest.mark.parametrize("exc", [TimeoutError("timed out"), OutputParserException("bad"), ValueError("schema")])
def test_failed_batches_fall_back_to_rules_and_are_disclosed(exc):
    state = run(60, skills_llm=FakeSkillModel(failing(exc)), fallback=FakeSkillModel(failing(exc)), tid=f"fail-{type(exc).__name__}")
    ext = state["analysis"]["skill_extraction"]
    assert [b["batch_index"] for b in ext["failed_batches"]] == [0, 1]
    assert len(ext["rule_fallback_posting_ids"]) == 60
    sql = next(s for s in state["analysis"]["statistics"]["skills"]["skills"] if s["skill"] == "SQL")
    assert sql["n_postings"] == 60  # not silently zero
    lims = " ".join(state["brief"]["run_notes"]["limitations"])
    assert "Skill extraction failed for batch(es) 1, 2 of 2" in lims and type(exc).__name__ in lims
    skill_insights = [i for i in state["brief"]["insights"] if i["dimension"] == "skills"]
    assert skill_insights and all(i["data_quality"] == "limited" for i in skill_insights)
    assert all(any("rule-based fallback" in n for n in i["quality_notes"]) for i in skill_insights)


def test_only_the_failing_batch_falls_back():
    def respond(payload):
        if any(p["posting_id"] == "p100" for p in payload):
            raise TimeoutError("batch 3 timed out")
        return echo_literal()(payload)
    state = run(160, skills_llm=FakeSkillModel(respond), tid="partial")
    ext = state["analysis"]["skill_extraction"]
    assert ext["statuses"] == {"model": 3, "failed; rule-based fallback": 1}
    assert [b["batch_index"] for b in ext["failed_batches"]] == [2]
    assert len(ext["rule_fallback_posting_ids"]) == 50


def test_postings_without_text_are_recorded_not_sent():
    batch = [raw_job("t1", description=None), raw_job("t2")]
    model = FakeSkillModel(echo_literal())
    state = run(batch=batch, skills_llm=model, tid="notext")
    assert model.batch_sizes == [1]
    assert state["analysis"]["skill_extraction"]["no_text_posting_ids"] == ["t1"]


def test_without_a_model_rules_are_used_and_labelled():
    state = run(5, skills_llm=None, tid="nomodel")
    assert state["analysis"]["skill_extraction"]["statuses"] == {"rules (no model configured)": 1}
    assert any("known skill name literally appears" in x for x in state["brief"]["run_notes"]["limitations"])


def test_zero_relevant_postings_skip_extraction():
    state = run(batch=[raw_job("z1", title="Sales Executive")], skills_llm=FakeSkillModel(echo_literal()), tid="zero")
    assert state.get("skill_batches", []) == [] and state["brief"] is None


# --- existing samples still load with the new schema ---------------------------------------

@pytest.mark.parametrize("name", ["data-analyst-bangalore", "engineer-texas"])
def test_public_samples_validate_and_record_batched_skill_extraction(name):
    import json
    import re
    brief = MarketBrief.model_validate_json((SAMPLES / name / "brief.json").read_text())
    se = brief.run_notes.skill_extraction
    assert se is not None and se["batches"] >= 1 and sum(se["statuses"].values()) == se["batches"]
    assert set(se["statuses"]) <= {"model", "fallback model", "failed; rule-based fallback",
                                   "rules (no model configured)", "no_text"}
    # every skill's posting ids are analysed postings (the model validator enforces this too)
    analysed = set(brief.statistics.posting_ids)
    assert all(set(s.posting_ids) <= analysed for s in brief.statistics.skills.skills)
    # the public postings file holds metadata only: no descriptions or tracking
    public = (SAMPLES / name / "postings.json").read_text()
    rows = json.loads(public)["postings"]
    assert {r["id"] for r in rows if r["status"] == "analysed"} == analysed
    assert not any("description" in r for r in rows)
    assert not re.search(r"adref|utm_|app_id|app_key", public)


@pytest.mark.parametrize("term", ["analytics", "Reporting", "AI", "automation", "dashboards"])
def test_generic_single_terms_are_rejected(term):
    assert locate_skill(term, f"We value {term} and SQL") == (None, "generic term, not a specific skill")


def test_specific_multi_word_skills_are_kept():
    assert locate_skill("project management", "Strong project management skills")[1] == "literal"
    assert locate_skill("Data Analytics", "Data Analytics experience")[1] == "literal"


def test_max_concurrency_is_passed_to_langgraph():
    from scout.runner import _config
    assert _config("t", 2) == {"configurable": {"thread_id": "t"}, "max_concurrency": 2}
    assert _config("t") == {"configurable": {"thread_id": "t"}}


def test_runs_with_limited_concurrency_give_the_same_result():
    from scout.runner import start_run
    deps, _ = make_deps([[raw_job(f"p{i:03d}") for i in range(150)], [], []])
    deps.skills_llm = FakeSkillModel(echo_literal())
    graph = build_graph(deps)
    a = start_run(graph, "Data Analyst, Bangalore", "conc-1", max_concurrency=1)
    b = run(150, skills_llm=FakeSkillModel(echo_literal()), tid="conc-default")
    assert a["analysis"]["statistics"]["skills"] == b["analysis"]["statistics"]["skills"]


def test_dictionary_adds_known_skills_the_model_missed_but_never_invents():
    batch = [raw_job("u1", description="Must know SQL, Tableau and Looker. Bonus: dbt.")]
    model = FakeSkillModel(lambda p: SkillBatchExtraction(postings=[PostingSkills(posting_id="u1", skills=["dbt"])]))
    state = run(batch=batch, skills_llm=model, tid="union")
    skills = next(p for p in state["postings"] if p["id"] == "u1")["skills_raw"]
    assert skills == ["dbt", "SQL", "Tableau", "Looker"]  # model's find first, then known skills it missed
    assert all(s in batch[0]["description"] for s in skills)
    assert state["analysis"]["skill_extraction"]["dictionary_added"] == 3
