"""LLM-based intake with Python validation. The Groq model is replaced by a fake
structured-output model, so these tests make no network calls."""

import pytest
from langchain_core.exceptions import OutputParserException

from scout.graph import build_graph
from scout.models.intake import IntakeExtraction
from scout.runner import resume_run, start_run
from tests.graph_helpers import cfg, make_deps


class FakeIntakeModel:
    """with_structured_output() returns itself; invoke() returns respond(request) and counts calls."""

    def __init__(self, respond):
        self.respond, self.calls, self.schema = respond, 0, None

    def with_structured_output(self, schema, **kwargs):
        self.schema = schema
        return self

    def invoke(self, messages):
        self.calls += 1
        return self.respond(messages[-1].content)


def model(**fields):
    return FakeIntakeModel(lambda request: IntakeExtraction(**fields))


def graph_with(intake_llm, batches=(25,)):
    deps, client = make_deps(batches)
    deps.intake_llm = intake_llm
    return build_graph(deps), client


def run(graph, request, tid):
    return start_run(graph, request, tid)


def questions(result):
    return [q["field"] for q in result["__interrupt__"][0].value["questions"]] if "__interrupt__" in result else []


# --- the two sample requests -------------------------------------------------------

def test_clear_request_needs_no_clarification():
    m = model(role="Data Analyst", location="Bangalore", country_code="in")
    graph, client = graph_with(m)
    result = run(graph, "Data Analyst, Bangalore", "c1")
    assert questions(result) == [] and result["brief"] is not None
    assert (result["role"], result["location"], result["country"]) == ("Data Analyst", "Bangalore", "in")
    assert m.calls == 1 and m.schema is IntakeExtraction
    assert any("inferred from location 'Bangalore'" in n for n in result["intake_notes"])
    assert client.calls[0][1]["what"] == "Data Analyst"


def test_engineer_texas_requires_clarification_even_if_model_sees_no_problem():
    m = model(role="Engineer", location="Texas", country_code="us")  # model flags nothing
    graph, client = graph_with(m)
    result = run(graph, "Engineer, Texas", "c2")
    assert questions(result) == ["role", "location"] and client.calls == []


def test_model_cannot_invent_a_specialisation():
    m = model(role="Software Engineer", location="Texas", country_code="us")  # not in the request
    graph, _ = graph_with(m)
    result = run(graph, "Engineer, Texas", "c3")
    assert questions(result) == ["role", "location"]
    state = graph.get_state(cfg("c3")).values
    assert state["role"] == "Engineer"
    assert any("proposed role 'Software Engineer', which is not stated" in n for n in state["intake_notes"])


# --- missing fields ------------------------------------------------------------------

def test_missing_location_is_asked_for():
    result = run(graph_with(model(role="Data Analyst"))[0], "Data Analyst", "m1")
    assert questions(result) == ["location"]


def test_missing_role_is_asked_for_instead_of_using_a_junk_split():
    result = run(graph_with(model(location="Bangalore", country_code="in"))[0], "Looking to hire in Bangalore", "m2")
    assert questions(result) == ["role"]


# --- conflicts, seniority, currency ------------------------------------------------------

def test_remote_and_onsite_conflict_is_clarified_then_resolved():
    m = model(role="Data Analyst", location="Bangalore", country_code="in", work_mode="remote")
    graph, _ = graph_with(m)
    result = run(graph, "Remote or on-site Data Analyst in Bangalore", "w1")
    assert questions(result) == ["work_mode"]
    final = resume_run(graph, "w1", {"work_mode": "hybrid is fine"})
    assert final["work_mode"] == "hybrid" and final["brief"] is not None
    assert m.calls == 1


def test_hybrid_alone_is_not_a_conflict():
    m = model(role="Data Analyst", location="Bangalore", country_code="in", work_mode="hybrid")
    result = run(graph_with(m)[0], "Hybrid Data Analyst in Bangalore", "w2")
    assert questions(result) == [] and result["work_mode"] == "hybrid"


def test_seniority_from_request_shapes_the_search_title():
    m = model(role="Data Analyst", seniority="senior", location="Bangalore", country_code="in")
    graph, client = graph_with(m)
    result = run(graph, "Senior Data Analyst in Bangalore", "s1")
    assert result["seniority"] == "senior" and result["role"] == "Data Analyst"
    assert client.calls[0][1]["what"] == "Senior Data Analyst"


def test_model_seniority_not_in_text_is_ignored():
    m = model(role="Data Analyst", seniority="senior", location="Bangalore", country_code="in")
    result = run(graph_with(m)[0], "Data Analyst, Bangalore", "s2")
    assert result["seniority"] is None
    assert any("seniority 'senior', not supported" in n for n in result["intake_notes"])


def test_stated_currency_is_extracted_and_noted():
    m = model(role="Data Analyst", location="Bangalore", country_code="in", currency="USD")
    result = run(graph_with(m)[0], "Data Analyst in Bangalore, budget in USD", "cur1")
    assert result["currency"] == "USD"
    assert any("never converted" in n for n in result["intake_notes"])


def test_currency_not_in_request_is_ignored():
    m = model(role="Data Analyst", location="Bangalore", country_code="in", currency="EUR")
    result = run(graph_with(m)[0], "Data Analyst, Bangalore", "cur2")
    assert result["currency"] is None
    assert any("currency 'EUR' is not stated in the request" in n for n in result["intake_notes"])


# --- invalid or hallucinated country codes ---------------------------------------------------

@pytest.mark.parametrize("code,expected_note", [
    ("xx", "'xx' is not a valid ISO 3166-1 country code"),
    ("IND", "'IND' is not a valid ISO 3166-1 country code"),
    ("us", "Model suggested country 'us', which conflicts with 'in'; kept 'in'"),
])
def test_bad_country_codes_are_rejected(code, expected_note):
    m = model(role="Data Analyst", location="Bangalore", country_code=code)
    result = run(graph_with(m)[0], "Data Analyst, Bangalore", f"cc-{code}")
    assert result["country"] == "in" and questions(result) == []
    assert any(expected_note in n for n in result["intake_notes"])


def test_model_country_used_for_unknown_city_with_note():
    m = model(role="Data Analyst", location="Coimbatore", country_code="in")
    result = run(graph_with(m)[0], "Data Analyst, Coimbatore", "cc-model")
    assert result["country"] == "in"
    assert any("inferred by the intake model from 'Coimbatore'" in n for n in result["intake_notes"])


def test_uk_alias_maps_to_gb():
    m = model(role="Data Analyst", location="Leeds", country_code="uk")
    result = run(graph_with(m)[0], "Data Analyst, Leeds", "cc-uk")
    assert result["country"] == "gb"


def test_country_without_adzuna_coverage_is_asked_about():
    m = model(role="Data Analyst", location="Tokyo", country_code="jp")
    result = run(graph_with(m)[0], "Data Analyst, Tokyo", "cc-jp")
    assert questions(result) == ["country"]
    assert "not available" in result["__interrupt__"][0].value["questions"][0]["question"]


def test_unknown_city_without_model_country_asks_for_country():
    result = run(graph_with(model(role="Data Analyst", location="Coimbatore"))[0], "Data Analyst, Coimbatore", "cc-none")
    assert questions(result) == ["country"]


# --- model failures -------------------------------------------------------------------------

@pytest.mark.parametrize("error", [TimeoutError("groq timed out"), ConnectionError("service unavailable"),
                                   OutputParserException("malformed JSON")])
def test_model_failure_falls_back_to_rules(error):
    def boom(request):
        raise error
    m = FakeIntakeModel(boom)
    graph, client = graph_with(m)
    result = run(graph, "Data Analyst, Bangalore", f"fail-{type(error).__name__}")
    assert questions(result) == [] and result["brief"] is not None
    assert result["request_extraction"]["status"] == "failed"
    assert any(f"Intake model unavailable ({type(error).__name__})" in n for n in result["intake_notes"])


def test_schema_violating_output_is_rejected():
    m = FakeIntakeModel(lambda request: {"role": "Data Analyst", "seniority": "wizard"})  # not an allowed value
    result = run(graph_with(m)[0], "Data Analyst, Bangalore", "bad-schema")
    assert result["request_extraction"] == {"status": "failed", "reason": "ValidationError", "data": None}
    assert result["role"] == "Data Analyst"  # rule-based fallback


# --- interrupt / resume -----------------------------------------------------------------------

def test_resume_same_thread_reuses_extraction_without_a_second_llm_call():
    m = model(role="Engineer", location="Texas", country_code="us")
    graph, client = graph_with(m)
    run(graph, "Engineer, Texas", "r1")
    assert m.calls == 1
    second = resume_run(graph, "r1", {"role": "not sure", "location": "Austin"})  # vague role -> round 2
    assert questions(second) == ["role"] and m.calls == 1
    final = resume_run(graph, "r1", {"role": "Civil Engineer"})
    assert m.calls == 1  # one extraction for the whole run, across two pauses
    assert (final["role"], final["location"], final["country"]) == ("Civil Engineer", "Austin", "us")
    assert client.calls[0][1]["what"] == "Civil Engineer"
    notes = final["brief"]["run_notes"]["assumptions"]
    assert any("structured output from the intake model" in n for n in notes)


def test_notes_are_not_duplicated_across_intake_passes():
    m = model(role="Engineer", location="Texas", country_code="us")
    graph, _ = graph_with(m)
    run(graph, "Engineer, Texas", "r2")
    final = resume_run(graph, "r2", {"role": "Civil Engineer", "location": "whole state"})
    notes = final["brief"]["run_notes"]["assumptions"]
    assert len(notes) == len(set(notes))


@pytest.mark.parametrize("answer", ["whole state", "Whole state of Texas", "the entire state", "all of Texas",
                                    "statewide", "Entire state of Texas."])
def test_statewide_answers_keep_the_state_as_location(answer):
    m = model(role="Engineer", location="Texas", country_code="us")
    graph, client = graph_with(m)
    run(graph, "Engineer, Texas", f"sw-{answer}")
    final = resume_run(graph, f"sw-{answer}", {"role": "Software Engineer", "location": answer})
    assert (final["role"], final["location"], final["country"]) == ("Software Engineer", "Texas", "us")
    assert client.calls[0][1]["where"] == "Texas"


@pytest.mark.parametrize("answer", ["Austin", "Dallas, TX", "Houston"])
def test_city_answers_replace_the_state(answer):
    m = model(role="Engineer", location="Texas", country_code="us")
    graph, _ = graph_with(m)
    run(graph, "Engineer, Texas", f"city-{answer}")
    final = resume_run(graph, f"city-{answer}", {"role": "Software Engineer", "location": answer})
    assert final["location"] == answer


# --- optional details sent by the web form after ' | ' ---------------------------------

def test_details_after_separator_are_not_part_of_role_or_location():
    from scout.nodes.intake import parse_request
    assert parse_request("Data Analyst, Bangalore | Work mode: remote | Currency: INR") == ("Data Analyst", "Bangalore")
    assert parse_request("Data Analyst, St. Louis") == ("Data Analyst", "St. Louis")  # unchanged otherwise


def test_form_details_are_read_by_the_rule_path_without_a_model():
    graph, client = graph_with(None)
    result = run(graph, "Senior Data Analyst, Bangalore | Work mode: remote | Currency: INR", "form-rules")
    assert questions(result) == []
    assert (result["role"], result["location"], result["country"]) == ("Senior Data Analyst", "Bangalore", "in")
    assert (result["seniority"], result["work_mode"], result["currency"]) == ("senior", "remote", "INR")
    assert client.calls[0][1]["where"] == "Bangalore"


def test_form_details_are_validated_when_the_model_extracts_them():
    m = model(role="Senior Data Analyst", location="Bangalore", country_code="in", work_mode="remote",
              currency="INR", seniority="senior")
    graph, _ = graph_with(m)
    result = run(graph, "Senior Data Analyst, Bangalore | Work mode: remote | Currency: INR", "form-model")
    assert (result["work_mode"], result["currency"], result["seniority"]) == ("remote", "INR", "senior")
