"""Deterministic skill extraction from snippets: only what is literally in the text."""

import json
from pathlib import Path

import pytest

from scout.analysis.skill_extraction import extract_known_skills
from scout.analysis.skills import normalize_skill

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "adzuna" / "in_data_analyst_bangalore_p1.json").read_text())


def test_matches_are_literal_substrings_of_the_text():
    text = "Strong SQL and Python; dashboards in Power BI or Tableau; PostgreSQL a plus."
    found = extract_known_skills(text)
    assert found == ["SQL", "Python", "Power BI", "Tableau", "PostgreSQL"]
    assert all(s in text for s in found)


@pytest.mark.parametrize("text,expected", [
    ("Experience with C++ and C# on .NET", ["C++", "C#", ".NET"]),
    ("Node.js services on AWS with Docker and k8s", ["Node.js", "AWS", "Docker", "k8s"]),
    ("MS Excel and advanced excel skills", ["MS Excel", "advanced excel"]),
    ("Postgres or MySQL", ["Postgres", "MySQL"]),
    ("statistical analysis and data visualisation", ["statistical analysis", "data visualisation"]),
])
def test_known_variants(text, expected):
    assert extract_known_skills(text) == expected


@pytest.mark.parametrize("text", [
    "R&D team in Bangalore",              # 'R' alone is too ambiguous
    "Join us to excel at communication",  # 'excel' used as a verb
    "We use JavaScript-free tooling",     # substring traps: 'JavaScript' found, never 'Java'
    "mysql",                              # 'sql' must not match inside 'mysql'
])
def test_ambiguous_or_embedded_words_are_not_invented(text):
    found = extract_known_skills(text)
    assert "R" not in found and "Java" not in found
    assert [normalize_skill(s) for s in found] in ([], ["JavaScript"], ["MySQL"], ["Communication"])


def test_empty_and_none_text():
    assert extract_known_skills(None) == [] and extract_known_skills("") == []


def test_postings_without_a_description_yield_no_skills():
    # The public fixture deliberately has no descriptions (see DATA_NOTICE.md): nothing may be invented.
    assert all("description" not in r for r in FIXTURE["results"])
    assert extract_known_skills(None) == []
