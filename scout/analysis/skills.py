"""Skill normalization and counting.

* Each raw skill string is cleaned (case, whitespace, surrounding punctuation)
  and mapped through an alias table to one canonical name.
* Unknown skills are kept, grouped case-insensitively, displayed as first seen.
* A skill is counted at most once per posting, however often it is mentioned.
* Every raw mention is kept with its normalized form, for traceability.
"""

from __future__ import annotations

import re
from collections import defaultdict

from scout.analysis.text import clean
from scout.models.posting import JobPosting
from scout.models.stats import SkillAnalysis, SkillMention, SkillStat

# canonical name -> known variants (compared after clean())
SKILL_ALIASES: dict[str, list[str]] = {
    "PostgreSQL": ["postgres", "postgresql", "postgre sql", "postgre", "psql", "postgres sql"],
    "MySQL": ["mysql", "my sql"],
    "SQL": ["sql"],
    "Python": ["python", "python3", "python 3"],
    "R": ["r", "r programming", "r language"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js", "java script"],
    "TypeScript": ["typescript", "ts"],
    "Node.js": ["node", "nodejs", "node.js", "node js"],
    "React": ["react", "reactjs", "react.js"],
    "Go": ["golang", "go lang"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp", "c sharp"],
    ".NET": [".net", "dotnet", "dot net"],
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["power bi", "powerbi", "microsoft power bi", "ms power bi"],
    "Tableau": ["tableau"],
    "Looker": ["looker"],
    "Machine Learning": ["machine learning", "ml"],
    "Statistics": ["statistics", "statistical analysis"],
    "Data Visualization": ["data visualization", "data visualisation", "data viz"],
    "Apache Spark": ["spark", "apache spark"],
    "PySpark": ["pyspark"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Git": ["git"],
    "AutoCAD": ["autocad", "auto cad"],
    "Communication": ["communication", "communication skills"],
}
_ALIAS_LOOKUP = {variant: canonical for canonical, variants in SKILL_ALIASES.items() for variant in variants}
# Strip bullets/punctuation at the edges. A leading '.' is kept ('.NET'); '+' and '#' are kept ('C++', 'C#').
_EDGE_PUNCT = re.compile(r"^[\s\-•*,;:()\[\]]+|[\s\-•*,;:.()\[\]]+$")


def skill_key(raw: str) -> str:
    return clean(_EDGE_PUNCT.sub("", raw or ""))


def normalize_skill(raw: str) -> str | None:
    """Canonical name for a raw skill string, or None if it is empty."""
    key = skill_key(raw)
    if not key:
        return None
    return _ALIAS_LOOKUP.get(key)  # None here means "unknown skill", handled by caller


def analyse_skills(postings: list[JobPosting]) -> SkillAnalysis:
    mentions: list[SkillMention] = []
    display_for_unknown: dict[str, str] = {}
    per_skill_ids: dict[str, list[str]] = defaultdict(list)
    per_skill_variants: dict[str, set[str]] = defaultdict(set)
    without_skills: list[str] = []

    for p in postings:
        seen_in_posting: set[str] = set()
        for raw in p.skills_raw:
            key = skill_key(raw)
            if not key:
                continue
            canonical = _ALIAS_LOOKUP.get(key)
            if canonical is None:  # unknown skill: group case-insensitively
                canonical = display_for_unknown.setdefault(key, _EDGE_PUNCT.sub("", raw).strip())
            mentions.append(SkillMention(posting_id=p.id, raw=raw, normalized=canonical))
            per_skill_variants[canonical].add(raw.strip())
            if canonical not in seen_in_posting:  # count once per posting
                seen_in_posting.add(canonical)
                per_skill_ids[canonical].append(p.id)
        if not seen_in_posting:
            without_skills.append(p.id)

    with_skills = len(postings) - len(without_skills)
    stats = [
        SkillStat(
            skill=skill, n_postings=len(ids),
            share=round(len(ids) / with_skills, 4) if with_skills else 0.0,
            posting_ids=ids, variants=sorted(per_skill_variants[skill]),
        )
        for skill, ids in per_skill_ids.items()
    ]
    stats.sort(key=lambda s: (-s.n_postings, s.skill.lower()))
    return SkillAnalysis(
        postings_with_skills=with_skills,
        postings_without_skills_ids=without_skills,
        skills=stats,
        mentions=mentions,
    )
