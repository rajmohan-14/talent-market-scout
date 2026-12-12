"""Find skills that literally appear in a posting's text.

Deterministic on purpose: Adzuna gives only a ~500-character snippet, so we
count a skill only when one of its known spellings is actually present in that
text. Nothing is inferred, and every match can be checked by reading the
snippet. Limitation (stated in every brief): skills outside the known list, or
beyond the snippet's cut-off, are not counted.
"""

from __future__ import annotations

import re

from scout.analysis.skills import SKILL_ALIASES

# Aliases too ambiguous to match in free text ("R", "ts", "ml", "node", "spark"...).
# They still normalize correctly when an extractor supplies them explicitly.
AMBIGUOUS_IN_TEXT = {"r", "ts", "js", "ml", "node", "spark", "go lang", "psql", "postgre"}

_PATTERNS: list[re.Pattern] = []
for _canonical, _variants in SKILL_ALIASES.items():
    for _v in sorted(_variants, key=len, reverse=True):
        if _v in AMBIGUOUS_IN_TEXT:
            continue
        body = re.escape(_v).replace(r"\ ", r"\s+")
        # word-ish boundaries that also work for 'c++', 'c#', '.net', 'node.js'
        _PATTERNS.append(re.compile(rf"(?<![\w.+#]){body}(?![\w+#])", re.IGNORECASE))
_EXCEL_VERB = re.compile(r"\bexcel\s+(?:in|at)\b", re.IGNORECASE)  # "excel at communication" is not the tool


def extract_known_skills(text: str | None) -> list[str]:
    """Return skill mentions exactly as written in the text, in order of appearance."""
    if not text:
        return []
    found: list[tuple[int, str]] = []
    taken: list[tuple[int, int]] = []
    for pat in _PATTERNS:
        for m in pat.finditer(text):
            if pat.pattern.lower().startswith(r"(?<![\w.+#])excel") and _EXCEL_VERB.match(text, m.start()):
                continue
            if any(s < m.end() and m.start() < e for s, e in taken):  # overlaps a longer match
                continue
            taken.append((m.start(), m.end()))
            found.append((m.start(), m.group(0)))
    return [s for _, s in sorted(found)]
