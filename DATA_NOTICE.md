# Data notice

## Source and attribution

Job postings, salary figures and match counts in this project come from **The Adzuna API**
(https://www.adzuna.in for India, https://www.adzuna.com for the United States).
**Jobs by Adzuna.** Every published brief carries this attribution, and every posting it cites
links to its Adzuna page.

## What this repository contains

| Location | Contents |
|---|---|
| `tests/fixtures/adzuna/in_data_analyst_bangalore_p1.json` | A **minimal** fixture derived from one real API response: id, title, employer name, location, date, contract fields, salary fields and the Adzuna link (tracking parameters removed). No description text, coordinates, category, internal markers or Adzuna's aggregate mean. |
| `samples/*/postings.json` | Metadata only: id, title, employer, location, date, source link, salary fields, skills found, and which claims each posting supports. No descriptions or raw API records. |
| `samples/*/brief.md`, `brief.json` | Statistics computed from the postings, each traceable to posting ids. |

The complete raw API responses used during development are kept **outside** the repository and
are not published. Cached responses live under `runs/`, which is git-ignored.

## Terms of use: open question

Adzuna's API terms ask API users to label displayed adverts "Jobs by Adzuna" and to credit
"The Adzuna API", with a link, wherever salary or vacancy data is published. They also describe
licensing for ongoing commercial, government and academic use. This project does **not** assume
that attribution alone authorises redistributing Adzuna content, which is why the repository
keeps only the minimum metadata needed to trace the analysis. Anyone reusing this data should
check Adzuna's current terms (https://developer.adzuna.com/docs/terms_of_service) for their own use.

## Earlier commit

Commit `261f80c` (pushed on 2026-12-12) contains an earlier version of the fixture with the ten
~500-character description snippets and Adzuna's internal fields. The fixture was minimised in a
later commit. Public history was deliberately **not** rewritten. If Adzuna asks for the content to
be removed, the remedy would be rewriting that history, which needs the repository owner's decision.
