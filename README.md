# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph** and **LangChain** that turns a hiring request
(e.g. "Data Analyst, Bangalore") into an evidence-backed talent market brief from real job postings
(**The Adzuna API**), using **Groq** (`openai/gpt-oss-120b`) for language understanding and tool calling.

Every number in a brief is computed in Python from fetched postings and carries the posting ids it
came from. The LLM interprets the request and chooses search arguments; it never produces statistics.

> Work in progress: the write-up and the second sample run are still being added.

## How it works

```
START → intake ─(clear?)─ yes ─→ plan_search → fetch ─(≥20 unique postings?)─ yes ─→ analyse → write_brief → END
          ↑         │ no                         ↑   │ no (≤2 retries)
     ask_user ← generate_questions             broaden
     (interrupt)
```

| Node | What it does |
|---|---|
| `intake` | Groq structured output (`IntakeExtraction`) extracts role, seniority, location, country, work mode, currency, **once per run**. Python validates every field (grounded in the request text, valid ISO codes, Adzuna coverage) and alone decides what is unclear. |
| `generate_questions` / `ask_user` | 1–3 questions; `ask_user` pauses with `interrupt()` and resumes with `Command(resume=...)` on the same `thread_id` (MemorySaver checkpointer). |
| `plan_search` / `broaden` | Search plan; each retry widens one thing (title, then location), never the 30-day window. |
| `fetch` | The model is bound to the `search_jobs` `@tool` and chooses the call; Python enforces country, location, 30 days and 50 results. |
| `analyse` | Conservative title relevance check, skills that literally appear in snippets, salary/demand/skill statistics. |
| `write_brief` | Pydantic `MarketBrief` that rejects untraceable posting ids, count mismatches and confidence labels that break the rules; Markdown rendering. |

## Setup

Requires Python 3.11+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill in ADZUNA_APP_ID, ADZUNA_APP_KEY, GROQ_API_KEY
python scripts/check_env.py   # prints set / NOT SET, never the values
pytest                        # offline: no API calls
```

## Running

```bash
python run.py "Data Analyst, Bangalore"                       # clear request: no questions
python run.py "Engineer, Texas"                               # asks clarifying questions
python run.py "Data Analyst, Bangalore" --save samples/my-run # save brief.md, brief.json, postings.json, run.json
python run.py "Data Analyst, Bangalore" --fixture tests/fixtures/adzuna/in_data_analyst_bangalore_p1.json  # 0 API calls
```

**Adzuna call budget.** Every outbound request is recorded in `runs/api_usage.log` before it is sent.
A run sends at most `--max-api-calls` requests (default 3), and the last 6 calls of the 25-call trial
allowance are reserved unless `--allow-reserve` is given. Responses are cached for 24 hours under
`runs/cache/`, and a cache hit costs nothing.

## Design choices worth knowing

- **LLM extracts, Python decides.** Clarifying questions come from deterministic checks; a model value
  that is not stated in the request (e.g. "Software Engineer" for "Engineer") is ignored and noted.
- **No invented numbers.** Statistics are pure Python; every insight's posting ids must equal those of the
  statistic it comes from, and each cited posting is re-checked against the fetched data.
- **Salaries.** Employer-disclosed and Adzuna-estimated pay are never mixed; currencies are never converted;
  only monthly→annual (×12) is applied. India-endpoint salaries are treated as annual INR, an *observed,
  configurable convention* (period seen on 4/4 Adzuna pages; INR explicit on 2/4, inferred on 2/4), not an
  Adzuna guarantee. Other countries stay "unknown period" until verified the same way.
- **Hiring outlook** is a directional, demand-side rule (Adzuna's reported match count plus employer breadth);
  candidate supply is not measured.

## Data

Jobs by Adzuna. See [DATA_NOTICE.md](DATA_NOTICE.md) for what this repository contains and the open
question on redistribution terms.
