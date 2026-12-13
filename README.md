# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph** and **LangChain** that turns a hiring request
(e.g. "Data Analyst, Bangalore") into an evidence-backed talent market brief from real job postings
(**The Adzuna API**), using **Groq** (`openai/gpt-oss-120b`) for language understanding and tool calling.

Every number in a brief is computed in Python from fetched postings and carries the posting ids it
came from. The LLM interprets the request, chooses search arguments and extracts skills from posting
snippets (each skill is kept only if it appears in that posting's text); it never produces statistics.

Run it from the command line or from a small web dashboard (see [Dashboard](#dashboard)).

## How it works

```
START → intake ─(clear?)─ yes ─→ plan_search ─(review?)─→ [approve_plan] → fetch ─(≥20 unique postings?)─ yes ─→ prepare_analysis
          ↑         │ no                          (interrupt, optional)       ↑   │ no (≤2 retries)                    │ Send × N batches
     ask_user ← generate_questions                                        broaden                          extract_skills (parallel)
     (interrupt)                                                                                                     │
                                                                                                     analyse → write_brief → END
```

| Node | What it does |
|---|---|
| `intake` | Groq structured output (`IntakeExtraction`) extracts role, seniority, location, country, work mode, currency, **once per run**. Python validates every field (grounded in the request text, valid ISO codes, Adzuna coverage) and alone decides what is unclear. It also reads and saves remembered preferences (see below). |
| `generate_questions` / `ask_user` | 1–3 questions; `ask_user` pauses with `interrupt()` and resumes with `Command(resume=...)` on the same `thread_id` (MemorySaver checkpointer). |
| `plan_search` / `broaden` | Drafts the whole plan before fetching: title variants (requested, then without seniority words), locations (requested, then the whole country), last 30 days, target of 20 relevant postings, as ordered steps. Each retry moves to the next step; the 30-day window is never widened. |
| `approve_plan` | Optional second pause (`--review-plan`, dashboard checkbox): `interrupt()` shows the plan; resume with approve, or edit the title/location (the plan is rebuilt with the same rules). |
| `fetch` | The model is bound to the `search_jobs` `@tool` and chooses the call; Python enforces country, location, 30 days and 50 results. |
| `prepare_analysis` / `extract_skills` | Conservative title relevance check, then batches of 25 postings fanned out with LangGraph `Send`; each batch is one Groq structured-output call (fallback model, then rule matching on failure). Python keeps a skill only if it appears in that posting's text. |
| `analyse` | Merges the batches in order and computes the salary, demand and skill statistics in Python. |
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
python run.py "Senior Data Analyst, Bangalore" --review-plan  # pause to approve or edit the search plan
python run.py "Data Analyst, Bangalore | Currency: INR"       # INR is remembered for later requests
python run.py --forget-preferences                            # clear remembered preferences (--no-memory skips them)
```

**Adzuna call budget.** Every outbound request is recorded in `runs/api_usage.log` before it is sent.
A run sends at most `--max-api-calls` requests (default 3), and the last 6 calls of the 25-call trial
allowance are reserved unless `--allow-reserve` is given. Responses are cached for 24 hours under
`runs/cache/`, and a cache hit costs nothing.

## Dashboard

A web UI over the same graph: start research, answer the clarifying questions when the run pauses,
follow real progress (stages, search attempts, skill batches), then explore the brief: KPIs, hiring
outlook, insights with confidence, skills and pay charts, and the postings behind every number.

```bash
python -m scout.web                      # http://127.0.0.1:8000 ; up to 3 Adzuna calls per run
python -m scout.web --max-api-calls 0    # cache only: only searches cached in the last 24 h return data
python -m scout.web --port 8080 --no-llm # rule-based intake and planned searches, no Groq calls
```

- **Same engine as the CLI.** The API (`scout/web/`) only validates input and calls `stream_run` /
  `stream_resume`; it adds no analysis. Optional seniority, work mode and currency are sent as request
  text (`Data Analyst, Bangalore | Work mode: remote | Currency: INR`) and read by the normal intake.
- **Pause and resume.** Each run has its own graph and `MemorySaver` under its `thread_id`. When
  `ask_user` calls `interrupt()`, the UI shows the questions; answers resume that same thread with
  `Command(resume=...)`. Runs live in server memory: after a restart the UI says the run is gone.
- **Plan review** (checkbox, on by default) adds the second pause: the plan's steps are shown and you
  approve them or edit the title and location before any search is sent.
- **Remembered preferences** appear under the form with a Forget button (`--no-memory` turns memory off).
- **Progress is never simulated.** Stages, attempts and batches come from graph nodes that have finished.
- **Exports** (`report.json`, `report.md`) are the backend's own output, byte for byte, as with `--save`.
- **Examples** tab shows the committed `samples/`, labelled as saved runs, never as live results.

API: `GET /api/status`, `POST /api/runs`, `GET /api/runs/{id}`, `POST /api/runs/{id}/answers`,
`GET /api/runs/{id}/postings`, `GET /api/runs/{id}/report.json|report.md`, `GET|DELETE /api/preferences`,
`GET /api/samples[/{name}]`, `GET /api/samples/{name}/brief.json|brief.md`.

## Long-term memory

A LangGraph Store (`graph.compile(store=...)`) remembers the **currency** and **work mode** you state,
under `("preferences", user_id)`. When a later request leaves them out, intake uses the remembered
value and says so in the run notes; anything you state in the request wins and replaces it. Nothing
inferred is saved, nothing is converted, and a conflicting request is still asked about. The CLI and
dashboard use the official SQLite store at `runs/memory.sqlite` (git-ignored), so preferences survive
between runs; tests use `InMemoryStore`.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest                     # includes browser tests when Chrome/Chromium is installed (else skipped)
```

All tests run offline with scripted Adzuna clients and fake models: no API calls.

## Design choices worth knowing

- **LLM extracts, Python decides.** Clarifying questions come from deterministic checks; a model value
  that is not stated in the request (e.g. "Software Engineer" for "Engineer") is ignored and noted.
- **No invented numbers.** Statistics are pure Python; every insight's posting ids must equal those of the
  statistic it comes from, and each cited posting is re-checked against the fetched data.
- **Salaries.** Employer-disclosed and Adzuna-estimated pay are never mixed; currencies are never converted;
  only monthly→annual (×12) is applied. India-endpoint salaries are treated as annual INR, an *observed,
  configurable convention* (period seen on 4/4 Adzuna pages; INR explicit on 2/4, inferred on 2/4), not an
  Adzuna guarantee; US salaries likewise as annual USD (7/7 readable pages say "per year"; USD inferred from "$").
  Other countries stay "unknown period" until verified the same way.
- **Hiring outlook** is a directional, demand-side rule (Adzuna's reported match count plus employer breadth);
  candidate supply is not measured.

## Data

Jobs by Adzuna. See [DATA_NOTICE.md](DATA_NOTICE.md) for what this repository contains and the open
question on redistribution terms.
