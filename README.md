# Talent Market Scout

**An AI research agent that turns a hiring request such as "Data Analyst, Bangalore" into an evidence-backed talent market brief: how many jobs are open, what they pay, which skills employers ask for, and how hard the role is likely to be to hire.**

It is built as an explicit [LangGraph](https://github.com/langchain-ai/langgraph) state machine. The agent asks the user when a request is unclear, lets them approve the search plan, calls a real jobs API through a LangChain tool, extracts skills with an LLM in parallel batches, and computes every statistic in Python so each number in the brief can be traced back to the postings behind it.

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.3-1C3C3C)
![LangChain](https://img.shields.io/badge/LangChain-core%201.9-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-dashboard-009688?logo=fastapi&logoColor=white)
![Jobs data](https://img.shields.io/badge/jobs%20data-Adzuna%20API-0066CC)

[Run it locally](#getting-started) · [Example briefs](#example-results) · [Architecture](#architecture) · [Engineering decisions](#engineering-decisions) · [Write-up](WRITEUP.md)

> Runs locally (CLI and web dashboard). There is no public deployment; see [why](#engineering-decisions).

---

## What it does

A customer success manager is asked by a client: *how competitive is this role here, what should we pay, and what should the job description lead with?* Answering by hand takes hours and is rarely backed by evidence. Talent Market Scout answers it from live postings:

1. **Understands the request.** It extracts role, location, country, seniority, work mode and currency, and **pauses to ask** when something is ambiguous ("Engineer" could be software, civil or mechanical; "Texas" could be the state or a city).
2. **Plans and searches.** It drafts a search plan (title variants, locations, 30-day window, target size), optionally **pauses for approval**, then fetches real postings from the [Adzuna API](https://developer.adzuna.com/) through a tool the model calls, de-duplicates them and broadens at most twice if there are too few.
3. **Analyses.** It extracts skills with an LLM in parallel batches, and computes demand, pay and skill statistics in Python.
4. **Writes a brief** as validated JSON and readable Markdown, with a summary, insights tagged High/Medium/Low confidence and the number of postings behind each, recommendations (title, salary band, lead skills), a hiring outlook, and run notes that record every question, assumption and search attempt.

From the saved Bangalore run (cached Adzuna data, 12 Dec 2026):

> Adzuna reports 211 matching postings for Data Analyst in Bangalore from the last 30 days; this run analysed 49 unique postings from 44 distinct employers. Employer-disclosed pay from 6 postings puts the middle 50% at INR 1,100,000 - 1,562,500 per year. Only 9 of 49 postings (18%) name a specific skill in their snippet; among them, the most requested are SQL (4), Power BI (2) and Python (2).

Every figure in that paragraph is linked to posting IDs in [`brief.json`](samples/data-analyst-bangalore/brief.json), and each insight's confidence follows a stated rule.

## Engineering highlights

| Capability | Why it matters |
|---|---|
| **LangGraph `StateGraph` with a typed state** (`scout/state.py`) | Every step reads and writes named, typed fields; routing decisions are conditional edges in the graph, not hidden in prompts. |
| **Two human-in-the-loop pauses** with `interrupt()` and `Command(resume=...)` | The run stops at the right moment (before anything is searched), and resumes on the same `thread_id` from the checkpoint (`MemorySaver`). |
| **Tool calling** with a LangChain `@tool` bound to the model | The model chooses the search call; Python guardrails enforce country, location, the 30-day window and page size. |
| **LLM extracts, Python decides** | Groq structured output (Pydantic schemas) extracts request fields and skills; Python validates them and alone decides what to ask, what counts and what each confidence label is. |
| **Parallel skill extraction with LangGraph `Send`** | Postings are split into batches of 25 and fanned out in parallel; results merge in order regardless of finishing order. |
| **Deterministic statistics** | Salary medians, the middle 50%, disclosure share, recency and employer counts are plain Python, so they are reproducible and auditable. |
| **Evidence-linked brief** | A Pydantic `MarketBrief` validator rejects any insight whose posting IDs do not equal those of its source statistic, and every cited posting is re-checked against the fetched data. |
| **Defensive data handling** | Employer-disclosed and estimated salaries are never mixed; currencies are never converted; unknown periods are excluded, not guessed. |
| **Budget-aware API client** | A local ledger, a per-run cap, a protected reserve and a 24-hour cache keep a 25-call trial key usable; tracking data and credentials are kept out of logs and files. |
| **Failure handling** | Retries, a fallback model, rule-based fallbacks, and a "no results" report instead of an invented brief. |
| **Long-term memory with a LangGraph Store** | Currency and work mode you state are remembered across runs (SQLite) and used, with disclosure, when a later request leaves them out. |
| **Web dashboard** (FastAPI + one static page) | Shows real progress, both pauses, the brief, and the postings behind every finding. |

## Architecture

```mermaid
flowchart TD
    req(["Hiring request"]) --> intake["intake<br/>structured extraction + validation"]
    intake -->|"unclear"| gq["generate_questions"]
    gq --> ask[/"ask_user<br/>interrupt()"/]
    ask -->|"Command(resume=answers)"| intake
    intake -->|"clear"| plan["plan_search<br/>ordered plan: titles, locations, 30 days, target"]
    plan -->|"review on"| approve[/"approve_plan<br/>interrupt()"/]
    plan -->|"review off"| fetch
    approve -->|"Command(resume=approve or edit)"| fetch["fetch<br/>model calls the search_jobs tool"]
    fetch -->|"too few postings, retries left"| broaden["broaden<br/>next planned step"]
    broaden --> fetch
    fetch -->|"enough, or retries used"| prep["prepare_analysis<br/>relevance check, batches of 25"]
    prep -->|"Send x N"| skills["extract_skills<br/>one LLM call per batch, in parallel"]
    prep -->|"nothing relevant"| analyse
    skills --> analyse["analyse<br/>merge batches, Python statistics"]
    analyse --> brief["write_brief<br/>Pydantic MarketBrief + Markdown"]
    brief --> out(["brief.json + brief.md"])
```

The graph is defined in [`scout/graph.py`](scout/graph.py); every node lives in [`scout/nodes/`](scout/nodes).

### From request to report

1. **`intake`** calls Groq once per run with structured output (`IntakeExtraction`). Python then checks every field: is it grounded in the request text, a valid ISO code, a country Adzuna covers? A model value the user never wrote (for example "Software Engineer" for "Engineer") is ignored and noted. Python, not the model, produces the list of ambiguities.
2. **Clarification.** If anything is unclear, `generate_questions` writes 1–3 targeted questions and `ask_user` pauses. After at most two rounds the agent stops asking and records the default it used as an assumption.
3. **`plan_search`** drafts the full plan before anything is fetched, as ordered steps: the requested title and location, then the title without seniority words, then the whole country. The 30-day window is never widened.
4. **`fetch`** binds the `search_jobs` tool to the model and lets it choose the call. Python keeps the model's title wording but enforces the plan's country, location, window and page size, and records any override. Postings are de-duplicated by ID and by identical content.
5. **`broaden`** moves to the next planned step when fewer than 20 unique postings were found, at most twice. The brief says when it continued with fewer. (The title relevance check runs later, in analysis.)
6. **Analysis.** `prepare_analysis` drops clearly unrelated titles and fans batches out with `Send`. `extract_skills` keeps a skill only if it literally appears in that posting's text, and `analyse` computes the statistics.
7. **`write_brief`** builds the `MarketBrief` (or a no-results report), validates it, and renders Markdown.

### Human in the loop

Both pauses use `interrupt()` inside a node and resume with `Command(resume=...)` on the same `thread_id`; the `MemorySaver` checkpointer holds the paused state.

- **Clarification** happens only when Python finds something unclear. A vague answer gets one more, more specific question.
- **Plan approval** is optional (`--review-plan` in the CLI, a checkbox in the dashboard that is on by default). The plan is shown before any search; the user approves it or edits the title and location, and the edit is rebuilt with the same planning rules. The country, the window and the retry limit cannot be changed there.

A request like "Engineer, Texas" with review on pauses twice on one thread: questions first, then the plan.

### Tool calling and the API budget

`search_jobs` (`scout/sources/adzuna_tool.py`) is a LangChain `@tool` that returns both a short text for the model and the postings as an artifact. Behind it, `AdzunaClient` counts every outbound request in `runs/api_usage.log` before sending it, caps each run (default 3 calls), protects the last 6 calls of the 25-call trial key, caches responses for 24 hours, retries timeouts and server errors once, and never retries HTTP 429. Credentials and tracking parameters are stripped from logs, caches and saved files.

### Parallel skill extraction

`prepare_analysis` splits relevant postings into batches of 25 (sized for Groq's free-tier token limit) and a conditional edge returns one `Send("extract_skills", batch)` per batch. Up to two batches run at once. Each result is appended to state through a reducer and merged in batch order, so finishing order never changes the output. A batch that fails falls back to a second model, then to dictionary matching, and the brief says so and lowers skill confidence. Batching is tested with 201 and 260 synthetic postings.

### Evidence and confidence

Every insight carries the IDs of the postings behind it and a reference to the statistic it came from; the `MarketBrief` validator rejects mismatches. Confidence is assigned by rule: **High** needs at least 30 supporting postings and consistent, good-quality data; **Medium** needs at least 10; fewer is **Low**. Wide salary spread, estimated salaries, or skills found in under half the postings cap a label at Medium. The thresholds live in [`scout/config.py`](scout/config.py) and are printed in every brief.

### Failure handling

| Situation | What happens |
|---|---|
| Adzuna timeout or 5xx | One retry (counted against the budget); then the attempt is logged with its error and the run continues |
| Adzuna 429 | Not retried, to protect the call budget; the attempt and its error are recorded in the brief |
| Call budget reached | The request is refused before anything is sent, and the brief records it |
| Malformed or failed LLM output | Skills: main model → fallback model (`qwen/qwen3.8-27b`) → dictionary matching. Intake: rule-based parsing. Search arguments: the planned arguments |
| Too few postings | Up to two planned broadenings, then the brief states the shortfall; no postings at all gives a no-results report, never an invented brief |
| Duplicate postings | Merged by ID or identical content; missing fields are filled and conflicts are reported |
| Missing or inconsistent salaries | Kept out of pay statistics with a reason (no salary, estimate, unknown currency or period); monthly pay is converted to annual, hourly is kept separate |

## Example results

Both runs were produced by this agent from cached Adzuna responses captured on 12 Dec 2026, and are committed as saved samples, not live results. Public files keep only minimal posting metadata (no descriptions), with Adzuna attribution.

### Data Analyst, Bangalore: a clear request

The request goes straight through without questions.

- **Demand:** Adzuna reports 211 matches; 49 unique postings analysed, from 44 distinct employers.
- **Pay:** 6 of 49 postings (12%) disclose an employer salary; median INR 1,275,000 per year, middle 50% INR 1,100,000–1,562,500 (Low confidence: only 6 salaries).
- **Skills:** only 9 of 49 snippets name a specific skill; SQL (4), Power BI (2), Python (2). The brief flags the low coverage.
- **Outlook:** Competitive. Medium volume, and 90% of postings come from distinct employers.

[`brief.md`](samples/data-analyst-bangalore/brief.md) · [`brief.json`](samples/data-analyst-bangalore/brief.json) · [`postings.json`](samples/data-analyst-bangalore/postings.json) · [`run.json`](samples/data-analyst-bangalore/run.json)

### Engineer, Texas: an ambiguous request

The agent pauses with two questions: which kind of engineer (answer: *Software Engineer*), and the whole state or a city (answer: *Whole state of Texas*).

- **Demand:** Adzuna reports 4,082 matches; 50 unique postings analysed, from 21 distinct employers.
- **Pay:** 8 of 50 postings disclose an employer salary; median USD 188,000 per year, middle 50% USD 149,375–207,500. The other 42 carry Adzuna *estimates* and are excluded from pay statistics.
- **Skills:** among 26 postings that name a skill, C++ and Machine Learning (8 each) lead, then Communication (5). The model's skill suggestions were checked against each posting's text, and 2 were rejected.
- **Outlook:** Competitive. High volume, but only 42% of postings come from distinct employers.

[`brief.md`](samples/engineer-texas/brief.md) · [`brief.json`](samples/engineer-texas/brief.json) · [`postings.json`](samples/engineer-texas/postings.json) · [`run.json`](samples/engineer-texas/run.json) · [US salary page check](docs/evidence/us_salary_page_check_2026-12-12.json)

The samples were generated before the plan-review pause and preference memory were added, so their run notes have no search-plan section.

## Getting started

### Prerequisites

- Python 3.11 or newer
- A free [Adzuna API](https://developer.adzuna.com/) app ID and key, and a [Groq](https://console.groq.com/) API key. These are needed only for live research; the examples and tests need neither.

### Install

```bash
git clone https://github.com/rajmohan-14/talent-market-scout.git
cd talent-market-scout
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Explore without any API calls

```bash
python -m scout.web --max-api-calls 0 --no-llm
```

Open http://127.0.0.1:8000 and choose **Examples** to browse both saved briefs, open the postings behind each finding, and download the JSON and Markdown. With `--max-api-calls 0` no Adzuna request is ever sent, and `--no-llm` skips Groq. You can also read the files in [`samples/`](samples) directly, or run the CLI on the saved Bangalore response:

```bash
python run.py "Data Analyst, Bangalore" --fixture tests/fixtures/adzuna/in_data_analyst_bangalore_p1.json --no-llm
```

### Configure credentials for live research

```bash
cp .env.example .env          # then fill in ADZUNA_APP_ID, ADZUNA_APP_KEY, GROQ_API_KEY
python scripts/check_env.py   # shows set / NOT SET for each key, never the values
```

`.env` is git-ignored. Keep keys out of commits, issues and screenshots.

### Command line

```bash
python run.py "Data Analyst, Bangalore"                        # clear request: no questions
python run.py "Engineer, Texas"                                # pauses with clarifying questions
python run.py "Senior Data Analyst, Bangalore" --review-plan   # also pause to approve or edit the plan
python run.py "Data Analyst, Bangalore" --save samples/my-run  # save brief.md, brief.json, postings.json, run.json
python run.py "Data Analyst, Bangalore | Currency: INR"        # INR is remembered for later requests
python run.py --forget-preferences                             # clear remembered preferences
```

Other options: `--max-api-calls N` (default 3), `--allow-reserve`, `--no-llm`, `--no-memory`.

### Web dashboard

```bash
python -m scout.web                      # http://127.0.0.1:8000, up to 3 Adzuna calls per run
python -m scout.web --max-api-calls 0    # cache only: only searches cached in the last 24 h return data
```

The dashboard is a thin layer over the same graph: the FastAPI app (`scout/web/`) validates input, starts or resumes runs with `stream_run` / `stream_resume`, and returns what the backend produced.

- **Progress is real.** Stages, search attempts and skill batches come from graph nodes that have finished.
- **Pauses.** Both pauses are shown as forms; answering resumes the same thread.
- **Evidence.** Each finding opens the postings behind it, with links to the original ads.
- **Exports** are the backend's own JSON and Markdown.
- **Examples** are always labelled as saved runs.

Optional seniority, work mode and currency are sent as request text (`Data Analyst, Bangalore | Work mode: remote | Currency: INR`) and read by the normal intake.

API: `GET /api/status` · `POST /api/runs` · `GET /api/runs/{id}` · `POST /api/runs/{id}/answers` · `GET /api/runs/{id}/postings` · `GET /api/runs/{id}/report.json|report.md` · `GET|DELETE /api/preferences` · `GET /api/samples[/{name}]` · `GET /api/samples/{name}/brief.json|brief.md`

### Long-term memory

A LangGraph Store (`graph.compile(store=...)`) remembers the currency and work mode you state, under `("preferences", user_id)`. When a later request leaves them out, intake uses the remembered value and says so in the run notes; anything stated in the request wins and replaces it. Nothing inferred is saved, nothing is converted, and a conflicting request is still asked about. The CLI and dashboard use the official SQLite store at `runs/memory.sqlite` (git-ignored); `--no-memory` turns it off.

### Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The suite runs offline with scripted Adzuna clients and fake models, so it makes no API calls. Browser tests drive the dashboard in headless Chrome and are skipped when Chrome or Chromium is not installed (set `CHROME_PATH` if it is not on `PATH`).

### API usage precautions

- Each live run sends at most `--max-api-calls` Adzuna requests (default 3); a cached search costs nothing.
- The last 6 calls of the 25-call trial allowance are refused unless you pass `--allow-reserve`.
- The usage ledger is a local file (`runs/api_usage.log`), so a fresh clone starts counting from zero even if the key has been used elsewhere.

## Project layout

```
scout/
  graph.py            StateGraph: nodes, conditional edges, checkpointer, store
  state.py            typed graph state
  nodes/              intake, clarify, search, plan_review, skills, brief
  analysis/           salary, demand, skills, dedupe, relevance, outlook, confidence (pure Python)
  models/             Pydantic schemas: intake, skills, postings, statistics, MarketBrief
  sources/            Adzuna client (budget, cache, retries), mapper, search_jobs tool
  report/markdown.py  Markdown rendering
  memory.py           LangGraph Store preferences
  web/                FastAPI app, run registry, static dashboard
run.py                command-line entry point
samples/              two saved runs
tests/                offline unit, graph, API and browser tests
docs/evidence/        salary-convention evidence
```

## Engineering decisions

**The LLM extracts skills; Python computes pay and demand.** The assessment suggests passing postings to an LLM for all three dimensions. A model asked for a median salary or a posting count can return a plausible number that no posting supports, so medians, ranges, shares, recency and employer counts are computed in Python from Adzuna's structured fields. The LLM does what needs language understanding: reading request text and finding skills in free-text snippets, and even there each skill must appear in the posting's text to count.

**Title variants come from rules, drafted up front.** The plan lists its title variants before fetching: the requested title, then the same title without seniority words ("Senior Data Analyst" → "Data Analyst"), then the whole country. Retries use the next step, so the plan in the brief is exactly what was, or could have been, searched. Synonyms are not generated, because a model-invented title can drift to a different role; a title with no seniority words therefore has a single variant.

**The hiring outlook is demand-side.** Adzuna reports job postings, not candidates. The outlook combines Adzuna's reported match count with how many distinct employers are hiring, and every brief states that candidate supply is not measured.

**More than 200 postings is tested synthetically.** A live run fetches at most 150 postings (3 calls of 50), within the trial key's budget. The batching and merging path is tested with 201 and 260 synthetic postings instead of spending the quota.

**No public deployment.** A public link would let anyone spend the 25-call Adzuna trial quota. The project runs locally, with the dashboard and a cache-only mode for browsing.

## Prompts and schemas

| Purpose | Prompt | Output schema |
|---|---|---|
| Request intake | `INTAKE_SYSTEM_PROMPT` in [`scout/models/intake.py`](scout/models/intake.py) | `IntakeExtraction` |
| Skill extraction | `SKILLS_SYSTEM_PROMPT` in [`scout/models/skills.py`](scout/models/skills.py) | `SkillBatchExtraction` |
| Search tool call | `FETCH_SYSTEM_PROMPT` in [`scout/nodes/search.py`](scout/nodes/search.py) | `SearchJobsArgs` (tool schema) |
| The brief | built in Python ([`scout/brief_builder.py`](scout/brief_builder.py)) | `MarketBrief` in [`scout/models/brief.py`](scout/models/brief.py) |

## Known limitations

- **Snippets, not full ads.** Adzuna returns about 500 characters of each description, so many skills are never visible; the briefs show how many postings named any skill.
- **No candidate-supply data.** The outlook reflects demand only.
- **At most 150 postings per live run** with the default budget (3 calls of 50 results).
- **Salary conventions are observed, not guaranteed.** India and US salaries are read as annual INR and USD based on checks of Adzuna's own pages ([evidence](docs/evidence/us_salary_page_check_2026-12-12.json)); other countries stay "period unknown".
- **The API usage counter is local.** It does not know about calls made from another machine or clone.
- **Groq free-tier limits.** Groq reported a limit of 8,000 tokens per minute for the main model on this project's free-tier key; back-to-back runs can hit 429 or 413 errors, which the fallbacks handle and the brief discloses.
- **Dashboard sessions live in memory.** Paused or finished runs are lost when the server restarts.
- **No public deployment.**

## Future improvements

- Persist dashboard runs with a durable checkpointer (for example `SqliteSaver`) so paused runs survive restarts.
- Fetch full descriptions where the terms allow, for better skill coverage.
- Broader title coverage with grounded synonyms (for example from taxonomy data), shown in the plan for approval.
- Integrate a candidate-supply source to make the outlook two-sided.
- A shared, server-side quota tracker and a controlled deployment with authentication and per-user limits.
- Pagination for larger live samples once the API quota allows.

## Data and attribution

Jobs by Adzuna. Vacancy and salary data come from [the Adzuna API](https://www.adzuna.com/). See [DATA_NOTICE.md](DATA_NOTICE.md) for what this repository contains and why only minimal posting metadata is published.
