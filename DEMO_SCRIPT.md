# Demo script (2–3 minutes)

A walkthrough to record: the dashboard first, then the graph and code. Spoken lines are in quotes; the rest says what to show.

## Before recording

- `.env` is filled in and `python scripts/check_env.py` shows everything set.
- Start the dashboard: `python -m scout.web` and open http://127.0.0.1:8000.
- Have these open in your editor, in order: `scout/graph.py`, `scout/state.py`, `scout/nodes/plan_review.py`, `scout/nodes/skills.py`, `scout/models/brief.py`.
- The live run below uses about one Adzuna call (allowance shown in the top bar). If you would rather spend none, start the server with `--max-api-calls 0 --no-llm` and show the **Examples** tab for the results part instead.
- Groq's free tier allows about one run per minute; do a practice run at least a minute before recording.

## 0:00–0:15 · Opening

*Show: the dashboard home page.*

"This is Talent Market Scout. You give it a role and a location, and it builds a hiring market brief from real job postings: open jobs, pay, skills, and how hard the role is to fill. It's a LangGraph agent, and every number links back to the postings behind it."

## 0:15–0:45 · Clarification pause

*Type "Engineer" and "Texas", leave "Review the search plan" ticked, click Start research. Point at the workflow panel on the left.*

"I'll give it an ambiguous request: Engineer, in Texas. The model reads the request, but Python decides what's unclear: Engineer could be software, civil or mechanical, and Texas could be the state or a city. So the graph pauses with an interrupt, before anything is searched."

*Answer "Software Engineer" and "Whole state of Texas", then click Continue research.*

"My answers resume the same thread from its checkpoint."

## 0:45–1:05 · Plan approval

*Show the plan card with its ordered steps.*

"Before fetching, there's a second pause: the search plan. It searches the title I asked for first, and only if there are too few postings does it widen, first the title, then the location. I can edit the title or location here; I'll approve it."

*Click Approve and fetch. Point at the search attempt and the skill batches as they appear.*

"Now the model calls the Adzuna search tool, and skills are extracted in parallel batches."

## 1:05–1:45 · Results and evidence

*Scroll through the summary and the headline numbers.*

"Here's the brief: postings analysed, distinct employers, pay disclosure, and the median and middle 50% of employer-disclosed pay. Estimated salaries are kept out."

*Click Evidence on an insight; then click a skill bar.*

"Every insight has a confidence tag and the postings behind it. This opens the exact postings, with links to the original ads. Confidence is a rule, not the model's opinion: High needs at least 30 postings with consistent data, and small samples stay Low."

*Open Run notes: questions, search plan, search log.*

"The run notes record my answers, the plan I approved, and every search attempt."

## 1:45–2:00 · Exports and saved examples

*Click the JSON and Markdown export buttons, then open the Examples tab.*

"I can export the brief as JSON or Markdown, exactly as the backend produced it. The Examples tab shows the two saved sample runs: Bangalore went straight through, and Texas needed clarification."

## 2:00–2:45 · The graph and code

*Show `scout/graph.py`: the nodes and the conditional edges.*

"In the code, the graph is explicit. The routing decisions are conditional edges: clarify or skip, review the plan or fetch, and broaden or analyse, at most twice."

*Show `scout/state.py`, then `scout/nodes/plan_review.py` at the `interrupt()` call.*

"The state is typed. Both pauses are an interrupt inside a node, resumed with a Command on the same thread, with MemorySaver as the checkpointer."

*Show `scout/nodes/skills.py` at `dispatch_batches`, then `scout/models/brief.py` at the validator.*

"Skills are fanned out with LangGraph's Send API. The brief is a Pydantic model whose validator rejects any number that doesn't trace back to its postings. The key decision: the model extracts, Python decides. Pay and demand are computed, not generated."

## 2:45–3:00 · Close

"The limits are in the README: Adzuna only gives short snippets, so skill coverage is low, and the outlook measures demand, not candidate supply. Thanks for watching."
