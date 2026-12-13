"""FastAPI layer for the Talent Market Scout dashboard.

The API only validates input, starts or resumes runs through RunManager, and
returns what the backend produced. It computes no statistics of its own.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from scout.config import PROJECT_ROOT
from scout.intake_validation import CURRENCY_EVIDENCE, seniority_in_text
from scout.memory import DEFAULT_USER, forget_preferences, load_preferences
from scout.nodes.plan_review import PLAN_REVIEW_KIND, PlanEditError, parse_plan_reply
from scout.web.runs import RunManager, RunNotFoundError, RunNotPausedError, TooManyRunsError

STATIC = Path(__file__).parent / "static"
SAMPLES = PROJECT_ROOT / "samples"

# Words the intake already recognises in request text (scout.intake_validation).
SENIORITY_WORDS = {"intern": "intern", "junior": "junior", "mid": "mid-level", "senior": "senior",
                   "lead": "lead", "principal": "principal", "director": "director"}
WORK_MODE_WORDS = {"remote": "remote", "hybrid": "hybrid", "onsite": "on-site"}
_TEXT = re.compile(r"^[^|<>{}\[\]\\]*$")  # '|' separates details; no markup


class ResearchRequest(BaseModel):
    role: str = Field(min_length=2, max_length=80)
    location: str = Field(min_length=2, max_length=80)
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "principal", "director"] | None = None
    work_mode: Literal["remote", "hybrid", "onsite"] | None = None
    currency: str | None = Field(default=None, min_length=3, max_length=3)
    review_plan: bool = False  # second pause: approve or edit the search plan before fetching

    @field_validator("role", "location")
    @classmethod
    def _clean(cls, v: str) -> str:
        v = " ".join(v.split())
        if len(v) < 2:
            raise ValueError("must be at least 2 characters")
        if not _TEXT.match(v):
            raise ValueError("contains characters that are not allowed ( | < > { } [ ] \\ )")
        return v

    @field_validator("role")
    @classmethod
    def _role_has_no_comma(cls, v: str) -> str:
        if "," in v:
            raise ValueError("enter only the job title (put the location in its own field)")
        return v

    @field_validator("currency")
    @classmethod
    def _currency(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        code = v.strip().upper()
        if code not in CURRENCY_EVIDENCE:
            raise ValueError(f"unsupported currency; use one of {', '.join(sorted(CURRENCY_EVIDENCE))}")
        return code

    def request_text(self) -> str:
        """The request exactly as the CLI would receive it; the intake node interprets it."""
        text = f"{self.role}, {self.location}"
        if self.seniority:
            text += f" | Seniority: {SENIORITY_WORDS[self.seniority]}"
        if self.work_mode:
            text += f" | Work mode: {WORK_MODE_WORDS[self.work_mode]}"
        if self.currency:
            text += f" | Currency: {self.currency}"
        return text


class Answers(BaseModel):
    answers: dict[str, str] = Field(default_factory=dict)

    @field_validator("answers")
    @classmethod
    def _limit(cls, v: dict[str, str]) -> dict[str, str]:
        if len(v) > 5:
            raise ValueError("too many answers")
        return {k[:40]: " ".join(str(a).split())[:120] for k, a in v.items()}


def _sample_names() -> list[str]:
    if not SAMPLES.is_dir():
        return []
    return sorted(d.name for d in SAMPLES.iterdir() if (d / "brief.json").is_file())


def create_app(manager: RunManager, status: Callable[[], dict]) -> FastAPI:
    app = FastAPI(title="Talent Market Scout", docs_url=None, redoc_url=None)

    def find(thread_id: str):
        try:
            return manager.get(thread_id)
        except RunNotFoundError:
            raise HTTPException(404, "This run is not available. Runs are kept in memory and are lost when "
                                     "the server restarts; start a new run.") from None

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    def api_status():
        return status()

    @app.post("/api/runs", status_code=201)
    def start(req: ResearchRequest):
        stated = seniority_in_text(req.role)
        if req.seniority and stated and stated != req.seniority:
            raise HTTPException(422, f"The role already says '{stated}'; choose that seniority or remove it "
                                     "from the role.")
        try:
            record = manager.start(req.request_text(), req.model_dump(), review_plan=req.review_plan)
        except TooManyRunsError as e:
            raise HTTPException(429, str(e)) from None
        except RuntimeError as e:  # e.g. missing credentials: nothing was started
            raise HTTPException(503, str(e)) from None
        return manager.snapshot(record)

    @app.get("/api/runs/{thread_id}")
    def get_run(thread_id: str):
        return manager.snapshot(find(thread_id))

    @app.post("/api/runs/{thread_id}/answers")
    def answer(thread_id: str, body: Answers):
        record = find(thread_id)
        with record.lock:
            pending = record.questions or {}
        resume = body.answers
        if pending.get("kind") == PLAN_REVIEW_KIND:
            unknown = sorted(set(body.answers) - {"action", "title", "location"})
            if unknown:
                raise HTTPException(422, f"Unexpected field(s) for the plan review: {', '.join(unknown)}")
            try:  # validate the edit with the same rules the graph applies, before resuming
                resume = parse_plan_reply(dict(body.answers), pending["current"]["title"], pending["current"]["location"])
            except PlanEditError as e:
                raise HTTPException(422, str(e)) from None
        else:
            asked = [q["field"] for q in pending.get("questions", [])]
            unknown = sorted(set(body.answers) - set(asked))
            if asked and unknown:
                raise HTTPException(422, f"Unexpected answer field(s): {', '.join(unknown)}")
        try:
            record = manager.answer(thread_id, resume)
        except RunNotPausedError as e:
            raise HTTPException(409, str(e)) from None
        return manager.snapshot(record)

    @app.get("/api/runs/{thread_id}/postings")
    def postings(thread_id: str):
        try:
            return manager.postings(find(thread_id))
        except RunNotPausedError as e:
            raise HTTPException(409, str(e)) from None

    @app.get("/api/runs/{thread_id}/report.json")
    def report_json(thread_id: str):
        try:
            brief, _ = manager.report(find(thread_id))
        except RunNotPausedError as e:
            raise HTTPException(409, str(e)) from None
        if brief is None:
            raise HTTPException(404, "No structured brief: the run found no usable postings (see report.md).")
        body = json.dumps(brief, indent=2, ensure_ascii=False)  # same serialisation as run.py --save
        return PlainTextResponse(body, media_type="application/json", headers={
            "Content-Disposition": f'attachment; filename="brief-{thread_id}.json"'})

    @app.get("/api/runs/{thread_id}/report.md")
    def report_md(thread_id: str):
        try:
            _, markdown = manager.report(find(thread_id))
        except RunNotPausedError as e:
            raise HTTPException(409, str(e)) from None
        return PlainTextResponse(markdown, media_type="text/markdown; charset=utf-8", headers={
            "Content-Disposition": f'attachment; filename="brief-{thread_id}.md"'})

    @app.get("/api/preferences")
    def preferences():
        if manager.store is None:
            return {"memory": False, "preferences": {}}
        return {"memory": True, "user": DEFAULT_USER, "preferences": load_preferences(manager.store, DEFAULT_USER)}

    @app.delete("/api/preferences")
    def forget():
        if manager.store is None:
            raise HTTPException(409, "Memory is off for this server (--no-memory).")
        return {"removed": forget_preferences(manager.store, DEFAULT_USER)}

    @app.get("/api/samples")
    def samples():
        out = []
        for name in _sample_names():
            run = json.loads((SAMPLES / name / "run.json").read_text()) if (SAMPLES / name / "run.json").is_file() else {}
            out.append({"name": name, "request": run.get("request"), "generated_at": run.get("generated_at")})
        return {"label": "Example: saved sample runs committed in samples/ (cached Adzuna data)", "samples": out}

    @app.get("/api/samples/{name}")
    def sample(name: str):
        if name not in _sample_names():  # whitelist: no path traversal
            raise HTTPException(404, "Unknown sample.")
        d = SAMPLES / name
        read = lambda f: json.loads((d / f).read_text()) if (d / f).is_file() else None  # noqa: E731
        run = read("run.json") or {}
        return {"label": "Example: saved sample run (not a live result)", "name": name,
                "request": run.get("request"), "generated_at": run.get("generated_at"),
                "clarifying_questions_and_answers": run.get("clarifying_questions_and_answers", []),
                "search_log": run.get("search_log", []), "brief": read("brief.json"),
                "postings": read("postings.json")}

    @app.get("/api/samples/{name}/{filename}")
    def sample_file(name: str, filename: Literal["brief.json", "brief.md"]):
        if name not in _sample_names():
            raise HTTPException(404, "Unknown sample.")
        media = "application/json" if filename.endswith(".json") else "text/markdown; charset=utf-8"
        return PlainTextResponse((SAMPLES / name / filename).read_text(), media_type=media, headers={
            "Content-Disposition": f'attachment; filename="{name}-{filename}"'})

    @app.exception_handler(Exception)
    async def unexpected(_, exc: Exception):  # never leak a stack trace to the browser
        return JSONResponse(status_code=500, content={"detail": f"Unexpected server error ({type(exc).__name__})."})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
