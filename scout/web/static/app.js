/* Talent Market Scout dashboard.
   Renders only what the API returns: run status, stages and search attempts from the run
   record, and every figure from the backend's brief JSON. Nothing is computed or invented
   here beyond display formatting. All text is escaped before it reaches the DOM. */
(() => {
  "use strict";

  // ---------- helpers ----------
  const $ = (sel, el = document) => el.querySelector(sel);
  const $$ = (sel, el = document) => Array.from(el.querySelectorAll(sel));
  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ESC[c]);
  const int = (n) => (n == null ? "–" : Number(n).toLocaleString("en-US"));
  const money = (v) => Math.round(v).toLocaleString("en-US");
  const pct = (x) => (x == null ? "–" : `${Math.round(x * 100)}%`);
  const plural = (n, word, many) => `${int(n)} ${n === 1 ? word : many || word + "s"}`;
  const PERIOD = { annual: "per year", monthly: "per month", weekly: "per week", daily: "per day",
                   hourly: "per hour", unknown: "period unknown" };
  const date = (iso) => {
    if (!iso) return "–";
    const d = new Date(iso);
    return isNaN(d) ? "–" : d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  };
  const time = (iso) => {
    const d = new Date(iso);
    return isNaN(d) ? "" : d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  };
  const safeUrl = (u) => (typeof u === "string" && /^https:\/\//i.test(u) ? u : null);
  const ICON = {
    check: '<svg viewBox="0 0 12 12"><path d="M2.5 6.2l2.3 2.3 4.7-5"/></svg>',
    dash: '<svg viewBox="0 0 12 12"><path d="M3 6h6"/></svg>',
    pause: '<svg viewBox="0 0 12 12"><path d="M4.5 3v6M7.5 3v6"/></svg>',
    cross: '<svg viewBox="0 0 12 12"><path d="M3.5 3.5l5 5M8.5 3.5l-5 5"/></svg>',
    question: '<svg viewBox="0 0 24 24"><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3"/><path d="M12 17h.01"/><circle cx="12" cy="12" r="9.5"/></svg>',
    alert: '<svg viewBox="0 0 24 24"><path d="M12 9v4M12 17h.01"/><path d="M10.3 3.9L2 18a2 2 0 0 0 1.7 3h16.6A2 2 0 0 0 22 18L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>',
    info: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9.5"/><path d="M12 16v-4M12 8h.01"/></svg>',
    loader: '<svg viewBox="0 0 24 24"><path d="M12 3a9 9 0 1 0 9 9"/></svg>',
    download: '<svg viewBox="0 0 24 24"><path d="M12 4v11M7 10l5 5 5-5M5 20h14"/></svg>',
    ext: '<svg viewBox="0 0 24 24" width="11" height="11" style="vertical-align:-1px"><path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5" stroke="currentColor" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    up: '<svg viewBox="0 0 24 24"><path d="M4 16l6-6 4 4 6-7"/></svg>',
    flat: '<svg viewBox="0 0 24 24"><path d="M4 12h16M14 6l6 6-6 6"/></svg>',
    hard: '<svg viewBox="0 0 24 24"><path d="M12 8v5M12 16.5h.01"/><circle cx="12" cy="12" r="9"/></svg>',
  };

  async function api(path, options = {}) {
    let res;
    try {
      res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
    } catch {
      throw { status: 0, detail: "Cannot reach the server. Is it still running?" };
    }
    let body = null;
    try { body = await res.json(); } catch { /* non-JSON */ }
    if (!res.ok) throw { status: res.status, detail: body?.detail ?? `Request failed (HTTP ${res.status}).` };
    return body;
  }

  // ---------- state ----------
  const S = { threadId: null, run: null, pollTimer: null, postings: null, postingsFor: null,
              status: null, samples: null, example: null, renderedFinal: null };

  // ---------- environment pills ----------
  async function loadStatus() {
    try {
      S.status = await api("/api/status");
    } catch (e) {
      $("#env").innerHTML = `<span class="pill bad"><span class="dot"></span>${esc(e.detail)}</span>`;
      return;
    }
    const s = S.status, a = s.adzuna || {};
    const pills = [];
    pills.push(`<span class="pill ${s.credentials?.adzuna ? "ok" : "bad"}" title="Adzuna credentials ${s.credentials?.adzuna ? "are set" : "are missing"} (values are never shown)"><span class="dot"></span>Adzuna</span>`);
    pills.push(s.model
      ? `<span class="pill ${s.credentials?.groq ? "ok" : "bad"}" title="Fallback: ${esc(s.fallback_model || "none")}"><span class="dot"></span>${esc(s.model)}</span>`
      : `<span class="pill warn"><span class="dot"></span>Rule-based (no LLM)</span>`);
    const cap = a.cache_only ? "Cache only" : `≤ ${a.per_run_cap} API call${a.per_run_cap === 1 ? "" : "s"} / run`;
    pills.push(`<span class="pill" title="Adzuna trial calls remaining; ${esc(a.reserve)} reserved${a.reserve_allowed ? " (reserve allowed)" : ""}">${esc(int(a.remaining))} calls left · ${esc(cap)}</span>`);
    $("#env").innerHTML = pills.join("");
  }

  // ---------- remembered preferences (LangGraph Store) ----------
  async function loadMemory() {
    const el = $("#memory");
    let data;
    try { data = await api("/api/preferences"); } catch { el.hidden = true; return; }
    const prefs = Object.entries(data.preferences || {});
    el.hidden = !data.memory || !prefs.length;
    if (el.hidden) return;
    el.innerHTML = `Remembered from earlier runs: ${prefs.map(([k, v]) => `${esc(k.replace("_", " "))} <b>${esc(v.value)}</b>`).join(" · ")}.
      Used only when a request leaves them out. <button class="linkish" type="button" id="forget-btn">Forget</button>`;
    $("#forget-btn").addEventListener("click", async () => {
      try { await api("/api/preferences", { method: "DELETE" }); } catch (e) { $("#form-error").textContent = e.detail; }
      loadMemory();
    });
  }

  // ---------- views / tabs ----------
  function setView(view) {
    $$(".tab").forEach((t) => {
      const on = t.dataset.view === view;
      t.classList.toggle("is-active", on);
      t.setAttribute("aria-selected", String(on));
    });
    document.body.classList.toggle("view-examples", view === "examples");
    $("#view-research").hidden = view !== "research";
    $("#view-examples").hidden = view !== "examples";
    if (view === "examples") loadSamples();
  }

  // ---------- form ----------
  const FIELDS = ["role", "location", "currency"];
  function setFieldError(name, msg) {
    const input = $(`#${name}`), out = $(`#${name}-error`);
    if (!input || !out) return;
    out.textContent = msg || "";
    input.setAttribute("aria-invalid", msg ? "true" : "false");
  }
  function clearErrors() {
    FIELDS.forEach((f) => setFieldError(f, ""));
    $("#form-error").textContent = "";
  }
  function readForm() {
    const v = (id) => $(`#${id}`).value.trim();
    const body = { role: v("role"), location: v("location"), review_plan: $("#review_plan").checked };
    for (const k of ["seniority", "work_mode", "currency"]) if (v(k)) body[k] = v(k);
    return body;
  }
  function validate(body) {
    const errs = {};
    if (body.role.length < 2) errs.role = "Enter a job title (at least 2 characters).";
    else if (body.role.includes(",")) errs.role = "Enter only the job title; the location has its own field.";
    if (body.location.length < 2) errs.location = "Enter a city, state or country.";
    if (body.currency && !/^[A-Za-z]{3}$/.test(body.currency)) errs.currency = "Use a 3-letter code such as INR or USD.";
    return errs;
  }
  function setBusy(busy, label) {
    const btn = $("#start-btn");
    btn.disabled = busy;
    btn.innerHTML = busy ? `<span class="spinner" aria-hidden="true"></span><span class="btn-label">${esc(label)}</span>`
                         : `<span class="btn-label">Start research</span>`;
  }
  function showApiError(e) {
    // FastAPI validation errors arrive as a list with field locations.
    if (Array.isArray(e.detail)) {
      e.detail.forEach((d) => {
        const field = (d.loc || []).slice(-1)[0];
        const msg = String(d.msg || "Invalid value").replace(/^Value error, /, "");
        if (FIELDS.includes(field)) setFieldError(field, msg); else $("#form-error").textContent = msg;
      });
    } else {
      $("#form-error").textContent = e.detail;
    }
  }

  async function onSubmit(ev) {
    ev.preventDefault();
    clearErrors();
    const body = readForm();
    const errs = validate(body);
    if (Object.keys(errs).length) {
      Object.entries(errs).forEach(([k, m]) => setFieldError(k, m));
      $(`#${Object.keys(errs)[0]}`).focus();
      return;
    }
    setBusy(true, "Starting…");
    try {
      const run = await api("/api/runs", { method: "POST", body: JSON.stringify(body) });
      attachRun(run);
    } catch (e) {
      showApiError(e);
      setBusy(false);
    }
  }

  // ---------- run lifecycle ----------
  function attachRun(run) {
    S.threadId = run.thread_id;  // set first, so route() sees this run as already attached
    S.postings = null; S.postingsFor = null; S.renderedFinal = null;
    navigate(`#run=${encodeURIComponent(run.thread_id)}`);
    setView("research");
    renderRun(run);
    schedulePoll(run);
  }

  // ---------- routing ----------
  // The URL hash decides the view: "#examples", "#run=<thread_id>", or anything else for Research.
  // navigate() adds a history entry, so back/forward and hand-edited hashes all go through route().
  function navigate(hash) {
    if (location.hash !== hash) location.hash = hash;  // fires "hashchange" -> route()
  }

  function route() {
    const hash = location.hash;
    if (hash === "#examples") return setView("examples");
    setView("research");
    const m = hash.match(/^#run=(.+)$/);
    if (!m) return;
    const id = decodeURIComponent(m[1]);
    if (id === S.threadId && S.run) return;  // already showing this run
    clearTimeout(S.pollTimer);
    S.threadId = id; S.run = null; S.postings = null; S.renderedFinal = null;
    poll();  // re-attach to a run this server still holds (404 -> explained)
  }

  function schedulePoll(run) {
    clearTimeout(S.pollTimer);
    if (run.status === "running") S.pollTimer = setTimeout(poll, 900);
  }

  async function poll() {
    if (!S.threadId) return;
    try {
      const run = await api(`/api/runs/${encodeURIComponent(S.threadId)}`);
      renderRun(run);
      schedulePoll(run);
    } catch (e) {
      if (e.status === 404) return runGone(e.detail);
      // transient network error: keep the last state, retry a little later
      $("#status-slot").innerHTML = banner("error", "Lost contact with the server", esc(e.detail) + " Retrying…");
      S.pollTimer = setTimeout(poll, 3000);
    }
  }

  function runGone(detail) {
    clearTimeout(S.pollTimer);
    S.threadId = null; S.run = null;
    history.replaceState(null, "", "#");
    $("#progress-card").hidden = true;
    $("#clarify-slot").innerHTML = "";
    $("#result-slot").innerHTML = "";
    $("#empty-state").hidden = true;
    setBusy(false);
    $("#status-slot").innerHTML = banner("error", "This run is no longer available", esc(detail),
      `<button class="btn btn-ghost btn-sm" data-action="reset">Start a new run</button>`);
  }

  function resetRun() {
    clearTimeout(S.pollTimer);
    S.threadId = null; S.run = null; S.postings = null; S.renderedFinal = null;
    history.replaceState(null, "", "#");
    ["#clarify-slot", "#status-slot", "#result-slot"].forEach((s) => ($(s).innerHTML = ""));
    $("#progress-card").hidden = true;
    $("#empty-state").hidden = false;
    setBusy(false);
    $("#role").focus();
  }

  function renderRun(run) {
    S.run = run;
    $("#empty-state").hidden = true;
    $("#progress-card").hidden = false;
    $("#run-id").textContent = run.thread_id;
    renderStages(run);
    renderAttempts(run);
    renderEvents(run);

    setBusy(run.status === "running", "Research in progress…");

    // clarification
    const narrow = matchMedia("(max-width: 920px)").matches;
    if (run.status === "needs_input") {
      const fresh = !$("#clarify-form");
      if (run.questions.kind === "plan_review") renderPlanReview(run); else renderClarify(run);
      if (fresh && narrow) $("#clarify-slot").scrollIntoView({ behavior: "smooth", block: "start" });
    } else {
      $("#clarify-slot").innerHTML = "";
    }

    // status banners
    const slot = $("#status-slot");
    if (run.status === "running") {
      const stage = run.stages.find((s) => s.state === "active");
      slot.innerHTML = banner("running", `Researching ${esc(run.form.role)} in ${esc(run.form.location)}`,
        stage ? `${esc(stage.label)} in progress. Steps that call the language model or the jobs API can take up to a minute.`
              : "Working…");
    } else if (run.status === "error") {
      slot.innerHTML = banner("error", "The run stopped with an error", esc(run.error || "Unknown error."),
        `<button class="btn btn-ghost btn-sm" data-action="reset">Start a new run</button>`);
    } else if (run.status === "no_results") {
      slot.innerHTML = banner("info", "No usable postings were found",
        "The agent searched, broadened the search as far as allowed, and found nothing to analyse. It did not invent a brief. The search attempts are listed in the workflow panel.",
        `<a class="btn btn-ghost btn-sm" href="/api/runs/${encodeURIComponent(run.thread_id)}/report.md" download>${ICON.download} Download report (Markdown)</a>
         <button class="btn btn-ghost btn-sm" data-action="reset">Start a new run</button>`);
    } else {
      slot.innerHTML = "";
    }

    // results (render once per finished run)
    if (run.status === "done" && run.brief && S.renderedFinal !== run.thread_id) {
      S.renderedFinal = run.thread_id;
      const ctx = {
        mode: "live",
        exports: { json: `/api/runs/${encodeURIComponent(run.thread_id)}/report.json`,
                   md: `/api/runs/${encodeURIComponent(run.thread_id)}/report.md` },
        postings: null,
      };
      renderBrief($("#result-slot"), run.brief, ctx);
      loadPostings(run.thread_id, ctx);
      loadMemory();  // a finished run may have saved new preferences
      if (narrow) $("#result-slot").scrollIntoView({ behavior: "smooth", block: "start" });
    } else if (run.status !== "done") {
      $("#result-slot").innerHTML = "";
    }
  }

  function banner(kind, title, text, actions = "") {
    const icon = { running: ICON.loader, error: ICON.alert, info: ICON.info }[kind] || ICON.info;
    return `<div class="banner is-${kind}" role="status">${icon}<div><h3>${title}</h3><p>${text}</p>${
      actions ? `<div class="actions">${actions}</div>` : ""}</div></div>`;
  }

  const STAGE_STATE = { done: "Done", active: "In progress", waiting: "Needs input", skipped: "Not needed",
                        failed: "Failed", pending: "", started: "" };
  function renderStages(run) {
    $("#stages").innerHTML = run.stages.map((s) => {
      const icon = { done: ICON.check, skipped: ICON.dash, waiting: ICON.pause, failed: ICON.cross }[s.state] || "";
      let label = STAGE_STATE[s.state] || "";
      if (s.key === "clarification" && s.state === "skipped") label = "Not needed";
      return `<li class="stage is-${esc(s.state)}"><span class="stage-icon">${icon}</span>
        <span class="stage-label">${esc(s.label)}</span><span class="stage-state">${esc(label)}</span></li>`;
    }).join("");
  }

  function attemptSource(a) {
    if (!a.chosen_by) return '<span class="tag">no request</span>';
    return a.cache_hit ? '<span class="tag">cache</span>' : `<span class="tag tag-accent">${plural(a.api_calls || 0, "API call")}</span>`;
  }
  function renderAttempts(run) {
    const list = run.search_attempts || [];
    $("#attempts-block").hidden = !list.length;
    $("#attempts").innerHTML = list.map((a) => `
      <li class="attempt">
        <div class="attempt-head"><span>Attempt ${esc(a.attempt)}${a.attempt > 1 ? " · retry" : ""}</span>${attemptSource(a)}</div>
        <div class="attempt-meta">'${esc((a.titles || []).join(", "))}' in ${esc(a.location || "whole country")}</div>
        <div class="attempt-meta num">${int(a.fetched)} returned · ${int(a.new_unique)} new · ${int(a.total_unique)} unique so far${
          a.dropped_too_old ? ` · ${int(a.dropped_too_old)} older than 30 days dropped` : ""}${
          a.available_total != null ? ` · Adzuna reports ${int(a.available_total)}` : ""}</div>
        ${(a.errors || []).map((e) => `<div class="attempt-err">${esc(e)}</div>`).join("")}
      </li>`).join("");
    const batches = run.skill_batches || [];
    $("#batches-block").hidden = !batches.length;
    $("#batches").innerHTML = batches.map((b) => {
      const bad = /failed/.test(b.status || ""), fb = /fallback model/.test(b.status || "");
      return `<li class="batch"><span>Batch ${int((b.batch_index || 0) + 1)} · ${plural(b.size, "posting")}</span>
        <span class="tag ${bad ? "tag-bad" : fb ? "tag-warn" : ""}">${esc(b.status)}</span></li>`;
    }).join("");
  }
  function renderEvents(run) {
    $("#events").innerHTML = (run.events || []).map((e) => `
      <li class="event"><time>${esc(time(e.at))}</time><div><div>${esc(e.title)}</div>${
        e.detail ? `<div class="event-detail">${esc(e.detail)}</div>` : ""}</div></li>`).join("");
  }

  // ---------- plan review (second pause) ----------
  function renderPlanReview(run) {
    const q = run.questions, plan = q.plan, cur = q.current;
    $("#clarify-slot").innerHTML = `
      <section class="clarify" aria-labelledby="clarify-title">
        <div class="clarify-head">
          <div class="clarify-badge">${ICON.question}</div>
          <div>
            <p class="eyebrow">Plan review · before fetching</p>
            <h2 id="clarify-title">Approve the search plan, or edit it</h2>
            <p>The run is paused before any job search is sent. Approving or editing resumes the same workflow thread.</p>
          </div>
        </div>
        <ol class="plan-steps">${plan.steps.map((st, i) => `
          <li><div><b>‘${esc(st.title)}’ in ${esc(st.location || "the whole country")}</b>
            <span>${esc(st.reason)}${i ? " · only if there are still too few postings" : " · runs first"}</span></div></li>`).join("")}</ol>
        <div class="plan-meta"><span>Country: ${esc(q.country.toUpperCase())}</span><span>Last ${int(plan.max_days_old)} days</span>
          <span>Target ${int(plan.target_postings)} relevant postings</span></div>
        <form id="clarify-form" novalidate>
          <div class="plan-edit" id="plan-edit" hidden>
            <div class="field"><label for="plan-title">Job title to search</label>
              <input id="plan-title" maxlength="80" value="${esc(cur.title)}"></div>
            <div class="field"><label for="plan-location">Location <span class="hint">(empty = whole country)</span></label>
              <input id="plan-location" maxlength="80" value="${esc(cur.location)}"></div>
          </div>
          <p class="note">${esc(q.note)}</p>
          <p class="form-error" id="clarify-error" role="alert"></p>
          <div class="clarify-actions">
            <button class="btn btn-primary" type="submit" id="clarify-submit" data-plan="approve">Approve and fetch</button>
            <button class="btn btn-ghost" type="button" id="plan-edit-btn">Edit plan</button>
          </div>
        </form>
      </section>`;
    const form = $("#clarify-form"), submit = $("#clarify-submit");
    $("#plan-edit-btn").addEventListener("click", () => {
      $("#plan-edit").hidden = false;
      $("#plan-edit-btn").hidden = true;
      submit.dataset.plan = "edit";
      submit.textContent = "Fetch with my edits";
      $("#plan-title").focus();
    });
    form.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const edit = submit.dataset.plan === "edit";
      const answers = edit ? { action: "edit", title: $("#plan-title").value.trim(), location: $("#plan-location").value.trim() }
                           : { action: "approve" };
      if (edit && answers.title.length < 2) { $("#clarify-error").textContent = "Enter a job title (at least 2 characters)."; return; }
      submit.disabled = true;
      submit.innerHTML = '<span class="spinner" aria-hidden="true"></span>Resuming…';
      try {
        const next = await api(`/api/runs/${encodeURIComponent(S.threadId)}/answers`, { method: "POST", body: JSON.stringify({ answers }) });
        renderRun(next);
        schedulePoll(next);
      } catch (e) {
        if (e.status === 404) return runGone(e.detail);
        $("#clarify-error").textContent = Array.isArray(e.detail) ? "Invalid edit." : e.detail;
        submit.disabled = false;
        submit.textContent = edit ? "Fetch with my edits" : "Approve and fetch";
      }
    });
  }

  // ---------- clarification ----------
  function renderClarify(run) {
    const q = run.questions;
    const prior = (run.answered_rounds || []).length;
    $("#clarify-slot").innerHTML = `
      <section class="clarify" aria-labelledby="clarify-title">
        <div class="clarify-head">
          <div class="clarify-badge">${ICON.question}</div>
          <div>
            <p class="eyebrow">Clarification required · round ${esc(q.round)}</p>
            <h2 id="clarify-title">The agent needs a little more detail before searching</h2>
            <p>The run is paused. Your answers resume the same workflow thread; nothing has been fetched yet.</p>
          </div>
        </div>
        <form id="clarify-form" novalidate>
          ${q.questions.map((item, i) => `
            <div class="question">
              <span class="tag field-tag">${esc(item.field.replace("_", " "))}</span>
              <label for="ans-${i}">${esc(item.question)}</label>
              <input id="ans-${i}" name="${esc(item.field)}" autocomplete="off" maxlength="120" ${i === 0 ? "autofocus" : ""}>
            </div>`).join("")}
          <p class="form-error" id="clarify-error" role="alert"></p>
          <div class="clarify-actions">
            <button class="btn btn-primary" type="submit" id="clarify-submit">Continue research</button>
            <span class="muted small">A vague answer gets one more, more specific question; after that the agent states its default.</span>
          </div>
          ${prior ? `<p class="answered">Already answered: ${plural(prior, "round")}.</p>` : ""}
        </form>
      </section>`;
    $("#clarify-form").addEventListener("submit", onAnswer);
    const first = $("#ans-0");
    if (first) first.focus({ preventScroll: true });
  }

  async function onAnswer(ev) {
    ev.preventDefault();
    const form = ev.currentTarget, answers = {};
    $$("input", form).forEach((i) => (answers[i.name] = i.value.trim()));
    if (Object.values(answers).every((v) => !v)) {
      $("#clarify-error").textContent = "Answer at least one question, or the agent will fall back to stated defaults.";
      return;
    }
    const btn = $("#clarify-submit");
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner" aria-hidden="true"></span>Resuming…';
    try {
      const run = await api(`/api/runs/${encodeURIComponent(S.threadId)}/answers`, {
        method: "POST", body: JSON.stringify({ answers }) });
      renderRun(run);
      schedulePoll(run);
    } catch (e) {
      if (e.status === 404) return runGone(e.detail);
      $("#clarify-error").textContent = Array.isArray(e.detail) ? "Invalid answer." : e.detail;
      btn.disabled = false;
      btn.textContent = "Continue research";
    }
  }

  // ---------- postings (evidence lookup) ----------
  async function loadPostings(threadId, ctx) {
    try {
      const data = await api(`/api/runs/${encodeURIComponent(threadId)}/postings`);
      ctx.postings = data;
      renderPostingsTable(ctx);
    } catch (e) {
      const el = $("#postings-body");
      if (el) el.innerHTML = `<p class="muted">Could not load postings: ${esc(e.detail)}</p>`;
    }
  }

  function postingIndex(ctx) {
    const map = new Map();
    (ctx.brief.evidence || []).forEach((e) => map.set(e.id, {
      id: e.id, title: e.title, employer: e.company, location: e.location, created: e.created,
      source_url: e.url, salary_text: e.salary_text, supports: e.supports || [] }));
    (ctx.postings?.postings || []).forEach((p) => map.set(p.id, { ...map.get(p.id), ...p }));
    return map;
  }

  function salaryText(p) {
    if (p.salary) {
      const s = p.salary;
      const range = s.min === s.max || s.max == null ? money(s.min) : `${money(s.min)} – ${money(s.max)}`;
      if (s.source === "predicted") return `<span class="muted">Adzuna estimate (not used in pay statistics)</span>`;
      const cur = s.currency || "currency unverified";
      return `${esc(cur)} ${esc(range)} ${esc(PERIOD[s.period] || s.period || "")}`;
    }
    if (p.salary_text) return esc(p.salary_text);
    return '<span class="muted">Not disclosed</span>';
  }

  // ---------- evidence drawer ----------
  let lastFocus = null;
  function openEvidence(ctx, title, sub, ids) {
    const index = postingIndex(ctx);
    const rows = ids.map((id) => index.get(id) || { id });
    $("#drawer-title").textContent = title;
    $("#drawer-sub").textContent = sub;
    $("#drawer-body").innerHTML = rows.map((p) => {
      const url = safeUrl(p.source_url);
      return `<article class="ev">
        <div class="ev-top"><div class="ev-title">${esc(p.title || "Posting " + p.id)}</div>${
          url ? `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">View ad ${ICON.ext}</a>` : ""}</div>
        <div class="ev-meta"><span>${esc(p.employer || "Employer not given")}</span><span>${esc(p.location || "")}</span>
          <span>Posted ${esc(date(p.created))}</span><span class="mono">${esc(p.id)}</span></div>
        <div class="ev-salary">${p.title ? salaryText(p) : '<span class="muted">Details load with the postings list…</span>'}</div>
      </article>`;
    }).join("") + (ctx.brief.run_notes?.attribution ? `<p class="attribution">${esc(ctx.brief.run_notes.attribution)}</p>` : "");
    lastFocus = document.activeElement;
    $("#drawer-backdrop").hidden = false;
    $("#drawer").hidden = false;
    $("#drawer-close").focus();
  }
  function closeDrawer() {
    $("#drawer").hidden = true;
    $("#drawer-backdrop").hidden = true;
    if (lastFocus) lastFocus.focus();
  }

  // ---------- tooltip ----------
  function showTip(ev, title, body) {
    // textContent only: attribute values are entity-decoded by the browser, so never innerHTML them
    const tip = $("#tooltip");
    tip.textContent = "";
    const b = document.createElement("b");
    b.textContent = title;
    tip.append(b, document.createTextNode(body));
    tip.hidden = false;
    const r = tip.getBoundingClientRect();
    let x = ev.clientX + 14, y = ev.clientY + 14;
    if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - 14;
    if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - 14;
    tip.style.left = `${x}px`; tip.style.top = `${y}px`;
  }
  const hideTip = () => ($("#tooltip").hidden = true);

  // ---------- brief rendering ----------
  function conf(label) {
    const n = { High: 3, Medium: 2, Low: 1 }[label] || 0;
    return `<span class="conf ${esc(label)}" title="Confidence: ${esc(label)}"><span class="conf-dots">${
      [1, 2, 3].map((i) => `<i class="${i <= n ? "on" : ""}"></i>`).join("")}</span>${esc(label)}</span>`;
  }

  function primaryGroup(brief) {
    const band = brief.recommendations?.salary_band;
    const groups = brief.statistics?.salary?.groups || [];
    if (band) return groups.find((g) => g.source === band.source && g.currency === band.currency && g.period === band.period) || null;
    return null;
  }

  function renderBrief(root, brief, ctx) {
    ctx.brief = brief;
    const st = brief.statistics, rn = brief.run_notes, rec = brief.recommendations, out = brief.hiring_outlook;
    const sal = st.salary, sk = st.skills, dem = st.demand;
    const n = rn.postings_analysed;
    const group = primaryGroup(brief);
    const band = rec.salary_band;
    const coverage = n ? sk.postings_with_skills / n : 0;
    const lowCoverage = coverage < (rn.confidence_rules?.min_skill_coverage ?? 0.5);
    const isExample = ctx.mode === "example";

    const head = `
      ${isExample ? `<div class="example-flag">${ICON.info.replace("<svg", '<svg width="16" height="16" style="stroke:currentColor;fill:none;stroke-width:2"')}<span><b>Example: saved sample run, not a live result.</b> ${esc(ctx.label || "")}</span></div>` : ""}
      <div class="result-head">
        <div>
          <p class="eyebrow">${isExample ? "Example brief" : "Market brief"}</p>
          <h1 class="result-title">${esc(brief.role)}<span class="sep">·</span>${esc(brief.location)}</h1>
          <div class="result-meta">
            <span>Generated ${esc(date(rn.generated_at))}</span>
            <span>${esc(rn.data_source)}</span>
            <span>Request: “${esc(rn.request)}”</span>
          </div>
        </div>
        <div class="result-actions">
          <a class="btn btn-ghost btn-sm" href="${esc(ctx.exports.json)}" download data-export="json">${ICON.download} JSON</a>
          <a class="btn btn-ghost btn-sm" href="${esc(ctx.exports.md)}" download data-export="md">${ICON.download} Markdown</a>
        </div>
      </div>
      <section class="card" style="margin-bottom:16px"><p class="eyebrow">Summary</p><p class="summary">${esc(brief.summary)}</p></section>`;

    const payKpi = band && group
      ? `<div class="kpi-value num">${esc(band.currency)} ${money(group.median)}</div>
         <div class="kpi-sub">Median ${esc(PERIOD[band.period])} · middle 50% ${money(band.low)} – ${money(band.high)}</div>`
      : `<div class="kpi-value is-na">Not available</div><div class="kpi-sub">${esc(rec.salary_band_unavailable_reason || "No pay band could be supported.")}</div>`;

    const kpis = `
      <div class="grid kpis">
        <div class="card kpi"><div class="kpi-label">Postings analysed</div>
          <div class="kpi-value num">${int(n)}</div>
          <div class="kpi-sub">${int(rn.postings_fetched)} fetched${rn.adzuna_reported_total != null ? ` · Adzuna reports ${int(rn.adzuna_reported_total)}` : ""}</div></div>
        <div class="card kpi"><div class="kpi-label">Distinct employers</div>
          <div class="kpi-value num">${int(dem.distinct_employers)}</div>
          <div class="kpi-sub">across ${plural(n, "analysed posting")}</div></div>
        <div class="card kpi"><div class="kpi-label">Salary disclosed</div>
          <div class="kpi-value num">${pct(sal.disclosed_share)}</div>
          <div class="kpi-sub">${int(sal.disclosed_ids.length)} of ${int(sal.total_postings)} by the employer${sal.predicted_ids.length ? ` · ${int(sal.predicted_ids.length)} estimates excluded` : ""}</div></div>
        <div class="card kpi"><div class="kpi-label">Employer-disclosed pay ${band ? conf(band.confidence) : ""}</div>${payKpi}</div>
      </div>`;

    const outlookCls = { Favourable: "favourable", Competitive: "competitive", "Hard to fill": "hard" }[out.label] || "competitive";
    const outlookIcon = { favourable: ICON.up, competitive: ICON.flat, hard: ICON.hard }[outlookCls];
    const recCard = `
      <section class="card">
        <div class="section-head"><h2 class="card-title">Recommendations</h2></div>
        <div class="recs" style="grid-template-columns:1fr">
          <div class="rec"><div class="rec-label">Job title</div><div class="rec-value">${esc(rec.job_title?.title || "–")}</div>
            <p>${esc(rec.job_title?.rationale || "")}</p>
            ${rec.job_title ? `<button class="linkish" data-ev="title">See ${plural(rec.job_title.support_count, "posting")}</button>` : ""}</div>
          <div class="rec"><div class="rec-label">Salary band</div>
            <div class="rec-value num">${band ? `${esc(band.currency)} ${money(band.low)} – ${money(band.high)} <span class="muted small">${esc(PERIOD[band.period])}</span>` : "Not recommended"}</div>
            <p>${esc(band ? band.basis : rec.salary_band_unavailable_reason || "")}</p>
            ${band ? `<button class="linkish" data-ev="band">See ${plural(band.support_count, "posting")}</button>` : ""}</div>
          <div class="rec"><div class="rec-label">Lead the job description with</div>
            <div class="chips">${(rec.top_skills || []).map((s, i) => `<button class="chip" data-ev="topskill" data-i="${i}">${esc(s.skill)}</button>`).join("") || '<span class="muted">No skills could be supported.</span>'}</div>
            <p>${rec.top_skills?.length ? "Most-requested skills among postings that name one. Select a skill to see its postings." : ""}</p></div>
        </div>
      </section>`;

    const outlookCard = `
      <section class="card">
        <div class="section-head"><h2 class="card-title">Hiring outlook</h2>${conf(out.confidence)}</div>
        <div class="outlook">
          <div class="outlook-mark ${outlookCls}">${outlookIcon}</div>
          <div>
            <p class="outlook-label">${esc(out.label)}</p>
            <p>${esc(out.reason)}</p>
            <p class="rule">${esc(out.basis)}</p>
          </div>
        </div>
      </section>`;

    const insights = `
      <section class="card" style="margin-bottom:16px">
        <div class="section-head"><h2 class="card-title">Key insights</h2>
          <span class="muted small">Every figure is computed from the postings listed behind it.</span></div>
        <div class="table-wrap"><table class="insights-table">
          <thead><tr><th>#</th><th>Insight</th><th>Confidence</th><th class="num">Postings</th><th></th></tr></thead>
          <tbody>${brief.insights.map((ins, i) => `
            <tr><td class="insight-id">${esc(ins.id)}</td>
              <td>${esc(ins.statement)}${(ins.quality_notes || []).length ? `<div class="p-sub">${esc(ins.quality_notes.join(" "))}</div>` : ""}</td>
              <td>${conf(ins.confidence)}</td>
              <td class="num">${int(ins.support_count)} of ${int(ins.sample_size)}</td>
              <td><button class="linkish" data-ev="insight" data-i="${i}">Evidence</button></td></tr>`).join("")}
          </tbody></table></div>
      </section>`;

    // skills chart (single series: one colour, no legend; counts at the bar end, share in tooltip/table)
    const skills = (sk.skills || []).slice(0, 10);
    const maxSkill = Math.max(1, ...skills.map((s) => s.n_postings));
    const skillsCard = `
      <section class="card">
        <div class="section-head"><h2 class="card-title">Top skills</h2>
          ${skills.length ? `<button class="toggle" data-toggle="skills">Table view</button>` : ""}</div>
        <p class="section-note">Postings that name each skill, counted once per posting. Base: ${plural(sk.postings_with_skills, "posting")} that name any skill (${int(sk.postings_with_skills)} of ${int(n)}, ${pct(coverage)}).</p>
        ${lowCoverage ? `<div class="callout">${ICON.alert}<span>Low skill coverage: only ${int(sk.postings_with_skills)} of ${plural(n, "posting")} name a specific skill in Adzuna's ~500-character snippet. Treat these counts as directional.</span></div>` : ""}
        ${skills.length ? `
          <div class="bars" data-chart="skills">${skills.map((s, i) => `
            <button class="bar-row" data-ev="skill" data-i="${i}" data-tip-title="${esc(s.skill)}" data-tip-body="${esc(`${plural(s.n_postings, "posting")} · ${pct(s.share)} of postings naming a skill${s.variants?.length > 1 ? ` · spellings merged: ${s.variants.join(", ")}` : ""}`)}">
              <span class="bar-name">${esc(s.skill)}</span>
              <span class="bar-track"><span class="bar-fill" style="width:${(s.n_postings / maxSkill) * 100}%"></span></span>
              <span class="bar-value"><b>${int(s.n_postings)}</b></span>
            </button>`).join("")}</div>
          <div class="table-wrap" data-table="skills" hidden><table>
            <thead><tr><th>Skill</th><th class="num">Postings</th><th class="num">Share</th><th>Spellings merged</th></tr></thead>
            <tbody>${(sk.skills || []).map((s) => `<tr><td>${esc(s.skill)}</td><td class="num">${int(s.n_postings)}</td><td class="num">${pct(s.share)}</td><td class="p-sub">${esc((s.variants || []).join(", "))}</td></tr>`).join("")}</tbody></table></div>
          <div class="chart-foot"><span>${(sk.skills || []).length > 10 ? `Showing top 10 of ${int(sk.skills.length)} skills` : `${plural((sk.skills || []).length, "skill")}`}</span><span>Select a bar to see its postings</span></div>`
          : `<p class="muted">No skills were found in the posting snippets.</p>`}
      </section>`;

    // pay card
    let payBody;
    if (group) {
      const lo = group.min, hi = group.max, span = hi - lo || 1;
      const x = (v) => ((v - lo) / span) * 100;
      payBody = `
        <div class="legend-inline"><span><i class="sw-iqr"></i>Middle 50%</span><span><i class="sw-med"></i>Median</span><span><i class="sw-span"></i>Full range</span></div>
        <div class="range-fig" data-tip-title="${esc(`${group.currency} ${PERIOD[group.period]}`)}" data-tip-body="${esc(`Median ${money(group.median)} · middle 50% ${money(group.p25)} – ${money(group.p75)} · range ${money(lo)} – ${money(hi)} · ${plural(group.n_postings, "posting")}`)}">
          <div class="range-axis" role="img" aria-label="Employer-disclosed pay: median ${money(group.median)}, middle 50% ${money(group.p25)} to ${money(group.p75)}, range ${money(lo)} to ${money(hi)} ${esc(group.currency)} ${esc(PERIOD[group.period])}">
            <span class="range-track"></span>
            <span class="range-cap" style="left:0%"></span><span class="range-cap" style="left:100%"></span>
            <span class="range-iqr" style="left:${x(group.p25)}%;width:${Math.max(0.8, x(group.p75) - x(group.p25))}%"></span>
            <span class="range-median" style="left:${x(group.median)}%"></span>
          </div>
          <div class="range-labels">
            <span class="edge-l" style="left:0%"><small>Min</small>${money(lo)}</span>
            <span style="left:${x(group.median)}%"><small>Median</small>${money(group.median)}</span>
            <span class="edge-r" style="left:100%"><small>Max</small>${money(hi)}</span>
          </div>
        </div>`;
    } else {
      payBody = `<p class="muted">${esc(rec.salary_band_unavailable_reason || "No employer-disclosed salaries with a known currency and period.")}</p>`;
    }
    const exclusions = sal.excluded || [];
    const payCard = `
      <section class="card">
        <div class="section-head"><h2 class="card-title">Compensation</h2>${band ? conf(band.confidence) : ""}</div>
        <p class="section-note">Employer-disclosed salaries only${group ? `: ${esc(group.currency)} ${esc(PERIOD[group.period])}, ${plural(group.n_postings, "posting")}` : ""}. Adzuna estimates are never mixed in and currencies are never converted.</p>
        ${payBody}
        <dl class="stat-list">
          <dt>Employer-disclosed</dt><dd>${int(sal.disclosed_ids.length)} of ${int(sal.total_postings)} (${pct(sal.disclosed_share)})</dd>
          <dt>Adzuna estimate only (excluded)</dt><dd>${int(sal.predicted_ids.length)}</dd>
          <dt>No salary</dt><dd>${int(sal.no_salary_ids.length)}</dd>
        </dl>
        ${exclusions.length ? `<p class="section-note" style="margin:12px 0 0">Left out of pay statistics: ${esc(
          Object.entries(exclusions.reduce((acc, x) => ((acc[x.reason] = (acc[x.reason] || 0) + 1), acc), {}))
            .map(([reason, count]) => `${count} × ${reason.replace(/_/g, " ")}`).join(" · "))}.</p>` : ""}
        ${group ? `<div class="chart-foot"><button class="linkish" data-ev="salary">See the ${plural(group.n_postings, "posting")} behind this range</button><span>${esc((sal.conversion_rules || []).join(" "))}</span></div>` : ""}
      </section>`;

    // employers chart
    const emps = (dem.top_employers || []).slice(0, 8);
    const maxEmp = Math.max(1, ...emps.map((e) => e.n_postings));
    const employersCard = `
      <section class="card">
        <div class="section-head"><h2 class="card-title">Top hiring employers</h2></div>
        <p class="section-note">Postings per employer among the ${plural(n, "analysed posting")}. Posted ${esc(date(dem.oldest))} – ${esc(date(dem.newest))}.</p>
        ${emps.length ? `<div class="bars">${emps.map((e, i) => `
          <button class="bar-row" data-ev="employer" data-i="${i}" data-tip-title="${esc(e.name)}" data-tip-body="${esc(plural(e.n_postings, "posting"))}">
            <span class="bar-name">${esc(e.name)}</span>
            <span class="bar-track"><span class="bar-fill" style="width:${(e.n_postings / maxEmp) * 100}%"></span></span>
            <span class="bar-value"><b>${int(e.n_postings)}</b></span></button>`).join("")}</div>`
          : '<p class="muted">No employer names were available.</p>'}
      </section>`;

    const limitsCard = `
      <section class="card">
        <div class="section-head"><h2 class="card-title">Sample &amp; data limits</h2></div>
        <dl class="stat-list">
          <dt>Postings analysed</dt><dd>${int(n)}</dd>
          <dt>Duplicates removed</dt><dd>${int(rn.duplicates_removed)}</dd>
          <dt>Excluded as unrelated titles</dt><dd>${int((rn.relevance_exclusions || []).length)}</dd>
          <dt>Postings naming a skill</dt><dd>${int(sk.postings_with_skills)} (${pct(coverage)})</dd>
          <dt>Search attempts</dt><dd>${int((rn.search_log || []).length)}</dd>
        </dl>
        <p class="section-note" style="margin:14px 0 0">Confidence: High needs ≥ ${int(rn.confidence_rules.high_min_support)} supporting postings and good data quality; Medium ≥ ${int(rn.confidence_rules.medium_min_support)}; fewer is Low. Candidate supply is not measured, so the outlook is a demand-side signal.</p>
      </section>`;

    const postingsCard = `
      <section class="card" style="margin-bottom:16px" id="postings-card">
        <div class="section-head"><h2 class="card-title">Postings</h2><span class="muted small">Metadata only; descriptions stay with the source ad.</span></div>
        <div id="postings-body"><p class="muted">Loading postings…</p></div>
      </section>`;

    const qa = rn.questions_and_answers || [];
    const notesCard = `
      <section class="card notes">
        <h2 class="card-title">Run notes</h2>
        <details ${qa.length ? "open" : ""}><summary>Clarifying questions <span class="count">${qa.length ? plural(qa.length, "answer") : "none: request was clear"}</span></summary>
          ${qa.length ? `<div class="qa">${qa.map((x) => `<div><div class="q">Round ${esc(x.round)} · ${esc(x.question)}</div><div class="a">${esc(x.answer || "(no answer)")}</div></div>`).join("")}</div>` : ""}</details>
        ${rn.search_plan ? `<details><summary>Search plan <span class="count">drafted before fetching · ${plural(rn.search_plan.steps.length, "step")}${(rn.plan_reviews || []).length ? ` · ${esc(rn.plan_reviews[0].decision)} by you` : ""}</span></summary>
          <ul><li>Title variants: ${rn.search_plan.title_variants.map((t) => `‘${esc(t)}’`).join(" → ")}${rn.search_plan.title_variants.length === 1 ? " (no seniority words to drop)" : ""}</li>
          <li>Locations: ${rn.search_plan.locations.map((l) => esc(l || "whole country")).join(" → ")} · last ${int(rn.search_plan.max_days_old)} days · target ${int(rn.search_plan.target_postings)} relevant postings</li>
          ${rn.search_plan.steps.map((st, i) => `<li><b>Step ${i + 1}</b>: ‘${esc(st.title)}’ in ${esc(st.location || "whole country")}: ${esc(st.reason)}${i ? " (only if still too few)" : ""}</li>`).join("")}
          ${(rn.plan_reviews || []).map((r) => `<li><b>Your review</b>: ${esc(r.note)}</li>`).join("")}</ul></details>` : ""}
        <details><summary>Search log <span class="count">${plural((rn.search_log || []).length, "attempt")}</span></summary>
          <ul>${(rn.search_log || []).map((a) => `<li><b>Attempt ${esc(a.attempt)}</b> (${esc(a.strategy)}): '${esc((a.titles || []).join(", "))}' in ${esc(a.location || "whole country")} → ${int(a.fetched)} returned, ${int(a.new_unique)} new${a.cache_hit ? " · cache" : a.chosen_by ? ` · ${plural(a.api_calls || 0, "API call")}` : " · no request"}${a.chosen_by ? ` · arguments chosen by ${esc(a.chosen_by)}` : ""}${(a.errors || []).length ? ` · ${esc(a.errors.join("; "))}` : ""}</li>`).join("")}</ul></details>
        ${rn.skill_extraction ? `<details><summary>Skill extraction <span class="count">${plural(rn.skill_extraction.batches, "batch", "batches")} of up to ${int(rn.skill_extraction.batch_size)}</span></summary>
          <ul><li>Batch outcomes: ${esc(Object.entries(rn.skill_extraction.statuses || {}).map(([k, v]) => `${v} ${k}`).join(", "))}</li>
          ${rn.skill_extraction.model_kept != null ? `<li>${int(rn.skill_extraction.model_kept)} skill mentions from the model kept after checking they appear in the posting text</li>` : ""}
          <li>${int(rn.skill_extraction.rejected_count)} model suggestions rejected; ${int(rn.skill_extraction.dictionary_added)} added from the known-skill list</li>
          ${(rn.skill_extraction.rejected_examples || []).slice(0, 5).map((r) => `<li class="p-sub">Rejected “${esc(r.skill)}” for <span class="mono">${esc(r.posting_id)}</span>: ${esc(r.reason)}</li>`).join("")}</ul></details>` : ""}
        <details><summary>Assumptions <span class="count">${int((rn.assumptions || []).length)}</span></summary>
          <ul>${(rn.assumptions || []).map((a) => `<li>${esc(a)}</li>`).join("")}</ul></details>
        <details><summary>Limitations <span class="count">${int((rn.limitations || []).length)}</span></summary>
          <ul>${(rn.limitations || []).map((a) => `<li>${esc(a)}</li>`).join("")}</ul></details>
        ${rn.attribution ? `<p class="attribution">${esc(rn.attribution)}</p>` : ""}
      </section>`;

    root.innerHTML = head + kpis +
      `<div class="grid two">${outlookCard}${recCard}</div>` + insights +
      `<div class="grid two">${skillsCard}${payCard}</div>` +
      `<div class="grid two">${employersCard}${limitsCard}</div>` + postingsCard + notesCard;

    wireBrief(root, ctx);
    if (ctx.postings) renderPostingsTable(ctx);
  }

  function wireBrief(root, ctx) {
    const b = ctx.brief, st = b.statistics, rec = b.recommendations;
    root.addEventListener("click", (ev) => {
      const t = ev.target.closest("[data-ev],[data-toggle]");
      if (!t) return;
      if (t.dataset.toggle === "skills") {
        const chart = $('[data-chart="skills"]', root), table = $('[data-table="skills"]', root);
        const showTable = table.hidden;
        table.hidden = !showTable; chart.hidden = showTable;
        t.textContent = showTable ? "Chart view" : "Table view";
        return;
      }
      const i = Number(t.dataset.i);
      switch (t.dataset.ev) {
        case "insight": { const x = b.insights[i]; return openEvidence(ctx, `${x.id}: ${x.statement}`, `${plural(x.support_count, "posting")} · confidence ${x.confidence}`, x.supporting_posting_ids); }
        case "skill": { const s = st.skills.skills[i]; return openEvidence(ctx, s.skill, `Named in ${plural(s.n_postings, "posting")} (${pct(s.share)} of postings naming a skill)`, s.posting_ids); }
        case "topskill": { const s = rec.top_skills[i]; return openEvidence(ctx, s.skill, `Recommended skill · ${plural(s.support_count, "posting")}`, s.supporting_posting_ids); }
        case "employer": { const e = st.demand.top_employers[i]; return openEvidence(ctx, e.name, plural(e.n_postings, "posting"), e.posting_ids); }
        case "title": return openEvidence(ctx, rec.job_title.title, rec.job_title.rationale, rec.job_title.supporting_posting_ids);
        case "band": return openEvidence(ctx, "Salary band", rec.salary_band.basis, rec.salary_band.supporting_posting_ids);
        case "salary": { const g = primaryGroup(b); return openEvidence(ctx, "Employer-disclosed pay", `${g.currency} ${PERIOD[g.period]} · ${plural(g.n_postings, "posting")}`, g.posting_ids); }
      }
    });
    root.addEventListener("mousemove", (ev) => {
      const t = ev.target.closest("[data-tip-title]");
      if (t) showTip(ev, t.dataset.tipTitle, t.dataset.tipBody || ""); else hideTip();
    });
    root.addEventListener("mouseleave", hideTip);
  }

  function renderPostingsTable(ctx) {
    const body = $("#postings-body");
    if (!body || !ctx.postings) return;
    const rows = ctx.postings.postings || [];
    const PAGE = 10;
    let showAll = false;
    const draw = (filter) => {
      const f = filter.toLowerCase();
      const matches = rows.filter((p) => !f || [p.title, p.employer, p.location].some((v) => (v || "").toLowerCase().includes(f)));
      const shown = showAll || f ? matches : matches.slice(0, PAGE);
      const more = $("#postings-more");
      more.hidden = showAll || f || matches.length <= PAGE;
      more.textContent = `Show all ${int(matches.length)} postings`;
      $("#postings-rows").innerHTML = shown.map((p) => {
        const url = safeUrl(p.source_url);
        return `<tr>
          <td><div class="p-title">${url ? `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(p.title)} ${ICON.ext}</a>` : esc(p.title)}</div>
              <div class="p-sub">${esc(p.employer || "Employer not given")} · ${esc(p.location || "")}</div></td>
          <td class="num hide-sm">${esc(date(p.created))}</td>
          <td class="hide-sm">${salaryText(p)}</td>
          <td><div class="supports">${p.status === "analysed" ? (p.supports || []).map((s) => `<span class="tag">${esc(s)}</span>`).join("") : `<span class="tag tag-warn">${esc(p.status)}</span>`}</div></td>
        </tr>`;
      }).join("") || `<tr><td colspan="4" class="muted">No postings match “${esc(filter)}”.</td></tr>`;
      $("#postings-count").textContent = `Showing ${int(shown.length)} of ${int(rows.length)}`;
    };
    body.innerHTML = `
      <div class="postings-tools"><input type="search" id="postings-filter" placeholder="Filter by title, employer or location" aria-label="Filter postings">
        <span class="muted small" id="postings-count"></span></div>
      <div class="table-wrap"><table>
        <thead><tr><th>Posting</th><th class="num hide-sm">Posted</th><th class="hide-sm">Salary</th><th>Supports</th></tr></thead>
        <tbody id="postings-rows"></tbody></table></div>
      <button class="btn btn-ghost btn-sm" id="postings-more" type="button" style="margin-top:12px" hidden></button>
      ${ctx.postings.attribution ? `<p class="attribution">${esc(ctx.postings.attribution)}. ${esc(ctx.postings.note || "")}</p>` : ""}`;
    $("#postings-filter").addEventListener("input", (e) => draw(e.target.value.trim()));
    $("#postings-more").addEventListener("click", () => { showAll = true; draw($("#postings-filter").value.trim()); });
    draw("");
  }

  // ---------- examples ----------
  async function loadSamples() {
    if (S.samples) return;
    try {
      S.samples = await api("/api/samples");
    } catch (e) {
      $("#example-slot").innerHTML = banner("error", "Could not load examples", esc(e.detail));
      return;
    }
    $("#examples-label").textContent = `${S.samples.label}. Each one was produced by this agent and saved in the repository; they are not live results.`;
    $("#example-picker").innerHTML = S.samples.samples.map((s) => `
      <button class="example-pick" role="tab" data-sample="${esc(s.name)}"><b>${esc(s.request || s.name)}</b>
        <span>Saved ${esc(date(s.generated_at))}</span></button>`).join("");
    if (S.samples.samples.length) showSample(S.samples.samples[0].name);
  }

  async function showSample(name) {
    $$(".example-pick").forEach((b) => {
      const on = b.dataset.sample === name;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-selected", String(on));
    });
    const slot = $("#example-slot");
    slot.innerHTML = '<p class="muted">Loading example…</p>';
    try {
      const data = await api(`/api/samples/${encodeURIComponent(name)}`);
      const ctx = {
        mode: "example",
        label: `Generated ${date(data.generated_at)} from cached Adzuna responses with this agent.`,
        exports: { json: `/api/samples/${encodeURIComponent(name)}/brief.json`, md: `/api/samples/${encodeURIComponent(name)}/brief.md` },
        postings: data.postings,
      };
      renderBrief(slot, data.brief, ctx);
    } catch (e) {
      slot.innerHTML = banner("error", "Could not load this example", esc(e.detail));
    }
  }

  // ---------- init ----------
  function init() {
    $("#research-form").addEventListener("submit", onSubmit);
    FIELDS.forEach((f) => $(`#${f}`).addEventListener("input", () => setFieldError(f, "")));
    $$(".tab").forEach((t) => t.addEventListener("click", () => {
      if (t.dataset.view === "examples") navigate("#examples");
      else navigate(S.threadId ? `#run=${encodeURIComponent(S.threadId)}` : "#research");
    }));
    document.addEventListener("click", (ev) => {
      const t = ev.target.closest("[data-action],[data-goto],[data-sample]");
      if (!t) return;
      if (t.dataset.action === "reset") resetRun();
      if (t.dataset.goto) navigate(`#${t.dataset.goto}`);
      if (t.dataset.sample) showSample(t.dataset.sample);
    });
    $("#drawer-close").addEventListener("click", closeDrawer);
    $("#drawer-backdrop").addEventListener("click", closeDrawer);
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("#drawer").hidden) closeDrawer(); });

    window.addEventListener("hashchange", route);
    loadStatus();
    loadMemory();
    route();
  }
  init();
})();
