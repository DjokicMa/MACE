/* The Workflows document (GUI_WORKFLOW_DESIGN.md section 4.7, Phase 3): a
 * read-only view of the workflows under this folder, the ones started from
 * the CLI included. Everything comes from /api/workflow/list and
 * /api/workflow/status, which derive it on each call from the plan, the
 * workflow's database (read-only), your SLURM jobs and the control file:
 * the same answer as `mace workflow --status ID --json`.
 *
 * Live: the server sends workflow.changed after a poll of your jobs that
 * changed a step (and jobs.finished when a job leaves the queue); the shell
 * passes both to changed(). While the view is shown it also refreshes every
 * poll interval, so the time left of running steps moves on.
 *
 * Actions (Phase 5): each button runs one CLI command in the workflow's
 * folder (workflow_actions.py): Pause, Resume and Cancel are
 * `mace workflow --pause|--resume|--cancel ID` (Cancel lists the exact jobs
 * it would scancel and asks first); a failed step's Recover previews
 * `mace recover --calc-id ID --dry-run`, then runs it; a step that was not
 * submitted gets Process Now (`mace workflow --process ID`); Clone opens the
 * builder pre-filled from the workflow. Resume, Cancel, Recover and Process
 * Now are turned off while MACE GUI is open to the network. Recover is the
 * Jobs panel's flow (recover_flow.js). */
import { recoverFlow } from "./recover_flow.js";
const STATE_ICON = { planned: "circle-dot", waiting: "clock", stale: "triangle-alert", held: "pause", paused: "pause",
  canceled: "circle-x", queued: "clock", running: "loader-circle", ending: "loader-circle", completed: "circle-check",
  failed: "circle-alert", recovering: "rotate-cw", blocked: "minus" };
const TONE = { planned: "idle", waiting: "info", stale: "warn", held: "warn", paused: "warn", canceled: "idle",
  queued: "info", running: "accent", ending: "info", completed: "ok", failed: "bad", recovering: "warn", blocked: "bad",
  attention: "bad" };
const ORDER = ["planned", "waiting", "queued", "running", "ending", "completed", "failed", "recovering", "stale", "held",
  "blocked", "paused", "canceled"];

function when(iso) {
  if (!iso) return "";
  const d = new Date(String(iso).replace(" ", "T"));
  if (isNaN(d)) return String(iso);
  const today = new Date().toDateString() === d.toDateString();
  return `${today ? "today" : d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" })} ` +
    d.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit", hour12: false });
}
const keyOf = (w) => `${w.folder_rel || ""}::${w.workflow_id}`;
const stepName = (s) => { const m = /^(.*)_(\d+)$/.exec(s || ""); return m ? `${m[1]} (step ${m[2]})` : s; };

export function createWorkflowView(host, H) {
  const { api, esc, icon, toast } = H;
  let cur = null, list = null, status = null, timer = 0, loading = null, again = false, pollS = 60, shown = false;
  let busy = "";             // the action running now (its buttons are disabled meanwhile)
  host.innerHTML = `<div class="wfv">
    <div class="wfv-head"><h2>Workflows</h2><span class="wfv-strip muted small" aria-live="polite"></span>
      <button type="button" class="tb-btn-text wfv-refresh">${icon("refresh-cw")}<span>Refresh</span></button>
      <button type="button" class="tb-btn-text primary wfv-new">${icon("plus")}<span>New Workflow…</span></button></div>
    <div class="wfv-body">
      <nav class="wfv-list" aria-label="Workflows in this folder"></nav>
      <section class="wfv-detail" aria-live="off" tabindex="-1"></section>
    </div></div>`;
  const $ = (s) => host.querySelector(s);
  const listEl = $(".wfv-list"), detail = $(".wfv-detail"), strip = $(".wfv-strip");

  /* Replace a region only when its content changed (a refresh that changed
   * nothing leaves the buttons, and a click on them, alone); keep the focus
   * on the same workflow or step button across a real change. */
  function setHtml(el, html) {
    if (el._html === html) return;
    const f = document.activeElement && el.contains(document.activeElement) ? document.activeElement : null;
    const sel = f && (f.dataset.key ? `[data-key="${CSS.escape(f.dataset.key)}"]`
      : f.dataset.mid !== undefined && f.dataset.step ? `.wfv-node[data-mid="${CSS.escape(f.dataset.mid)}"][data-step="${CSS.escape(f.dataset.step)}"]`
        : f.dataset.open ? `[data-open="${CSS.escape(f.dataset.open)}"]` : null);
    el.innerHTML = html;
    el._html = html;
    if (sel) { const again = el.querySelector(sel); if (again) again.focus(); }
  }

  const badge = (state, label, help) =>
    `<span class="wfv-badge tone-${TONE[state] || "idle"}" title="${esc(help || "")}">${icon(STATE_ICON[state] || "circle-dot")}<span>${esc(label || state)}</span></span>`;

  function renderList() {
    const items = (list && list.workflows) || [];
    if (!list) { setHtml(listEl, `<p class="muted small wfv-pad">Loading…</p>`); return; }
    if (!items.length) { setHtml(listEl, ""); return; }
    const sel = cur && cur.wfKey;
    setHtml(listEl, `<ul>${items.map((w) => {
      const k = keyOf(w), on = k === sel;
      const sub = [w.folder_rel ? w.folder_rel : "this folder", `${w.materials} material${w.materials === 1 ? "" : "s"}`].join(" · ");
      return `<li><button type="button" class="wfv-item${on ? " on" : ""}" data-key="${esc(k)}" aria-current="${on ? "true" : "false"}">
        <span class="wfv-item-title">${esc(w.label || "Unnamed workflow")}</span>
        ${badge(w.state, w.state_label, w.state_help)}
        ${itemCounts(w)}
        <span class="wfv-item-seq small">${esc((w.sequence || []).join(" → "))}</span>
        <span class="wfv-item-sub muted small">${esc(sub)}</span>
        <span class="wfv-item-sub muted small mono">${esc(w.workflow_id)}</span></button></li>`;
    }).join("")}</ul>`);
  }

  /** A listed workflow's steps that need the user, after its state: "Failed 1 · Not submitted 1 · Held 1". */
  function itemCounts(w) {
    const c = w.counts || {}, labels = (list && list.states) || {};
    const parts = [["failed", c.failed, ""], ["stale", c.stale, ""], ["held", w.held_total, heldText(w.held)]]
      .filter(([, n]) => n > 0)
      .map(([k, n, tip]) => `<span class="tone-${TONE[k]}"${tip ? ` title="${esc(tip)}"` : ""}>${esc((labels[k] || [k === "held" ? "Held" : k])[0])} <b>${n}</b></span>`);
    return parts.length ? `<span class="wfv-item-counts small">${parts.join(" · ")}</span>` : "";
  }

  function emptyHtml() {
    return `<div class="wfv-empty"><h3>No workflows in this folder</h3>
      <p>A workflow runs a chain of calculations (for example OPT → SP → BAND → DOSS) for each structure, submitting each step when the one before it finishes.
      Workflows started from the command line show here too, with every step's state.</p>
      <p><button type="button" class="tb-btn-text primary wfv-new">${icon("plus")}<span>New Workflow…</span></button>
        <span class="muted small">pick structures and steps; you see exactly what runs before anything is submitted</span></p>
      <p>Or from the command line, for example:</p>
      <div class="wfv-cmd"><code>mace submit --progress opt_sp *.d12</code><button type="button" class="tb-btn-text" data-copy="mace submit --progress opt_sp *.d12">${icon("copy")}<span>Copy</span></button></div>
      <p class="muted small">Workflows are found in this folder and two levels of subfolders (wherever a <code>workflow_configs/</code> folder holds a plan).</p></div>`;
  }

  /* A mixed-code workflow (plan_version): each node names its code, and a sampled step (and the steps after it in
   * its branches) has one entry per frame, `<step>#f<i>`, in `frames`; a structure run with several magnetic orderings
   * has one entry per ordering there, `<step>#<id>` with its `ordering`; an entry's details are found like a step's. */
  const findNode = (m, step) => {
    for (const x of (m && m.nodes) || []) {
      if (x.step === step) return x;
      const f = (x.frames || []).find((y) => y.step === step);
      if (f) return f;
    }
    return null;
  };
  const frameOf = (step) => {
    const k = /^(.*)#f(\d+)$/.exec(step || "");
    if (k) return { step: k[1], frame: k[2] };
    const o = /^(.*)#([^#]+)$/.exec(step || "");
    return o ? { step: o[1], ordering: o[2] } : null;
  };
  const nodeName = (step) => {
    const k = frameOf(step);
    if (!k) return stepName(step);
    return k.ordering ? `${stepName(k.step)}, ordering ${k.ordering}` : `${stepName(k.step)}, frame ${k.frame}`;
  };
  // a step whose entries are magnetic orderings (each carries its `ordering`), not sampled frames
  const byOrdering = (n) => (n.frames || []).some((f) => f.ordering);
  const labelOf = (n) => n.label || ((status && status.states && status.states[n.state]) || [n.state])[0];
  const helpOf = (n) => n.refused ? "The step it is built from finished, but this step cannot follow it (Why says the reason)."
    : n.help || ((status && status.states && status.states[n.state]) || [])[1] || "";
  const codeName = (c) => ((status && status.codes && status.codes[c]) || {}).name || c;

  function nodeButton(m, n, frame) {
    const sel = cur && cur.wfNode && cur.wfNode.mid === m.material_id && cur.wfNode.step === n.step;
    const eta = n.eta || null;
    const pct = eta && eta.percent !== null && eta.percent !== undefined ? Math.max(0, Math.min(100, eta.percent)) : null;
    const extra = n.frames ? "" : n.state === "running" ? (eta ? esc(eta.text) : "time left unknown") :
      n.attempts > 1 ? `attempt ${n.attempts}` : "";
    const label = labelOf(n);
    const aria = `${m.material_id}, ${nodeName(n.step)}: ${label}${extra ? `, ${extra}` : ""}`;
    const group = n.group ? `<span class="wfv-att" title="${n.frames ? (byOrdering(n) ? "Orderings completed" : "Frames completed") : "Strained single points finished"}">${n.group.done}/${n.group.total}</span>` : "";
    const code = n.code && !frame ? `<span class="wfv-badge tone-idle wfv-code" title="Code">${esc(codeName(n.code))}</span>` : "";
    return `<button type="button" class="wfv-node tone-${TONE[n.state] || "idle"}${sel ? " on" : ""}" data-mid="${esc(m.material_id)}" data-step="${esc(n.step)}"
      aria-pressed="${sel ? "true" : "false"}" aria-label="${esc(aria)}" title="${esc(helpOf(n))}">
      <span class="wfv-node-state">${icon(STATE_ICON[n.state] || "circle-dot")}<span>${esc(label)}</span>${n.attempts > 1 ? `<span class="wfv-att" title="Attempts (recoveries included)">×${n.attempts}</span>` : ""}${group}${frame ? `<span class="wfv-att">${n.ordering ? esc(n.ordering) : `frame ${esc(n.frame)}`}</span>` : ""}</span>
      ${extra && n.state === "running" ? `<span class="wfv-node-eta small">${extra}</span>` : ""}
      ${pct !== null && n.state === "running" ? `<span class="wfv-bar" aria-hidden="true"><span style="width:${pct}%"></span></span>` : ""}
      ${code}
    </button>`;
  }

  function nodeCell(m, n) {
    if (!(n.frames && n.frames.length)) return `<td>${nodeButton(m, n, false)}</td>`;
    // the step, then its frames (or its orderings) indented under it in the order of the branch index
    return `<td><div class="wfv-cell-frames" data-step="${esc(n.step)}">${nodeButton(m, n, false)}
      <div class="wfv-frames" role="group" aria-label="${esc(`${m.material_id}, ${stepName(n.step)}: one entry per ${byOrdering(n) ? "ordering" : "frame"}`)}">${n.frames.map((f) => nodeButton(m, f, true)).join("")}</div></div></td>`;
  }

  function nodeDetail(st) {
    const sel = cur && cur.wfNode;
    if (!sel) return `<p class="muted small wfv-hint">Select a step to see its job, files and progress.</p>`;
    const m = (st.materials || []).find((x) => x.material_id === sel.mid);
    const n = findNode(m, sel.step);
    if (!n) return "";
    const rows = [];
    const add = (k, v) => { if (v !== null && v !== undefined && v !== "") rows.push(`<tr><th scope="row">${esc(k)}</th><td>${v}</td></tr>`); };
    add("State", `${badge(n.state, labelOf(n), helpOf(n))} <span class="small">${esc(helpOf(n))}</span>`);
    if (n.reason) add("Why", esc(n.reason));
    if (n.refused && n.refused.fix) add("Fix", esc(`add ${n.refused.fix} before ${n.refused.step || n.step}`));
    add("Built from", n.parent ? esc(nodeName(n.parent)) : "the input structure");
    // a later deck of one material given with its first one: this step's settings (mace workflow --status: "Settings")
    if (n.settings_from) add("Settings", esc(`from ${n.settings_from}`));
    if (n.code) add("Code", esc(codeName(n.code)));
    // the contract's "geometry from LAMMPS NVT, frame 40" under the label Geometry: "Geometry: from LAMMPS NVT, frame 40"
    if (n.geometry) add("Geometry", esc(n.geometry.replace(/^geometry (?=from )/, "")));
    if ((n.handoff || []).length) add("Hand-off", `<ul class="wfv-handoff small">${n.handoff.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`);
    if (n.job_id) add("SLURM job", `<span class="mono">${esc(n.job_id)}</span>${n.squeue_state ? ` <span class="muted small">(${esc(n.squeue_state.toLowerCase())})</span>` : ""}`);
    if (n.elapsed) add("Run time", `${esc(n.elapsed)}${n.time_limit ? ` of ${esc(n.time_limit)}` : ""}`);
    if (n.eta) {
      add("Time left", esc(n.eta.text));
      if (n.eta.summary) add("Progress", esc(n.eta.summary));
      if (n.eta.basis && n.eta.basis !== n.eta.text) add("Estimate", `<span class="small">${esc(n.eta.basis)}</span>`);
      if (n.eta.risk && n.eta.risk.sentence) add("Walltime", `<span class="small wfv-risk">${esc(n.eta.risk.sentence)}</span>`);
    }
    if (n.attempts > 1) add("Attempts", `${n.attempts} <span class="muted small">(recoveries resubmit a failed step)</span>`);
    if (n.group) add(n.frames ? (byOrdering(n) ? "Orderings" : "Frames") : "Strained runs", `${n.group.done} of ${n.group.total} ${n.frames ? "completed" : "finished"}${n.group.failed ? `, ${n.group.failed} failed` : ""}${n.group.running ? `, ${n.group.running} running` : ""}`);
    if (n.relaxation_time) {
      const rt = n.relaxation_time;
      add("Relaxation time", `${esc(rt.relaxation_time_fs)} fs <span class="muted small">(${rt.fallback ? `fallback: ${esc(rt.reason || "")}` : `from ${esc(rt.source)}, ${esc(rt.carrier)}s along ${esc(rt.axis)}${rt.low_confidence ? ", low confidence" : ""}`})</span>`);
    }
    if (n.calc_id) add("Calculation", `<span class="mono small">${esc(n.calc_id)}</span>`);
    if (n.error_text || n.error_type) add("Error", `<span title="${esc(n.error_type || "")}">${esc(n.error_text || n.error_type)}</span>`);
    if (n.submitted_at) add("Submitted", esc(when(n.submitted_at)));
    if (n.completed_at) add("Finished", esc(when(n.completed_at)));
    const btns = [];
    if (n.out_rel) btns.push(`<button type="button" class="tb-btn-text" data-open="${esc(n.out_rel)}" data-kind="out">${icon("file-text")}<span>Open Output</span></button>`);
    if (n.deck_rel) btns.push(`<button type="button" class="tb-btn-text" data-open="${esc(n.deck_rel)}" data-kind="deck">${icon("file-code")}<span>Open Input Deck</span></button>`);
    if (n.script_rel) btns.push(`<button type="button" class="tb-btn-text" data-open="${esc(n.script_rel)}" data-kind="script">${icon("terminal")}<span>Open Job Script</span></button>`);
    if (n.job_id) btns.push(`<button type="button" class="tb-btn-text" data-job="${esc(n.job_id)}">${icon("activity")}<span>Job Details</span></button>`);
    // with no job or file, the sentence says so, also beside Open Calculation
    const none = btns.length ? "" : n.frames ? `<p class="muted small">Select ${byOrdering(n) ? "an ordering" : "a frame"} for its job and files.</p>` : `<p class="muted small">No job or files yet.</p>`;
    // a failed step's row in the workflow's database, on its Calculation page (U-059)
    if (n.state === "failed" && n.calc_id && st.database_rel) btns.push(`<button type="button" class="tb-btn-text" data-calc="${esc(n.calc_id)}">${icon("database")}<span>Open Calculation</span></button>`);
    const acts = nodeActions(st, m, n);
    return `<h3>${esc(m.material_id)} · ${esc(nodeName(n.step))}</h3>
      <table class="wfv-kv">${rows.join("")}</table>
      ${n.tau ? tauCard(n.tau) : ""}
      ${acts}
      ${none}${btns.length ? `<div class="wfv-actions">${btns.join("")}</div>` : ""}`;
  }

  /* The choice among the magnetic orderings of each structure that has one (`orderings` of the status: the lines of
   * `mace workflow --status` under "Orderings:"): one entry per structure with its state, its line (the chosen
   * ordering and the others' ΔE), its notes as a list; a warning carries a mark named "Warning", and a command is
   * selectable text with the view's copy control. A workflow without such a structure shows nothing here. */
  const ORD_STATE = { chosen: ["Chosen", "completed"], waiting: ["Waiting", "waiting"], held: ["On hold", "held"],
    blocked: ["Blocked", "blocked"], paused: ["Paused", "paused"] };
  function orderingsBlock(st) {
    const list = st.orderings || [];
    if (!list.length) return "";
    const note = (n) => {
      const mark = n.warning ? `<span class="wfv-ord-mark" role="img" aria-label="Warning" title="Warning">${icon("triangle-alert")}</span>` : "";
      let text = esc(n.text);
      const at = n.command ? n.text.indexOf(n.command) : -1;
      if (at >= 0) {
        text = `${esc(n.text.slice(0, at))}<code class="wfv-ord-cmd">${esc(n.command)}</code><button type="button" class="tb-btn-text wfv-ord-copy" data-copy="${esc(n.command)}" title="Copy the command">${icon("copy")}<span>Copy</span></button>${esc(n.text.slice(at + n.command.length))}`;
      }
      return `<li class="wfv-ord-note${n.warning ? " warn" : ""}">${mark}<span class="wfv-ord-text">${text}</span></li>`;
    };
    return `<section class="wfv-ord" aria-label="Orderings"><h4>Orderings</h4>${list.map((e) => {
      const [label, look] = ORD_STATE[e.state] || [e.state, e.state];
      return `<div class="wfv-ord-entry" data-mid="${esc(e.material)}" data-state="${esc(e.state)}">
        <p class="wfv-ord-line">${badge(look, label, "")}<span class="wfv-ord-head">${esc(e.line)}</span></p>
        ${(e.notes || []).length ? `<ul class="wfv-ord-notes small">${e.notes.map(note).join("")}</ul>` : ""}</div>`;
    }).join("")}</section>`;
  }

  /** A TAU step's result: what TRANSPORT runs with, and E1, C, the masses (with where they came from) and τ. */
  function tauCard(t) {
    const g = (x, d = 3) => (x === null || x === undefined ? "—" : Number(x).toPrecision(d));
    const res = [];
    for (const [car, axes] of Object.entries(t.results || {})) {
      for (const [ax, r] of Object.entries(axes)) {
        res.push(`<tr><th scope="row">${esc(car)} · ${esc(ax)}</th><td>${g(r.E1_eV)} eV <span class="muted small">(R² ${g(r.E1_r2, 2)})</span></td>
          <td>${g(r.C)} ${esc(r.C_unit)} <span class="muted small">(R² ${g(r.C_r2, 4)})</span></td>
          <td title="${esc(r.m_c_source || "")}">${g(r.m_c)} mₑ</td><td title="${esc(r.m_d_source || "")}">${g(r.m_d)} mₑ</td><td><b>${g(r.tau_fs, 4)} fs</b></td></tr>`);
      }
    }
    const sources = [];
    const first = ((t.results || {})[t.carrier] || {})[t.axis];
    if (first) sources.push(`m_c: ${first.m_c_source}`, `m_d: ${first.m_d_source}`);
    return `<div class="wfv-tau" data-part="tau-card"><h4>Relaxation time</h4>
      <p class="${t.fallback ? "sub-line warn" : ""}">${t.fallback ? `TRANSPORT ${t.held ? "is held (strict)" : `uses RELAXTIM ${esc(t.used_fs)} fs`}: fell back, ${esc(t.reason || "")}`
        : `TRANSPORT ${t.held ? "is held (strict: low confidence)" : `uses RELAXTIM ${esc(t.used_fs)} fs`}: ${esc(t.carrier)}s along ${esc(t.axis)}${t.low_confidence ? " (low confidence)" : ""}`}</p>
      ${t.held && t.to_go_on ? `<p class="wfv-go-on small" data-part="tau-go-on">${esc(t.to_go_on)}</p>` : ""}
      ${t.carrier_reason ? `<p class="muted small">Carrier: ${esc(t.carrier_reason)}. Axes: ${esc(t.axes_reason || "")}.</p>` : ""}
      ${res.length ? `<table class="wfv-kv"><tr><th></th><th scope="col">E1</th><th scope="col">C</th><th scope="col">m_c</th><th scope="col">m_d</th><th scope="col">τ</th></tr>${res.join("")}</table>` : ""}
      ${sources.length ? `<p class="muted small">${sources.map(esc).join("<br>")}</p>` : ""}
      ${(t.warnings || []).map((w) => `<p class="sub-line warn small">${esc(w)}</p>`).join("")}
      <p class="muted small">Acoustic-phonon (deformation-potential) τ: an upper bound where other scattering matters.${t.temperature_k ? ` T = ${esc(t.temperature_k)} K.` : ""}</p>
      ${t.summary_rel ? `<div class="wfv-actions"><button type="button" class="tb-btn-text" data-open="${esc(t.summary_rel)}">${icon("file-text")}<span>Open tau_summary.json</span></button></div>` : ""}</div>`;
  }

  /* ------------------------------------------------------------ actions */
  const network = (st) => !!((st && st.network) || (list && list.network));
  const NET = "Turned off while MACE GUI is open to the network";
  const held = (st) => { const c = (st.control || {}).state; return c === "paused" || c === "canceled" ? c : ""; };
  function actBtn(act, ic, label, help, why, primary) {
    const off = !!why || !!busy;
    // a grayed action's reason is its tooltip and the hidden line its aria-describedby names (words rule 9)
    const said = off ? why || "Wait for the action under way to finish." : "";
    return `<button type="button" class="tb-btn-text${primary ? " primary" : ""}" data-wact="${act}"${off ? ` disabled aria-describedby="wfv-why-${act}"` : ""}
      title="${esc(said || help)}">${icon(busy === act ? "loader-circle" : ic)}<span>${esc(label)}</span></button>${said ? `<span id="wfv-why-${act}" hidden>${esc(said)}</span>` : ""}`;
  }
  /** What a selected step can do: Recover a failed one, Process Now one that was not submitted. */
  function nodeActions(st, m, n) {
    const h = held(st), net = network(st);
    const out = [];
    if (n.state === "failed" && n.calc_id) {
      const why = h ? `Resume the workflow first: a ${h} workflow submits no recovery job` : net ? NET : "";
      out.push(`<div class="wfv-act-row">${actBtn("recover", "rotate-cw", "Recover…", "Show what mace recover would fix for this step, then resubmit it", why, true)}
        <span class="small muted">${esc(why || "Shows the fix first (mace recover --dry-run); nothing is resubmitted until you confirm.")}</span></div>`);
    }
    if (n.state === "stale") {
      const why = h ? `The workflow is ${h}: Resume starts its held steps` : net ? NET : "";
      out.push(`<div class="wfv-act-row">${actBtn("process", "play", "Process Now", "Submit this step the way the finished step's completion would have", why, true)}
        <span class="small muted">${esc(why || "Runs mace workflow --process: the steps whose completion step did not run are submitted now.")}</span></div>`);
    }
    return out.join("");
  }
  /** The workflow's own buttons (they replace the copyable command of Phase 3). */
  function wfActions(st) {
    const c = (st.control || {}).state || "active", net = network(st), done = st.state === "completed";
    const b = [];
    if (c === "active" && !done) b.push(actBtn("pause", "pause", "Pause", "Submit nothing new until it is resumed; queued and running jobs go on", ""));
    if (c !== "active") b.push(actBtn("resume", "play", "Resume", "Lift the hold and submit the steps held meanwhile", net ? NET : "", true));
    if (c !== "canceled" && !done) b.push(actBtn("cancel", "circle-x", "Cancel Workflow…", "Stop the workflow and cancel its queued and running jobs (they are listed first)", net ? NET : ""));
    const cl = st.clone || {};
    b.push(actBtn("clone", "copy", "Clone…", "A new workflow with the same structures, steps and settings, in the builder", cl.available ? "" : (cl.reason || "Cannot be cloned")));
    return `<div class="wfv-wf-actions" role="group" aria-label="Workflow actions">${b.join("")}</div>`;
  }
  const where = () => ({ folder: (status && status.folder_rel) || "", id: status && status.workflow_id });
  async function act(name, fn) {
    if (busy || !status || status.error) return;
    busy = name;
    renderDetail();
    try { await fn(); } catch (e) { if (e.state !== "canceled") toast(e.message, "error"); } finally {
      busy = "";
      await load();
      renderDetail();
    }
  }
  const control = (action, extra = {}) => H.apiTask("workflow/control", { ...where(), action, ...extra });
  async function pause() {
    const r = await control("pause");
    if (r.ok) toast("Paused: nothing new is submitted until you resume it", "success"); else toast(r.error || "Pause failed", "error");
  }
  async function resume() {
    const r = await control("resume");
    if (!r.ok) { toast(r.error || "Resume failed", "error"); return; }
    toast(r.steps_started ? `Resumed: ${r.steps_started} held step${r.steps_started === 1 ? "" : "s"} submitted` : "Resumed", "success");
    if (r.left_out_text) toast(r.left_out_text, "warning");
  }
  async function cancel() {
    const l = await control("cancel");
    if (!l.confirm) { toast(l.error || "Cancel failed", "error"); return; }
    const jobs = l.jobs || [], n = jobs.length;
    const pre = jobs.map((j) => `${j.job_id}  ${j.calc_type || ""}  ${j.material_id || ""}  (${String(j.state || "").toLowerCase()})`).join("\n");
    // each job's own scheduler (its "via", else the one in use, from the Jobs panel's answer; SLURM's words when
    // that cannot be read): scancel, another scheduler's command, or MACE's local queue (its commands are internal)
    let q = {};
    try { q = (await api("jobs?scope=all&refresh=0&visible=0")).queue || {}; } catch (e) { q = {}; }
    const inUse = q.backend || "slurm";
    const word = (b) => b === "slurm" ? "scancel" : b === "none" ? "MACE's local queue" : (b === inUse && q.commands && q.commands.cancel) || b;
    const words = [...new Set(jobs.map((j) => word(j.via || inUse)))];
    const who = inUse === "slurm" ? "SLURM" : inUse === "none" ? "MACE's local queue" : inUse;
    const body = `Cancel this workflow? ${n ? `${n === 1 ? "Its 1 queued or running job is" : `Its ${n} queued and running jobs are`} canceled (${words.join(" and ")}).`
      : l.squeue ? "None of its jobs is queued or running, so no job is canceled." : `${who} cannot be asked from here, so no job is canceled.`} Resume starts it again later.`;
    const asked = H.confirm({ title: "Cancel Workflow?", body, pre, yes: n ? `Cancel Workflow and ${n === 1 ? "1 Job" : `${n} Jobs`}` : "Cancel Workflow",
      no: "Keep It Running", defaultNo: true });
    // the command it runs, folded under Details (the dialog is drawn when confirm() is called)
    const dlgBody = document.querySelector("#setup-confirm[open] .dlg-body");
    if (dlgBody) dlgBody.insertAdjacentHTML("beforeend", `<details class="wfv-run-details"><summary>Details</summary><p class="small">This runs: <code>${esc(l.run_argv.join(" "))}</code></p></details>`);
    const ok = await asked;
    if (!ok) return;
    const r = await control("cancel", { confirm: true, jobs: jobs.map((j) => j.job_id) });
    if (r.changed) { toast(r.error, "warning"); return; }
    if (!r.ok && !(r.refused || []).length) { toast(r.error || "Cancel failed", "error"); return; }
    toast((r.canceled || []).length ? `Canceled (${words.join(" and ")}): ${r.canceled.join(", ")}` : "Canceled", "success");
    for (const x of r.refused || []) toast(`${x.job_id}: ${x.reason}`, "warning");
  }
  async function recover(n) {
    await recoverFlow(H, { one: true, title: `Recover ${cur.wfNode.mid} · ${stepName(n.step)}?`,
      preview: () => H.apiTask("workflow/recover/preview", { ...where(), calc_id: n.calc_id }),
      run: (b) => H.apiTask("workflow/recover/run", b) });
  }
  async function processNow() {
    const r = await H.apiTask("workflow/process", where());
    if (!r.ok) { toast(r.error || "Process Now failed", "error"); return; }
    toast(r.steps_started ? `${r.steps_started} step${r.steps_started === 1 ? "" : "s"} submitted` : "Nothing to submit: the step was started meanwhile, or its completion was already handled", r.steps_started ? "success" : "warning");
    if (r.left_out_text) toast(r.left_out_text, "warning");
  }
  async function cloneIt() {
    const r = await api(`workflow/clone?id=${encodeURIComponent(where().id)}&folder=${encodeURIComponent(where().folder)}`);
    if (!r.available) { toast(r.reason || "This workflow cannot be cloned", "warning"); return; }
    if (H.newWorkflow) await H.newWorkflow({ clone: r });
  }

  function controlNote(st) {
    const c = (st.control || {}).state;
    let html = "";
    if (c === "paused") html = `<div class="wfv-note warn">${icon("pause")}<div><b>Paused.</b> Completions are recorded; no next step and no recovery job is submitted until you click Resume.</div></div>`;
    else if (c === "canceled") html = `<div class="wfv-note warn">${icon("circle-x")}<div><b>Canceled.</b> Resume starts it again.</div></div>`;
    if (!st.auto_progression) html += `<div class="wfv-note warn">${icon("pause")}<div><b>Automatic progression is off</b> in this plan: each next step waits for you.</div></div>`;
    if (st.squeue && !st.squeue.available) html += `<div class="wfv-note">${icon("info")}<div>SLURM cannot be asked from here: queued and running states are the database's.</div></div>`;
    if (network(st)) html += `<div class="wfv-note">${icon("info")}<div>MACE GUI is open to the network: Resume, Cancel, Recover and Process Now are turned off (Pause still works).</div></div>`;
    return html;
  }

  // the line under the heading: which database the view shows (workflow.py database_kind)
  const DB_KIND = { own: "Database: this workflow's own", archived: "Database: archived with the workflow (read-only)",
    shared: "Database: this folder's materials.db" };
  const HELD_WORDS = { budget: "queue budget full", workflow_cap: "the workflow's max_jobs reached",
    slurm_limit: "SLURM refused it (submit limit)", untrusted: "its database is not on your list of trusted databases" };
  // a database MACE does not continue by itself: the sentence and the command that allows it, ready to copy
  const trustNote = (t) => { const at = t.line.lastIndexOf(t.command); return `${esc(at < 0 ? t.line : t.line.slice(0, at))}${at < 0 ? "" : `<code>${esc(t.command)}</code> <button type="button" class="tb-btn-text sm" data-copy="${esc(t.command)}">Copy</button>`}`; };
  function heldText(held) {
    return Object.keys(held || {}).sort().map((k) => `${held[k]} ${HELD_WORDS[k] || k}`).join(", ");
  }
  function counts(st) {
    const c = st.counts || {}, labels = st.states || {};
    return ORDER.filter((k) => c[k]).map((k) => {
      const tip = k === "held" && st.held && Object.keys(st.held).length ? ` title="${esc(heldText(st.held))}"` : "";
      return `<span class="wfv-count tone-${TONE[k] || "idle"}"${tip}>${esc((labels[k] || [k])[0])} <b>${c[k]}</b></span>`;
    }).join("");
  }
  function heldNote(st) {
    const { untrusted = 0, ...h } = st.held || {}, n = Object.values(h).reduce((a, b) => a + b, 0);
    if (!n) return "";
    return `<div class="wfv-note">${icon("pause")}<div>${n} job${n === 1 ? " is" : "s are"} held (${esc(heldText(h))}): MACE submits ${n === 1 ? "it" : "them"} as slots of your queue budget free up. <span class="muted">mace queue status shows the budget; mace queue drain submits what fits now.</span></div></div>`;
  }

  function renderDetail() {
    if (!list) { setHtml(detail, ""); return; }
    if (!(list.workflows || []).length) { setHtml(detail, emptyHtml()); return; }
    const st = status;
    if (!st) { setHtml(detail, `<p class="muted">Loading…</p>`); return; }
    if (st.error) { setHtml(detail, `<p class="wfv-note warn">${icon("triangle-alert")}<span>${esc(st.error)}</span></p>`); return; }
    const seq = st.sequence || [];
    const meta = [];
    const add = (k, v) => { if (v) meta.push(`<dl><dt>${esc(k)}</dt><dd>${v}</dd></dl>`); };
    add("Workflow ID", `<span class="mono">${esc(st.workflow_id)}</span>`);
    add("Folder", esc(st.folder_rel || "this folder"));
    add("Started", esc(when(st.created)));
    add("Steps", esc(seq.join(" → ")));
    add("Plan", st.plan_rel ? `<button type="button" class="wfv-link" data-open="${esc(st.plan_rel)}" data-kind="plan" title="${esc(st.plan_rel)}">${esc(st.plan_rel.split("/").pop())}</button>` : "");
    // the workflow's database opened as a Database document titled with its name (U-059); its path is the tooltip
    add("Database", st.database_rel ? `<button type="button" class="wfv-link" data-opendb="1" title="${esc(st.database_rel)}">Open Database</button>`
      : esc(st.database || "none yet"));
    const head = seq.map((s, i) => {
      const parent = (st.materials[0] && st.materials[0].nodes[i] && st.materials[0].nodes[i].parent) || null;
      return `<th scope="col"><span class="wfv-col">${esc(s)}</span><span class="muted small">${parent ? `from ${esc(parent.replace(/_(\d+)$/, ""))}` : "first step"}</span></th>`;
    }).join("");
    const body = (st.materials || []).map((m) =>
      `<tr><th scope="row" class="mono">${esc(m.material_id)}</th>${m.nodes.map((n) => nodeCell(m, n)).join("")}</tr>`).join("");
    const legend = ORDER.filter((k) => st.states && st.states[k]).map((k) =>
      `<li>${badge(k, st.states[k][0], "")}<span class="small">${esc(st.states[k][1])}</span></li>`).join("");
    const legendOpen = !!detail.querySelector(".wfv-legend[open]");
    setHtml(detail, `<div class="wfv-title"><h3>${esc(st.label || "Unnamed workflow")}</h3>${badge(st.state, st.state_label, st.state_help)}<span class="small muted">${esc(st.state_help || "")}</span></div>
      ${DB_KIND[st.database_kind] ? `<p class="wfv-dbline small muted">${esc(DB_KIND[st.database_kind])}</p>` : ""}
      ${wfActions(st)}
      <div class="wfv-meta">${meta.join("")}</div>
      ${controlNote(st)}
      <div class="wfv-counts">${counts(st)}</div>
      ${st.trust && !st.trust.trusted ? `<div class="wfv-note warn" data-part="untrusted">${icon("pause")}<div>${trustNote(st.trust)}</div></div>` : ""}
      ${heldNote(st)}
      <div class="wfv-grid-wrap"><table class="wfv-grid"><caption class="sr-only">Steps of every material</caption>
        <thead><tr><th scope="col">Material</th>${head}</tr></thead><tbody>${body}</tbody></table></div>
      ${orderingsBlock(st)}<div class="wfv-node-detail">${nodeDetail(st)}</div>
      <details class="wfv-legend"${legendOpen ? " open" : ""}><summary>What the states mean</summary><ul>${legend}</ul></details>`);
  }

  function renderStrip() {
    const parts = [];
    if (list) parts.push(`${(list.workflows || []).length} workflow${(list.workflows || []).length === 1 ? "" : "s"}`);
    if (list && !list.slurm) parts.push("SLURM not reachable here");
    if (cur && cur._at) parts.push(`updated ${new Date(cur._at).toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false })}`);
    strip.textContent = parts.join(" · ");
  }

  async function load() {
    if (!cur) return;
    if (loading) { again = true; return loading; }
    const d = cur;
    loading = (async () => {
      try {
        list = await api("workflow/list");
        pollS = list.poll_seconds || pollS;
        const items = list.workflows || [];
        if (!d.wfKey || !items.some((w) => keyOf(w) === d.wfKey)) d.wfKey = items.length ? keyOf(items[0]) : null;
        const w = items.find((x) => keyOf(x) === d.wfKey);
        if (w) {
          try {
            status = await api(`workflow/status?id=${encodeURIComponent(w.workflow_id)}&folder=${encodeURIComponent(w.folder_rel || "")}&eta=1`);
          } catch (e) { status = { error: e.message }; }
        } else status = null;
        d._at = Date.now();
      } catch (e) {
        list = list || { workflows: [] };
        toast(`Workflows: ${e.message}`, "error");
      }
      if (cur === d) { renderList(); renderDetail(); renderStrip(); }
    })();
    try { await loading; } finally {
      loading = null;
      if (again) { again = false; load(); }
    }
  }

  function schedule() {
    clearTimeout(timer);
    if (!shown) return;
    timer = setTimeout(() => { if (shown && !document.hidden) load(); schedule(); }, Math.max(15, pollS) * 1000);
  }

  function nodeOf() {
    const sel = cur && cur.wfNode;
    const m = sel && status && (status.materials || []).find((x) => x.material_id === sel.mid);
    return m ? findNode(m, sel.step) : null;
  }

  host.addEventListener("click", (e) => {
    const t = e.target.closest("button");
    if (!t || !host.contains(t)) return;
    if (t.classList.contains("wfv-refresh")) { load(); return; }
    if (t.classList.contains("wfv-new")) { if (H.newWorkflow) H.newWorkflow({}); return; }
    if (t.dataset.wact) {
      const a = t.dataset.wact;
      const n = nodeOf();
      if (a === "pause") act(a, pause);
      else if (a === "resume") act(a, resume);
      else if (a === "cancel") act(a, cancel);
      else if (a === "clone") act(a, cloneIt);
      else if (a === "recover" && n) act(a, () => recover(n));
      else if (a === "process" && n) act(a, processNow);
      return;
    }
    if (t.dataset.key) {
      cur.wfKey = t.dataset.key; cur.wfNode = null; status = null;
      renderList(); renderDetail(); load();
      return;
    }
    if (t.dataset.mid !== undefined && t.dataset.step) {
      const same = cur.wfNode && cur.wfNode.mid === t.dataset.mid && cur.wfNode.step === t.dataset.step;
      cur.wfNode = same ? null : { mid: t.dataset.mid, step: t.dataset.step };
      renderDetail();
      return;
    }
    if ((t.dataset.opendb || t.dataset.calc) && status && status.database_rel) {
      // titled as the Explorer names the same file (shell.js openWorkflowDb's default when it is listed)
      H.openWorkflowDb(status.database_rel, { title: status.label ? `${status.label} (workflow database)` : undefined,
        calc: t.dataset.calc || undefined })
        .catch((err) => toast(err.message, "error"));
      return;
    }
    if (t.dataset.open) { H.openPath(t.dataset.open, t.dataset.kind); return; }
    if (t.dataset.job) { H.openJob(t.dataset.job); return; }
    if (t.dataset.copy) { H.copy(t.dataset.copy); toast("Copied", "success"); }
  });
  document.addEventListener("visibilitychange", () => { if (shown && !document.hidden) load(); });
  // another document came to the front: no refreshes until this one is shown again (open())
  document.addEventListener("mace-doc-switch", (e) => {
    if (cur && e.detail && e.detail.to !== cur) { shown = false; clearTimeout(timer); }
  });

  return {
    open(d) {
      cur = d; shown = true;
      renderList(); renderDetail(); renderStrip();
      load(); schedule();
    },
    hide() { shown = false; clearTimeout(timer); },
    close() { shown = false; clearTimeout(timer); cur = null; },
    /** workflow.changed / jobs.finished from the event stream */
    changed() { if (shown && cur) load(); },
    state: () => ({ list, status, key: cur && cur.wfKey, node: cur && cur.wfNode, busy }),
  };
}
