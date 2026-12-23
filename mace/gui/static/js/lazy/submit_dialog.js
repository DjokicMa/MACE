/* Submit… and Run on This Node… (PLAN_submit T9): a modal that shows the
 * exact command, the resources read from the job scripts, every file it
 * will write and what the jobs write, the conflicts, the site settings and
 * every warning. It runs nothing until Submit is clicked: Cancel has the
 * focus, Enter never submits, and the server refuses a run without a fresh
 * preview. Loaded on first use. */
import { loadCss } from "./lazy_util.js";
import * as profile from "../profile.js";

const DEBOUNCE_MS = 400;
// the second box on Submit (mace submit --track) and the reasons of the grayed boxes
const MANAGED_TIP = "The queue manager writes the job script and resubmits a failed job. Scratch choices are not available with it.";
const WORKFLOW_QUEUED = "A workflow runs its steps through the queue manager.";
const MANAGED_RECORDS = "The queue manager records every job it submits.";

/* The last options per route (slurm, local), in the GUI profile (memory.submitLast,
 * gui.json): they follow you to a new port or browser. Never site values. */
function lastOptions() {
  const v = profile.memory("submitLast", null);
  return v && typeof v === "object" ? v : {};
}
// a route's remembered options without `track`, the one box before Record and the queue manager's resubmission had
// their own: read no more and never written again (a cleared old box would drop the record; a ticked one is not
// the queue manager's resubmission) and without Regenerate job scripts, an answer about one folder's scripts
function recalled(o) {
  if (!o || typeof o !== "object") return {};
  const { track: _old, overwrite_sh: _here, ...rest } = o;
  return rest;
}
function rememberOptions(H, where, options) {
  if (H.settings.get("submit.rememberLast") === false) return;
  const last = Object.fromEntries(Object.entries(lastOptions()).map(([k, v]) => [k, recalled(v)]));
  profile.remember("submitLast", { ...last, [where]: recalled(options) });
}
const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
const base = (p) => String(p || "").split("/").pop();
// the runtime estimate (1.1.6): `mace cluster estimate DECK` for the first few decks; advisory only
const EST_MAX = 3;
const dur = (s) => { s = Math.round(Number(s) || 0); const h = Math.floor(s / 3600), m = Math.round((s % 3600) / 60);
  return h ? `${h} h${m ? ` ${m} min` : ""}` : `${Math.max(1, m)} min`; };

// a run's seconds as the notice says them: "6.7 s" under a minute, else "2 min", "1 h 5 min"
const secs = (s) => (Number(s) < 60 ? `${(Math.round(Number(s) * 10) / 10).toFixed(1)} s` : dur(s));

/* Run on This Node has ended: one Problems entry per run (the server's runs: input, output_rel, state, seconds,
 * error_text) with its Open Output button, and one notice with Open Output and Reveal in Explorer. Without runs
 * (nothing ran), the run's status and Open Tasks. */
function localRunDone(H, r, unit) {
  const S = H.shell();
  // the run wrote these files after the Explorer last listed the folder: list it again first
  const fresh = async () => { if (S.refreshFiles) await S.refreshFiles(); };
  const open = (rel) => ({ label: "Open Output", run: async () => { await fresh(); S.openPath(rel); } });
  const reveal = (rel) => ({ label: "Reveal in Explorer", run: async () => { await fresh(); S.reveal(rel); } });
  const runs = Array.isArray(r.runs) ? r.runs : [];
  const said = (x) => (x.state === "completed" ? `${x.input} finished${x.seconds != null ? ` in ${secs(x.seconds)}` : ""}`
    : `${x.input} failed: ${x.error_text}`);
  for (const x of runs) {
    S.problem({ severity: x.state === "completed" ? "info" : "error", source: "Run on This Node", message: said(x),
      action: x.output_rel ? open(x.output_rel) : null });
  }
  const failed = runs.filter((x) => x.state !== "completed");
  const first = failed[0] || runs.find((x) => x.output_rel) || runs[0];
  if (!first) {
    H.toast(`mace run ended with status ${r.code}`, r.code ? "error" : "success", { label: "Open Tasks", run: () => S.showBottom("tasks") });
    return;
  }
  const names = failed.slice(0, 3).map((x) => x.input).join(", ") + (failed.length > 3 ? ", …" : "");
  const msg = runs.length === 1 ? said(first) : failed.length ? `${failed.length} of ${plural(runs.length, unit)} failed (${names})`
    : `${plural(runs.length, unit)} finished`;
  const target = failed[0] || runs.find((x) => x.output_rel);
  const action = target && target.output_rel ? { ...open(target.output_rel), extra: reveal(target.output_rel) }
    : { label: "Open Tasks", run: () => S.showBottom("tasks") };
  H.toast(msg, failed.length || r.code ? "error" : "success", action);
}

/** {targets: [rel], where: "slurm"|"local"} -> resolves when the dialog closes: {job_ids, where} after a submit to
 * SLURM, null when nothing was submitted (cancel, close, a refused or failed submit, Run on This Node). */
export async function open(H, { targets, where = "slurm", note = "", preset = null } = {}) {
  await loadCss(import.meta.url, "../../css/dialogs.css");
  await loadCss(import.meta.url, "../../css/submit.css");
  H.overlayOpening();
  const opener = document.activeElement;
  let done = null;
  let caps = {};
  try { caps = await H.api("submit/capabilities"); } catch (e) { caps = { error: e.message }; }
  const remembered = lastOptions();
  // the queue `mace submit` uses here (the server's scheduler.for_site): SLURM, or MACE's local queue without it
  const queue = caps.scheduler || { choice: "SLURM (sbatch)", title: "Submit to SLURM", can_submit: !!caps.sbatch,
    reason: caps.sbatch ? "" : "No SLURM on this machine" };
  // SLURM's own rows (the account, node exclusion, the sbatch --test-only check) only when the jobs go to SLURM
  const onSlurm = () => (queue.name || "slurm") === "slurm";
  const state = {
    // the route it opens on is today's (Run on This Node without SLURM's tools); the queue is offered beside it
    where: where === "local" || !caps.sbatch ? (caps.sbatch ? where : "local") : "slurm",
    // record: Record in materials.db (cleared: --no-track); managed: the queue manager's resubmission (--track)
    opts: { slurm: { array: false, max_running: "", record: true, managed: false, progress: "", walltime: "",
      exclude: { kind: "none", value: "" }, overwrite_sh: false, scratch: "", no_scratch: false, ...recalled(remembered.slurm) },
    local: { cores: "", timeout: "", record: true, scratch: "", no_scratch: false, ...recalled(remembered.local) } },
    mixed: null, preview: null, previewing: false, stale: true, error: "", running: false, ticks: {}, seq: 0,
  };
  if (preset) Object.assign(state.opts.slurm, preset);
  // arrays only for a folder (the server says so too); never from one file
  const isFolder = targets.length === 1 && !/\.(d12|d3)$/i.test(targets[0]);
  if (!isFolder) state.opts.slurm.array = false;
  let timer = 0;
  const d = document.createElement("dialog");
  d.id = "submit-dialog";
  d.className = "dlg submit-dlg";
  d.setAttribute("aria-labelledby", "submit-title");
  document.getElementById("submit-dialog")?.remove();
  document.body.appendChild(d);
  const title = () => (state.where === "local" ? "Run on This Node" : queue.title);
  // a CRYSTAL deck, or another code's input (the preview names the code; before it, a file that is no deck)
  const unit = () => (state.preview && state.preview.unit)
    || (targets.some((t) => /\.[^/.]+$/.test(t) && !/\.(d12|d3)$/i.test(t)) ? "input" : "deck");
  const scratchDefault = () => (state.preview && state.preview.scratch_default !== undefined ? state.preview.scratch_default
    : unit() === "deck" ? "$SCRATCH/crys23" : "");
  d.innerHTML = `<div class="dlg-head"><h2 id="submit-title"></h2><button type="button" class="icon-btn sm" data-close aria-label="Close">${H.icon("x")}</button></div>
    <div class="dlg-body"></div>
    <div class="dlg-foot"><span class="submit-note">Nothing is submitted until you click Submit.</span>
      <button type="button" class="tb-btn-text" data-act="cancel">Cancel</button>
      <button type="button" class="tb-btn-text primary" data-act="submit" disabled>Submit</button></div>`;
  const body = d.querySelector(".dlg-body");
  const btn = d.querySelector('[data-act="submit"]');

  // --no-scratch: why it does not apply here, in the server's words (the preview's no_scratch_why; CRYSTAL decks,
  // QE and LAMMPS inputs take it), and the warning shown beside the ticked box (the preview's no_scratch_warning,
  // mace run's and mace submit's words; before the first preview the same text)
  const noScratchWhy = () => {
    const p = state.preview;
    return p && typeof p.no_scratch_why === "string" ? p.no_scratch_why : "";
  };
  const noScratchWarning = () => (state.preview && state.preview.no_scratch_warning)
    || "The run's files go into the input's folder and can fill that drive quickly.";
  // "Then run the rest of a workflow": CRYSTAL's chains, for decks only (the preview's templates; before it, the files)
  const workflowRow = () => (state.preview ? (state.preview.templates || []).length > 0 : unit() === "deck");
  const workflowOn = (o) => !!o.progress && workflowRow();
  // the queue manager writes the job script (its resubmission, or a workflow): the scratch choices are not applied
  const queued = (o) => state.where === "slurm" && (!!o.managed || workflowOn(o));
  const noScratchOn = (o) => !!o.no_scratch && !noScratchWhy() && !queued(o);
  function optionsFor(w) {
    const o = state.opts[w];
    const scratch = noScratchOn(o) || queued(o) ? undefined : o.scratch || undefined, no_scratch = noScratchOn(o) || undefined;
    if (w === "local") return { cores: o.cores === "" ? undefined : Number(o.cores), timeout: o.timeout || undefined,
      record: o.record !== false, scratch, no_scratch };
    const out = { array: !!o.array, record: o.record !== false || queued(o), managed: !!o.managed,
      walltime: (answers("walltime") && o.walltime) || undefined, overwrite_sh: !!o.overwrite_sh,
      exclude: onSlurm() && o.exclude && o.exclude.kind !== "none" ? o.exclude : { kind: "none" }, scratch, no_scratch };
    if (o.array && o.max_running !== "" && o.max_running !== null) out.max_running = Number(o.max_running);
    if (o.progress && workflowRow()) out.progress = o.progress;
    return out;
  }
  // above 20 decks a preview is explicit (Update preview): it copies and runs a lot
  const many = () => ((state.preview && state.preview.n_decks) || targets.length) > (caps.auto_preview_max || 20);
  function needs() {
    const p = state.preview;
    if (!p) return [];
    return Object.entries(p.needs || {}).filter(([, v]) => v).map(([k]) => k);
  }
  const scriptsHeld = () => state.where === "slurm" && !state.opts.slurm.overwrite_sh && (state.preview || {}).scripts_refused;
  function canSubmit() {
    if (!state.preview || state.stale || state.previewing || state.running) return false;
    if (state.preview.code || scriptsHeld()) return false;
    if (state.where === "slurm" && (caps.network || !queue.can_submit)) return false;
    return needs().every((k) => state.ticks[k]);
  }
  /** Why the run or submit button is grayed for a reason other than the queue's, in one sentence. */
  function footWhy() {
    if (state.running) return "Running now.";
    if (state.previewing || !state.preview || state.stale) return "Wait for the preview of what runs.";
    if (scriptsHeld()) return "Write new job scripts, or allow this folder first.";
    if (state.preview.code) return "The CLI refused these inputs: its reason is above.";
    if (state.where === "slurm" && caps.network) return "Submitting is turned off while MACE GUI is open to the network.";
    if (!needs().every((k) => state.ticks[k])) return "Tick the boxes above first.";
    return "";
  }
  function nJobs() {
    const p = state.preview;
    if (!p) return 0;
    return state.where === "local" ? (p.decks || []).length : (p.n_jobs || 0);
  }
  function renderFoot() {
    btn.disabled = !canSubmit();
    // the queue cannot take jobs here: the button says why, in the server's sentence (the radio's reason); grayed for
    // another reason, it says that one (its tooltip and the hidden line its aria-describedby names: FR-A-8)
    const why = state.where === "slurm" && !queue.can_submit ? queue.reason || "" : "";
    const other = btn.disabled && !why ? footWhy() : "";
    let line = d.querySelector("#sub-btn-why");
    if (!line) { line = document.createElement("span"); line.id = "sub-btn-why"; line.hidden = true; btn.after(line); }
    line.textContent = other;
    if (why) { btn.title = why; btn.setAttribute("aria-describedby", "sub-queue-why"); }
    else if (other) { btn.title = other; btn.setAttribute("aria-describedby", "sub-btn-why"); }
    else { btn.removeAttribute("title"); btn.removeAttribute("aria-describedby"); }
    // a submission cannot be stopped halfway: the dialog stays until it is done
    const locked = state.running && state.where === "slurm";
    d.querySelectorAll('[data-act="cancel"], [data-close]').forEach((x) => { x.disabled = locked; });
    const n = nJobs();
    const label = state.where === "local" ? `Run ${plural(n || targets.length, unit())}` : `Submit ${plural(n || 0, "job")}`;
    btn.textContent = state.running ? "Submitting…" : label;
    // the note names the button by its own label
    d.querySelector(".submit-note").textContent = state.where === "local" ? `Nothing runs until you click ${label}.`
      : `Nothing is submitted until you click ${label}.`;
  }

  // several SLURM accounts and none chosen (brief section 9: describe()'s account.choice): the Site line offers them,
  // the proposal preselected, in the words of mace submit's question; Submit saves the choice (site/edit), Cancel nothing
  const acctAsk = (s) => (onSlurm() && s && s.account && s.account.choice && s.account.choice.ask ? s.account.choice : null);
  const rootGen = () => { const i = typeof H.info === "function" ? H.info() : null; return i && i.root_gen !== undefined ? i.root_gen : window.__maceRootGen; };
  function acctChooser(ch) {
    const sel = state.acctChoice === undefined ? ch.proposal : state.acctChoice;
    const opts = ch.accounts.map((a) => { const tags = [a.default && "your SLURM default", a.open && "open"].filter(Boolean);
      return `<option value="${H.esc(a.name)}"${a.name === sel ? " selected" : ""}>${H.esc(a.name)}${tags.length ? ` (${H.esc(tags.join(", "))})` : ""}</option>`; }).join("");
    return `<div class="sub-line" data-part="account-choice"><label for="sub-acct">You have more than one SLURM account here. Which should your job scripts name?</label>
      <select id="sub-acct" class="field sm" data-acct="1">${opts}<option value=""${sel === "" ? " selected" : ""}>${H.esc(ch.none)}</option></select></div>`;
  }
  function siteRow(p) {
    const s = (p && p.site) || caps.site;
    if (!s || state.where !== "slurm") return "";
    const acct = s.account || {}, cr = s.crystal || {};
    const chk = s.account_check || {};
    const acctWord = chk.status === "member" ? "one of your accounts" : chk.status === "not_member" ? "not one of your accounts"
      : chk.status === "default" ? `no -A line: SLURM charges your default account${chk.default ? ` (${chk.default})` : ""}`
      : chk.status === "unreadable" ? "no account line (SLURM's default account); set yours with MACE_SLURM_ACCOUNT or site.toml"
      : "account not checked";
    const crWord = { default: "built-in, loads here", "site.toml": "site.toml, loads here", unchecked: "not checked: no module system here",
      discovered: "discovered here", "not found here": "not found here" }[cr.source] || cr.source || "";
    // the queue's own facts: SLURM's account, PBS's account line (mace site's words), or MACE's local queue's core
    // limit (the line mace submit prints)
    const n = Number(queue.cores) || 1;
    const ask = acctAsk(s);
    // SLURM's account: one clause and Change… (the membership word and the reason are its tooltip)
    const tip = acctWord.charAt(0).toUpperCase() + acctWord.slice(1);
    const head = onSlurm() ? `Account: <b>${acct.value ? H.esc(acct.value) : "SLURM's default"}</b>
      <span class="muted">(${H.esc(acct.value ? acct.source : "none set")})</span> · <button type="button" class="linklike"
      data-act="account-change" title="${H.esc(tip)}">Change…</button>`
      : queue.name === "pbs" ? (acct.line ? `Account <b>${H.esc(acct.value)}</b>
      <span class="muted">(${H.esc(acct.source)}, ${H.esc(acct.line)})</span>`
      : `Account <b>none</b> <span class="muted">(no account line: the PBS site's default)</span>`)
      : queue.name === "none" ? (queue.site_note ? `<span data-part="site-note" title="${H.esc(queue.cores_source || "")}">${H.esc(queue.site_note)}</span>`
      : `MACE's local queue on this machine, at most ${n} core${n === 1 ? "" : "s"} at once
      <span class="muted">(${H.esc(queue.cores_source || "")})</span>`) : "";
    // the modules the job loads: CRYSTAL's for a deck, the code's own for another code's input ([modules] <code>)
    const deck = unit() === "deck", cm = p && p.code_modules;
    const mods = deck ? `${H.esc((cr.modules || []).join(" then "))} <span class="muted">(${H.esc(crWord)})</span>`
      : !cm ? "" : cm.error ? `<span class="bad">${H.esc(cm.error)}</span>`
      : `${H.esc((cm.modules || []).join(" then ") || "no module")} <span class="muted">(${H.esc(cm.source)})</span>`;
    let html = `<div class="sub-row"><span class="sub-k">Site</span><div class="sub-v" data-part="site">${[head, mods].filter(Boolean).join(" · ")}
      <button type="button" class="icon-btn sm" data-act="site-help" aria-label="About site settings" aria-expanded="false">${H.icon("circle-help")}</button>
      <div class="sub-pop" hidden>MACE writes these into every job script it generates. Change them in
        <code>${H.esc((s.config && s.config.path) || "~/.config/mace/site.toml")}</code> (create it with <code>mace site --init</code>
        <button type="button" class="tb-btn-text sm" data-copy="mace site --init">Copy</button>). A job script that already exists is reused as it is unless you tick Regenerate job scripts.</div>`;
    // what the dialog leaves out for this queue, said once (when the line above is not already that sentence)
    if (queue.site_note && !head.includes('data-part="site-note"')) html += `<p class="sub-line muted" data-part="site-note">${H.esc(queue.site_note)}</p>`;
    if (ask) {
      html += acctChooser(ask) + `<p class="sub-line muted" data-part="account-remember">Remember for this cluster: Submit saves your choice in
        <code>${H.esc(ask.path || "~/.config/mace/site.toml")}</code> (<code>mace site set slurm.account</code>); Cancel saves nothing.</p>`;
    }
    if (onSlurm() && chk.status === "not_member") {
      html += `<p class="sub-line bad" data-part="account-warning">${H.esc(acct.value)} is not one of your SLURM accounts (yours: ${H.esc((chk.accounts || []).join(", "))}).
        Set [slurm] account in ${H.esc((s.config && s.config.path) || "~/.config/mace/site.toml")} or MACE_SLURM_ACCOUNT, then preview again.</p>`;
    }
    const py = s.python || {};
    if (py.executable) html += `<p class="sub-line muted" data-part="python-note">The built-in Python modules do not load here; the completion step runs ${H.esc(py.executable)}.</p>`;
    if (!onSlurm() && queue.cores_note) html += `<p class="sub-line muted" data-part="cores-note">${H.esc(queue.cores_note)}</p>`;
    if (deck && cr.source === "discovered" && cr.note) html += `<p class="sub-line warn">${H.esc(cr.note)}</p>`;
    else if (deck && cr.source === "not found here" && cr.note) html += `<p class="sub-line muted">${H.esc(cr.note)}</p>`;
    html += siteDetails(s);
    return html + "</div></div>";
  }

  // The resolved site values (mace site --json, describe()): one compact
  // line each, with the source word, and the Check button (mace site check).
  // CRYSTAL's job sizes and node types (mace site's rows): only for CRYSTAL decks; another code's jobs carry their own
  // sizes, in the Resources row above
  const DECK_ONLY = ["resources", "walltime", "by-type", "node-types"];
  // and the rows the queue can answer (the server's site_rows; a row it does not classify stays)
  const answers = (key) => !Array.isArray(queue.site_rows) || queue.site_rows.includes(key);
  const want = (key) => (unit() === "deck" || !DECK_ONLY.includes(key)) && answers(key);
  function siteDetails(s) {
    const sources = [];
    const src = (o) => { if (o && o.source) sources.push(o.source); return o && o.source ? ` <span class="muted">(${H.esc(o.source)})</span>` : ""; };
    const size = (v) => !v ? "" : `${v.ntasks} tasks × ${v.cpus_per_task} CPU on ${v.nodes} node${v.nodes === 1 ? "" : "s"}, `
      + (v.mem_form === "mem" ? `${v.mem} per node` : `${v.mem} per CPU`);
    const res = s.resources || {}, mpi = s.mpi || {}, scr = s.scratch || {}, ex = s.slurm_extra || {}, ci = s.crystal_install || {};
    const rows = [];
    if (res.scf && want("resources")) rows.push(["Resources", `CRYSTAL ${H.esc(size(res.scf.value))}${src(res.scf)}`
      + (res.prop ? ` · properties ${H.esc(size(res.prop.value))}${src(res.prop)}` : "")]);
    // the site's default walltime and [resources.<TYPE>] tables, only when set
    const wall = s.walltime || {};
    if (want("walltime") && ((wall.scf && wall.scf.set) || (wall.prop && wall.prop.set))) rows.push(["Walltime",
      `CRYSTAL ${H.esc(wall.scf.value)}${src(wall.scf)} · properties ${H.esc(wall.prop.value)}${src(wall.prop)}`]);
    const byType = s.resources_by_type || {};
    if (want("by-type") && Object.values(byType).some((t) => t.own)) rows.push(["By type", Object.entries(byType).map(([name, t]) =>
      `<div data-calc-type="${H.esc(name)}">${H.esc(name)}: ${H.esc(size(t.value))}, ${H.esc(t.walltime)}`
      + `${t.own ? ` <span class="muted">([resources.${H.esc(name)}])</span>` : ""}</div>`).join("")]);
    // size-aware suggestions ([resources] auto), only once someone set auto
    const auto = s.auto || null;
    if (auto) {
      const on = Object.keys(auto).filter((t) => auto[t]);
      rows.push(["Suggestions", on.length ? `on for ${H.esc(on.join(", "))} <span class="muted">(job size from each deck's size, below the values you set)</span>`
        : `off <span class="muted">([resources] auto)</span>`]);
    }
    if (mpi.launcher) rows.push(["MPI launch", `${H.esc(mpi.launcher)}${mpi.srun_mpi ? ` --mpi=${H.esc(mpi.srun_mpi)}` : ""}`
      + `${(mpi.env || []).length ? ` · ${H.esc((mpi.env || []).join(" "))}` : ""}${src(mpi)}`]);
    if (scr.order) rows.push(["Scratch", `${H.esc(scr.value || (scr.order || []).join(", then "))}${src(scr)}`]);
    const qos = ex.qos || {}, con = ex.constraint || {}, extra = ex.extra || {};
    if (ex.qos && want("qos")) rows.push(["QOS", `${H.esc(qos.value || "(none)")}${src(qos)}`]);
    if (ex.constraint && want("constraint")) rows.push(["Constraint", `${H.esc(con.value || "(none)")}${src(con)}`]);
    // [crystal] node_features: the --constraint of every CRYSTAL job script (mace site's Node types line)
    const nf = s.node_features;
    if (nf && want("node-types")) rows.push(["Node types", `${H.esc(nf.value || "not set")} <span class="muted">([crystal] node_features, CRYSTAL jobs)</span>`
      + `${nf.value ? src(nf) : ""}`]);
    if ((extra.value || []).length && want("extra")) rows.push(["Extra", `${H.esc(extra.value.join(" "))}${src(extra)}`]);
    if (ci.scf && unit() === "deck") rows.push(["Executables", `${H.esc(ci.bin_dir ? ci.bin_dir + "/" : "")}${H.esc(ci.scf)}, ${H.esc(ci.properties)}`
      + `${ci.bin_dir ? "" : ` <span class="muted">(from the CRYSTAL module)</span>`}${src(ci)}`]);
    if (!rows.length) return "";
    // each <dt>/<dd> a child of the <dl> itself (no <div> per pair: older screen-reader and axe
    // rules want the term and its value directly in the list); the <dl> is the two-column grid, folded under one
    // line that counts the rows and says where they come from when they all come from one place
    const from = new Set(sources);
    let html = `<details class="sub-site-fold" data-part="site-fold"${state.siteOpen ? " open" : ""}><summary>Site settings `
      + `(${rows.length}${from.size === 1 ? `, all ${H.esc([...from][0])}` : ""})</summary>`
      + `<dl class="sub-site" data-part="site-details">${rows.map(([k, v]) =>
      `<dt data-site="${H.esc(k.toLowerCase().replace(/ /g, "-"))}">${H.esc(k)}</dt><dd>${v}</dd>`).join("")}</dl></details>`;
    html += `<p class="sub-line"><button type="button" class="tb-btn-text sm" data-act="site-check"${state.siteCheck && state.siteCheck.running ? " disabled" : ""}>`
      + `${state.siteCheck && state.siteCheck.running ? "Checking…" : "Check"}</button>
      <span class="muted">runs <code>mace site check</code> here${onSlurm() ? " (with <code>sbatch --test-only</code>; nothing is submitted)" : ""}</span></p>`;
    html += siteCheckReport();
    return html;
  }

  function siteCheckReport() {
    const sc = state.siteCheck;
    if (!sc || sc.running) return "";
    if (sc.error) return `<p class="sub-line bad" data-part="site-check">${H.esc(sc.error)}</p>`;
    const rep = sc.report || {}, sm = rep.summary || {};
    const word = { ok: "OK", warn: "Warning", fail: "Failed", skip: "Skipped" };
    const cls = { ok: "good", warn: "warn", fail: "bad", skip: "muted" };
    return `<div class="sub-check" data-part="site-check" data-exit="${H.esc(String(rep.exit))}">
      <p class="sub-line">${H.esc(String(sm.ok || 0))} OK · ${H.esc(String(sm.warn || 0))} warnings · ${H.esc(String(sm.fail || 0))} failed</p>
      <ul>${(rep.items || []).map((i) => `<li data-status="${H.esc(i.status)}"><b class="${cls[i.status] || ""}">${H.esc(word[i.status] || i.status)}</b>
        ${H.esc(i.item)}: ${H.esc(i.detail)}${i.fix ? `<br><span class="muted">Fix: ${H.esc(i.fix)}</span>` : ""}</li>`).join("")}</ul></div>`;
  }

  async function siteCheck() {
    state.siteCheck = { running: true }; render();
    try {
      // the check of the codes this dialog submits (the preview names them); before a preview, the whole check
      const codes = state.preview && Array.isArray(state.preview.codes) ? state.preview.codes : null;
      const r = await H.shell().apiTask("submit/site-check", { kind: "both", doc: "submit-dialog", ...(codes ? { codes } : {}) });
      state.siteCheck = { report: r.report };
      // the Site row itself may have changed (a cache the check refreshed)
      try { const c = await H.api("submit/capabilities"); if (c && c.site) caps.site = c.site; } catch (_) { /* keep the row */ }
    } catch (e) {
      state.siteCheck = { error: e.message };
    }
    render();
  }

  function resourcesRow(p) {
    if (!p || state.where !== "slurm") return "";
    const rs = p.resources || [];
    if (!rs.length) return `<div class="sub-row"><span class="sub-k">Resources</span><div class="sub-v muted">—</div></div>`;
    const fmt = (r) => [r.ntasks && `${r.ntasks} cores`, r.mem_per_cpu && `${r.mem_per_cpu} per core`, r.mem && `${r.mem} memory`,
      r.walltime, r.account && `account ${r.account}`, r.partition && `partition ${r.partition}`, r.nodes && `-N ${r.nodes}`,
      r.exclude && `exclude ${r.exclude}`].filter(Boolean).join(", ");
    const lines = [];
    for (const a of p.arrays || []) lines.push(`1 array of ${plural(a.tasks, "task")}${a.throttle && a.throttle.includes("%") ? ` (at most ${a.throttle.split("%")[1]} at once)` : ""}: ${H.esc(fmt(a.request || {}))}`);
    // the size-aware suggestion of each deck, when [resources] auto sized it (site.suggest_decks)
    const why = {};
    for (const g of p.suggestions || []) {
      if (g.auto && g.suggestion) why[String(g.deck).split("/").pop().replace(/\.(d12|d3)$/, "")] = g.suggestion.reason;
    }
    for (const r of rs.filter((x) => !x.array).sort((x, y) => String(x.deck).localeCompare(String(y.deck), undefined, { numeric: true }))) {
      lines.push(`${H.esc(r.deck)}: ${H.esc(fmt(r))}${r.reused_script ? ' <span class="chip" data-part="reused">reused script</span>' : ""}`
        + (why[r.deck] && !r.reused_script ? `<div class="muted" data-part="suggestion">Sized by [resources] auto: ${H.esc(why[r.deck])}</div>` : ""));
    }
    if ((p.arrays || []).length && Object.keys(why).length) {
      lines.push(`<div class="muted" data-part="suggestion">Sized by [resources] auto: ${Object.entries(why).slice(0, 3)
        .map(([d, w]) => `${H.esc(d)}: ${H.esc(w)}`).join("; ")}${Object.keys(why).length > 3 ? "; …" : ""}</div>`);
    }
    return `<div class="sub-row"><span class="sub-k">Resources</span><div class="sub-v" data-part="resources">${lines.map((l) => `<div>${l}</div>`).join("")}</div></div>`;
  }

  function listRow(label, items, part, empty = "—") {
    const shown = items.slice(0, 12);
    return `<div class="sub-row"><span class="sub-k">${label}</span><div class="sub-v mono small" data-part="${part}">${shown.length
      ? shown.map((x) => H.esc(x)).join("<br>") + (items.length > shown.length ? `<br><span class="muted">… and ${items.length - shown.length} more</span>` : "")
      : `<span class="muted">${empty}</span>`}</div></div>`;
  }

  function conflictsRow(p) {
    if (!p || state.where !== "slurm") return "";
    const c = p.conflicts || {}, parts = [];
    for (const f of c.finished || []) parts.push(`<p class="sub-line warn">${H.esc(base(f.out_rel))} exists (${H.esc(f.bucket)}) and would be overwritten</p>`);
    for (const f of c.wavefunction || []) parts.push(`<p class="sub-line warn">${H.esc(base(f.rel))} exists and would be replaced</p>`);
    const nOver = new Set([...(c.finished || []).map((f) => f.deck), ...(c.wavefunction || []).map((f) => base(f.rel).replace(/\.f9$/, ""))]).size;
    if ((c.finished || []).length || (c.wavefunction || []).length) {
      parts.push(`<label class="tog"><input type="checkbox" data-tick="overwrite"${state.ticks.overwrite ? " checked" : ""}><span>Overwrite finished results for ${plural(nOver, unit())}</span></label>`);
    }
    for (const q of c.queued || []) parts.push(`<p class="sub-line warn">${H.esc(q.deck)} is already queued (${H.esc(q.job_id || q.calc_id || "")})</p>`);
    if ((c.queued || []).length) {
      parts.push(`<label class="tog"><input type="checkbox" data-tick="duplicate"${state.ticks.duplicate ? " checked" : ""}><span>Submit again although ${plural(new Set(c.queued.map((q) => q.deck)).size, "deck is", "decks are")} already queued</span></label>`);
    }
    if ((p.needs || {}).account) {
      parts.push(`<label class="tog"><input type="checkbox" data-tick="account"${state.ticks.account ? " checked" : ""}><span>Submit with account ${H.esc(((p.site || caps.site || {}).account || {}).value || "")} anyway</span></label>`);
    }
    if (!parts.length) return "";
    return `<div class="sub-row"><span class="sub-k">Conflicts</span><div class="sub-v" data-part="conflicts">${parts.join("")}</div></div>`;
  }

  // --scratch DIR of mace run and mace submit: empty keeps the job script's own scratch list
  // (grayed and not applied while the queue manager writes the job script; the values come back when it does not)
  const scratchField = (o) => `<label class="f inline sub-scratch" title="Put this directory (or .mace_scratch, the deck folder's) first in the job script's scratch list; after a normal end the per-deck directory MACE made there is removed, never the directory itself. Not with the queue manager's resubmission or a workflow on SLURM, nor with No scratch folder.">Scratch directory <input class="field" data-o="scratch" value="${queued(o) ? "" : H.esc(o.scratch || "")}" placeholder="${H.esc(scratchDefault() ? `${scratchDefault()} (default)` : "the job script's default")}" spellcheck="false" aria-label="Scratch directory"${noScratchOn(o) || queued(o) ? " disabled" : ""}></label>
    ${noScratchField(o)}`;
  // --no-scratch of mace run and mace submit: grayed, with the reason, for an input whose job script cannot take
  // it; ticked, the warning beside it
  const noScratchField = (o) => {
    const why = noScratchWhy();
    return `<label class="tog" title="${H.esc(why || "Run in the input's folder, not a scratch folder (--no-scratch; CRYSTAL and Quantum ESPRESSO: in its crys23/ or qe/ subfolder). Not with a Scratch directory, the queue manager's resubmission or a workflow on SLURM.")}"><input type="checkbox" data-o="no_scratch"${noScratchOn(o) ? " checked" : ""}${why || queued(o) ? " disabled" : ""}><span>No scratch folder</span></label>`
      + (why ? `<span class="muted" data-part="no-scratch-why">${H.esc(why)}</span>`
        : noScratchOn(o) ? `<span class="sub-line warn" data-part="no-scratch-warning">${H.esc(noScratchWarning())}</span>` : "");
  };
  // Record in materials.db (mace run's and mace submit's default; cleared: --no-track); ticked and grayed while the
  // queue manager writes the job scripts, which records every job
  const recordBox = (o, held) => `<label class="tog"${held ? ` title="${H.esc(MANAGED_RECORDS)}"` : ""}><input type="checkbox" data-o="record"${o.record !== false || held ? " checked" : ""}${held ? ` disabled aria-describedby="sub-record-why"` : ""}><span>Record in materials.db</span></label>${held ? `<span class="sr-only" id="sub-record-why">${H.esc(MANAGED_RECORDS)}</span>` : ""}`;
  function optionsHtml() {
    if (state.where === "local") {
      const o = state.opts.local;
      return `<div class="sub-row"><span class="sub-k">Options</span><div class="sub-v sub-opts">
        <label class="f inline">Cores <input class="field num" type="number" min="1" step="1" data-o="cores" value="${H.esc(o.cores)}" placeholder="default" aria-label="Cores"></label>
        <label class="f inline">Timeout per ${unit()} <input class="field" data-o="timeout" value="${H.esc(o.timeout)}" placeholder="30m" aria-label="Timeout per ${unit()}" spellcheck="false"></label>
        ${recordBox(o, false)}
        ${scratchField(o)}
        <p class="sub-line muted">The run stops if MACE GUI stops or your connection to this node closes.</p></div></div>`;
    }
    const o = state.opts.slurm, p = state.preview;
    const tpl = (p && p.templates) || [];
    const groups = caps.exclude_groups || [];      // the named exclusions the CLI takes on this cluster (the server lists them)
    return `<div class="sub-row"><span class="sub-k">Options</span><div class="sub-v sub-opts">
      <label class="tog"${isFolder ? "" : ' title="Job arrays submit a whole folder. Use Batch Setup to collect these decks in their own folder."'}><input type="checkbox" data-o="array"${o.array ? " checked" : ""}${isFolder ? "" : " disabled"}><span>Submit as job arrays</span></label>
      <label class="f inline">Max running at once <input class="field num" type="number" min="1" step="1" data-o="max_running" value="${H.esc(o.max_running)}"${o.array ? "" : " disabled"} aria-label="Max running at once"></label>
      ${recordBox(o, queued(o))}
      <label class="tog" title="${H.esc(workflowOn(o) ? WORKFLOW_QUEUED : MANAGED_TIP)}"><input type="checkbox" data-o="managed"${o.managed || workflowOn(o) ? " checked" : ""}${workflowOn(o) ? " disabled" : ""} aria-describedby="sub-managed-why"><span>Let the queue manager resubmit failed jobs</span></label>
      <span class="sr-only" id="sub-managed-why">${H.esc(workflowOn(o) ? WORKFLOW_QUEUED : MANAGED_TIP)}</span>
      ${workflowRow() ? `<label class="f inline">Then run the rest of a workflow <select class="field" data-o="progress" aria-label="Workflow">
        <option value="">(no)</option>${tpl.map((t) => `<option value="${H.esc(t.name)}"${t.ok ? "" : " disabled"}${o.progress === t.name ? " selected" : ""}>${H.esc(t.name)}${t.ok ? ` (${H.esc(t.sequence.join(" → "))})` : ` — ${H.esc(t.why)}`}</option>`).join("")}</select></label>` : ""}
      ${answers("walltime") ? `<label class="f inline">Walltime <input class="field" data-o="walltime" value="${H.esc(o.walltime)}" placeholder="the job script's default" spellcheck="false" aria-label="Walltime"></label>` : ""}
      ${scratchField(o)}
      ${onSlurm() ? `<fieldset class="sub-ex"><legend>Exclude</legend><div class="sub-ex-opts">
        <label class="tog"><input type="radio" name="sub-ex" value="none"${o.exclude.kind === "none" ? " checked" : ""}><span>none</span></label>
        <label class="tog"><input type="radio" name="sub-ex" value="nodes"${o.exclude.kind === "nodes" ? " checked" : ""}><span>these nodes</span></label>
        <label class="tog"><input type="radio" name="sub-ex" value="type"${o.exclude.kind === "type" ? " checked" : ""}><span>a node type</span></label>
        ${groups.map((g) => `<label class="tog"><input type="radio" name="sub-ex" value="${H.esc(g.kind)}"${o.exclude.kind === g.kind ? " checked" : ""}><span>${H.esc(g.label)}</span></label>`).join("")}</div>
        <input class="field" data-o="exclude-value" value="${H.esc(o.exclude.value || "")}"${["none", ...groups.map((g) => g.kind)].includes(o.exclude.kind) ? " disabled" : ""} aria-label="Exclude" spellcheck="false"></fieldset>` : ""}
      ${p && (p.existing_scripts || []).length ? `<label class="tog"><input type="checkbox" data-o="overwrite_sh"${o.overwrite_sh ? " checked" : ""}><span>Regenerate job scripts (--overwrite-sh)</span></label>` : ""}
      ${p ? (p.foreign_scripts || []).map((f) => `<p class="sub-line warn" data-part="foreign-script">${H.esc(base(f.script))} was written for ${H.esc(f.written_for)}
        (it has ${H.esc(f.has)} lines and no ${H.esc(f.lacks)} line). Regenerate job scripts to submit it here.</p>`).join("") : ""}
      </div></div>`;
  }

  function render() {
    d.querySelector("#submit-title").textContent = title();
    const p = state.preview;
    const decks = (p && p.decks) || targets;
    let html = "";
    if (caps.network && state.where === "slurm") html += `<p class="sub-line bad">Submitting is turned off while MACE GUI is open to the network</p>`;
    if (caps.in_slurm_job && state.where === "slurm") html += `<p class="sub-line muted">MACE GUI runs inside job ${H.esc(caps.slurm_job_id)}; the jobs you submit do not inherit its SLURM settings.</p>`;
    if (note) html += `<p class="sub-line muted">${H.esc(note)}</p>`;
    // job scripts beside the inputs that the user's MACE did not write: in a folder the user has not allowed they do
    // not go out; elsewhere they go out as they are, said once per folder and content
    const stay = state.where === "slurm" && !state.opts.slurm.overwrite_sh && p;
    const held = scriptsHeld(), came = stay && !held && p.scripts_came, one = (held || came) === 1;
    const regen = `<button type="button" class="tb-btn-text sm" data-act="regenerate">Regenerate job scripts</button>`;
    if (held) html += `<p class="sub-line bad" data-part="scripts-refused">MACE does not submit ${plural(held, "job script")} already in this folder: your MACE did not write ${one ? "it" : "them"}, and you have not allowed this folder. Write ${one ? "a new one" : "new ones"}, or allow the folder in a terminal: <code class="mono">${H.esc(p.scripts_allow)}</code>
      ${regen}</p>`;
    if (came) html += `<p class="sub-line warn" data-part="scripts-came">Your MACE did not write ${plural(came, "job script")} already in this folder: submitted as ${one ? "it is" : "they are"}.
      ${regen}</p>`;
    html += `<div class="sub-row"><span class="sub-k">Inputs (${decks.length})</span><div class="sub-v mono small" data-part="decks">${decks.slice(0, 8).map((x) => H.esc(base(x))).join("  ")}${decks.length > 8 ? ` <span class="muted">… and ${decks.length - 8} more</span>` : ""}</div></div>`;
    html += `<div class="sub-row"><span class="sub-k">Run on</span><div class="sub-v" role="radiogroup" aria-label="Run on">
      <label class="tog"${queue.can_submit ? "" : ` title="${H.esc(queue.reason || "No SLURM on this machine")}"`}><input type="radio" name="sub-where" value="slurm"${state.where === "slurm" ? " checked" : ""}${queue.can_submit ? "" : ` disabled title="${H.esc(queue.reason || "No SLURM on this machine")}" aria-describedby="sub-queue-why"`}><span>${H.esc(queue.choice)}</span></label>
      <label class="tog"><input type="radio" name="sub-where" value="local"${state.where === "local" ? " checked" : ""}><span>This node (mace run)</span></label>
      ${queue.can_submit ? "" : `<span class="muted small" id="sub-queue-why" data-part="queue-why">${H.esc(queue.reason || "No SLURM on this machine")}</span>`}</div></div>`;
    if (state.mixed !== null || (p && p.mixed)) {
      html += `<div class="sub-row"><span class="sub-k">Decks to submit</span><div class="sub-v"><select class="field" data-o="mixed" aria-label="Decks to submit">
        <option value="">choose…</option><option value="1"${state.mixed === "1" ? " selected" : ""}>1 - D12 decks only</option>
        <option value="2"${state.mixed === "2" ? " selected" : ""}>2 - D3 decks only</option><option value="3"${state.mixed === "3" ? " selected" : ""}>3 - D12 and D3 decks</option></select></div></div>`;
    }
    html += optionsHtml();
    html += resourcesRow(p);
    html += siteRow(p);
    if (p) {
      html += `<div class="sub-row"><span class="sub-k">Command</span><div class="sub-v"><code class="mono" data-part="command">${H.esc(p.command || "")}</code>
        <button type="button" class="tb-btn-text sm" data-copy-cmd="1">Copy</button></div></div>`;
      if (state.where === "slurm") {
        html += listRow("Will write", p.writes || [], "writes", "nothing new");
        html += listRow("The jobs write", p.job_writes || [], "job-writes");
      } else {
        html += listRow("The run writes", p.run_writes || [], "run-writes");
        if (p.refused) html += `<p class="sub-line bad" data-part="refused">${H.esc(p.refused)}</p>`;
      }
      html += conflictsRow(p);
      html += estimateRow();
      // a hand-edited input's line, as mace run and mace submit print it (F456-208)
      const notes = (p.notes || []);
      if (notes.length) html += `<div class="sub-row"><span class="sub-k">Notes</span><div class="sub-v" data-part="notes">${notes.map((n) => `<p class="sub-line">${H.esc(n)}</p>`).join("")}</div></div>`;
      const warns = (p.warnings || []);
      if (warns.length) html += `<div class="sub-row"><span class="sub-k">Warnings</span><div class="sub-v" data-part="warnings">${warns.map((w) => `<p class="sub-line warn">${H.esc(w)}</p>`).join("")}</div></div>`;
      // a refusal: the command's own words are the row (no label of the dialog's); not when every input it did not
      // submit has a script written for another scheduler (the sentence under Regenerate says so)
      if (p.code && state.where === "slurm" && !p.foreign_only && !held) html += `<pre class="sub-log" data-part="log">${H.esc((p.cli_log || "").split("\n").slice(-25).join("\n"))}</pre>`;
    }
    if (state.previewing) html += `<p class="sub-line muted" data-part="previewing">Previewing…</p>`;
    // many decks: every preview is explicit; a refused Submit (409): the preview no longer holds
    if (!state.previewing && state.stale && p && (many() || state.refused)) {
      html += `<p><button type="button" class="tb-btn-text" data-act="update">Update preview</button></p>`;
    }
    if (state.error) html += `<p class="sub-line bad" role="alert" data-part="error">${H.esc(state.error)}</p>`;
    if (state.running) html += `<p class="sub-line" data-part="running">${state.where === "local" ? "Running" : "Submitting"}… <span data-part="elapsed">0</span> s.
      ${state.where === "local" ? "Cancel it in Tasks." : "Submitting cannot be stopped halfway; cancel the jobs in Jobs afterwards."}</p>`;
    const keep = document.activeElement && body.contains(document.activeElement) ? document.activeElement : null;
    const keepSel = keep && (keep.dataset.o ? `[data-o="${keep.dataset.o}"]` : keep.name ? `[name="${keep.name}"][value="${keep.value}"]` : keep.dataset.tick ? `[data-tick="${keep.dataset.tick}"]` : null);
    const caret = keep && typeof keep.selectionStart === "number" ? [keep.selectionStart, keep.selectionEnd] : null;
    body.innerHTML = html;
    if (keepSel) {
      const el = body.querySelector(keepSel);
      // the rebuilt field keeps the caret, so typing goes on where it was
      if (el) { el.focus(); if (caret) try { el.setSelectionRange(...caret); } catch (e) { /* not a text field */ } }
    }
    renderFoot();
  }
  /** Only the estimate row: an estimate arriving later must not rebuild the fields under the pointer or the caret. */
  function renderEstimate() {
    const row = body.querySelector('[data-part="estimates"]');
    if (!row) { render(); return; }
    const t = document.createElement("template");
    t.innerHTML = estimateRow();
    row.closest(".sub-row").replaceWith(t.content);
  }

  /** Runtime estimate (advisory, never blocks Submit): the CLI's words for each deck, or why it cannot say. */
  function estimateRow() {
    const e = state.estimate;
    if (!e) return "";
    // too few finished runs to estimate from: one line, the count from the estimate and the least it needs (the
    // server's), with the CLI's words and command one click away as for an estimate
    const need = Number(caps.estimate_min_runs) || 0, one = !e.loading && e.rows.length === 1 && !e.more;
    // (a known core count: without one the estimate stops before it counts, and its own line says so)
    const few = (x) => !x.wall && !x.error && need && x.cores && Number.isFinite(Number(x.n)) && Number(x.n) < need;
    const rows = e.loading ? `<p class="sub-line muted">Estimating from finished runs…</p>` : e.rows.map((x) => {
      if (x.error) return `<p class="sub-line muted" data-part="estimate-none">${H.esc(base(x.deck))}: cannot estimate (${H.esc(x.error)})</p>`;
      const w = x.wall;
      const head = w ? `${H.esc(base(x.deck))}: about ${H.esc(dur(w.median))} (${H.esc(dur(w.p10))} to ${H.esc(dur(w.p90))}, from ${H.esc(plural(x.n, "similar run"))})`
        : few(x) ? `${one ? "No estimate yet: " : `${H.esc(base(x.deck))}: no estimate yet: `}${H.esc(plural(Number(x.n), "similar run"))} found, ${need} needed.`
        : `${H.esc(base(x.deck))}: cannot estimate. ${H.esc(String(x.text || "").split("\n")[0])}`;
      return `<details class="sub-est" data-part="estimate"><summary>${head}</summary><pre class="sub-log">${H.esc(x.text || "")}</pre>
        <p class="sub-line muted small">The CLI: <code class="mono">${H.esc(x.command || "")}</code></p></details>`;
    }).join("") + (e.more ? `<p class="sub-line muted small">${H.esc(plural(e.more, "more deck"))} not estimated here.</p>` : "");
    // the advisory line only beside an estimate
    const advisory = e.loading || e.rows.some((x) => x.wall) ? `
      <p class="sub-line muted small">Advisory only: it does not change the job or stop you submitting.</p>` : "";
    return `<div class="sub-row"><span class="sub-k">Runtime estimate</span><div class="sub-v" data-part="estimates">${rows}${advisory}</div></div>`;
  }
  async function estimate(p, mySeq) {
    const decks = (p.decks || []).filter((x) => /\.d12$/i.test(x));
    if (!decks.length) { state.estimate = null; return; }
    state.estimate = { loading: true, rows: [], more: Math.max(0, decks.length - EST_MAX) };
    const rows = [];
    for (const deck of decks.slice(0, EST_MAX)) {
      const stem = base(deck).replace(/\.d12$/i, "");
      const res = (p.resources || []).find((r) => r.deck === stem || r.deck === base(deck));
      const cores = state.where === "local" ? Number(state.opts.local.cores) || undefined : (res && Number(res.ntasks)) || undefined;
      try { rows.push({ deck, ...(await H.api("cluster/estimate", { body: { deck_rel: deck, cores } })) }); }
      catch (e) { rows.push({ deck, error: e.message }); }
      if (mySeq !== state.seq) return;
    }
    state.estimate = { rows, more: Math.max(0, decks.length - EST_MAX) };
    if (d.open) renderEstimate();
  }
  async function preview() {
    clearTimeout(timer);
    const mySeq = ++state.seq;
    state.previewing = true; state.error = ""; state.refused = false; render();
    const req = { targets, where: state.where, options: optionsFor(state.where), doc: "submit-dialog" };
    if (state.mixed) req.mixed_choice = state.mixed;
    try {
      const r = await H.shell().apiTask("submit/preview", req);
      if (mySeq !== state.seq) return;
      state.preview = r; state.stale = false;
      // a tick belongs to the preview it was given for
      state.ticks = {};
      estimate(r, mySeq);
    } catch (e) {
      if (mySeq !== state.seq) return;
      if (e.data && e.data.mixed) { state.mixed = state.mixed || ""; state.error = "This folder has D12 and D3 decks: choose which to submit"; }
      else state.error = e.message;
      state.preview = state.preview && !e.data?.mixed ? state.preview : null;
      state.stale = true;
    } finally {
      if (mySeq === state.seq) { state.previewing = false; render(); }
    }
  }
  function changed() {
    state.stale = true;
    rememberOptions(H, state.where, state.opts[state.where]);
    if (many()) { render(); return; }
    renderFoot();
    clearTimeout(timer);
    timer = setTimeout(preview, DEBOUNCE_MS);
  }

  // the chooser's account saved as the user's [slurm] account (the CLI, as Settings does), then a fresh preview: its job
  // scripts name the saved account and the server's site check sees the new file. False when it cannot go on.
  async function rememberAccount(ch) {
    const value = state.acctChoice === undefined ? ch.proposal : state.acctChoice, keep = state.ticks;
    state.running = true; state.error = ""; render();
    try {
      const r = await H.api("site/edit", { body: value ? { action: "set", key: "slurm.account", value, root_gen: rootGen() }
        : { action: "no_account", root_gen: rootGen() } });
      if (!r.ok) throw new Error(r.output || `${r.command}: refused`);
      H.toast(`${r.command}: done`, "success");
    } catch (e) {
      state.running = false; state.error = e.message; render();
      return false;
    }
    state.running = false;
    try { const c = await H.api("submit/capabilities"); if (c && c.site) caps.site = c.site; } catch (_) { /* the preview brings it */ }
    await preview();
    state.ticks = Object.fromEntries(Object.entries(keep).filter(([k]) => needs().includes(k)));
    renderFoot();
    return canSubmit();
  }

  async function submit() {
    if (!canSubmit()) return;
    const ask = acctAsk((state.preview && state.preview.site) || caps.site);
    if (ask && !(await rememberAccount(ask))) return;
    state.running = true; state.error = ""; render();
    const t0 = Date.now();
    const tick = setInterval(() => { const el = body.querySelector('[data-part="elapsed"]'); if (el) el.textContent = String(Math.round((Date.now() - t0) / 1000)); }, 1000);
    const ticks = { confirm_overwrite: !!state.ticks.overwrite, confirm_duplicate: !!state.ticks.duplicate,
      confirm_account: !!state.ticks.account, confirm_limits: !!state.ticks.limits };
    try {
      const pr = H.shell().apiTask("submit/run", { preview_id: state.preview.preview_id, ...ticks });
      if (state.where === "local") {
        // a local run is a long task: the dialog closes, Tasks follows it; when it ends, one Problems entry per run
        // and one notice that opens the output
        d.close();
        const r = await pr;
        localRunDone(H, r, unit());
        document.dispatchEvent(new CustomEvent("mace-jobs-changed", { detail: { ids: [], local: true } }));
        (r.problems || []).forEach((m) => H.shell().problem({ severity: "error", source: "Run on This Node", message: m }));
        return;
      }
      const r = await pr;
      clearInterval(tick);
      state.running = false;
      if (r.code) {
        state.error = `mace submit exited with ${r.code}`;
        state.preview = { ...state.preview, cli_log: r.log, code: r.code };
        render();
        (r.problems || []).forEach((m) => H.shell().problem({ severity: "error", source: "Submit", message: m }));
        return;
      }
      d.close();
      const ids = r.job_ids || [];
      done = { job_ids: ids, where: state.where };
      H.toast(ids.length ? `Submitted ${plural(ids.length, "job")}: ${ids.slice(0, 6).join(", ")}${ids.length > 6 ? ", …" : ""}` : "Submitted",
        "success", { label: "Open Jobs", run: () => H.shell().showBottom("jobs") });
      // another GUI writer held the folder's database: the jobs went in unrecorded, in the CLI's own sentence
      const unrec = r.not_recorded || [];
      if (unrec.length) {
        H.toast(unrec[0], "warning");
        unrec.forEach((m) => H.shell().problem({ severity: "warning", source: "Submit", message: m }));
      }
      if ((r.script_drift || []).length) {
        H.toast(`The submitted job scripts differ from the preview (${r.script_drift.map((x) => base(x.script)).join(", ")}): the cluster changed in between`, "warning");
        r.script_drift.forEach((x) => H.shell().problem({ severity: "warning", source: "Submit", message: `The submitted job scripts differ from the preview: ${x.script}\n${x.diff}` }));
      }
      document.dispatchEvent(new CustomEvent("mace-jobs-changed", { detail: { ids } }));
      if (H.shell().refreshFiles) H.shell().refreshFiles();
    } catch (e) {
      clearInterval(tick);
      state.running = false;
      state.error = e.message;
      if (e.status === 409) { state.stale = true; state.refused = true; }
      if (d.open) render(); else H.toast(e.message, "error");
    }
  }

  // events
  body.addEventListener("change", (e) => {
    const t = e.target;
    if (t.name === "sub-where") { state.where = t.value; state.preview = null; state.ticks = {}; render(); preview(); return; }
    if (t.name === "sub-ex") { state.opts.slurm.exclude = { kind: t.value, value: state.opts.slurm.exclude.value || "" }; render(); changed(); return; }
    if (t.dataset.tick) { state.ticks[t.dataset.tick] = t.checked; renderFoot(); return; }
    if (t.dataset.acct) { state.acctChoice = t.value; return; }
    const k = t.dataset.o;
    if (!k) return;
    if (k === "mixed") { state.mixed = t.value || null; if (state.mixed) preview(); return; }
    const o = state.opts[state.where];
    if (k === "exclude-value") o.exclude = { ...o.exclude, value: t.value.trim() };
    else if (t.type === "checkbox") o[k] = t.checked;
    else o[k] = t.value.trim();
    if (k === "array" || k === "progress" || k === "no_scratch" || k === "managed") render();
    changed();
  });
  body.addEventListener("input", (e) => {
    const t = e.target, k = t.dataset.o;
    if (!k || t.type === "checkbox" || k === "mixed") return;
    const o = state.opts[state.where];
    if (k === "exclude-value") o.exclude = { ...o.exclude, value: t.value.trim() };
    else o[k] = t.value.trim();
    changed();
  });
  body.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.act === "update") preview();
    else if (b.dataset.act === "regenerate") { state.opts.slurm.overwrite_sh = true; render(); changed(); }
    else if (b.dataset.act === "site-check") siteCheck();
    else if (b.dataset.act === "account-change" && acctAsk((state.preview && state.preview.site) || caps.site)) {
      // several accounts: the chooser (with its Remember for this cluster line)
      const sel = body.querySelector("#sub-acct");
      if (sel) { sel.scrollIntoView({ block: "nearest" }); sel.focus(); }
    } else if (b.dataset.act === "site-help" || b.dataset.act === "account-change") {
      // one account or none: the site help (where the account is set)
      const pop = b.parentElement.querySelector(".sub-pop"), help = b.parentElement.querySelector('[data-act="site-help"]');
      pop.hidden = !pop.hidden; help.setAttribute("aria-expanded", String(!pop.hidden));
    } else if (b.dataset.copy) H.shell().copyText(b.dataset.copy, "Copied");
    else if (b.dataset.copyCmd && state.preview) H.shell().copyText(state.preview.command, "Command copied");
  });
  // the Site settings fold stays as the user left it across the dialog's redraws
  body.addEventListener("toggle", (e) => { if (e.target.dataset && e.target.dataset.part === "site-fold") state.siteOpen = e.target.open; }, true);
  d.querySelector('[data-act="cancel"]').addEventListener("click", () => d.close());
  d.querySelector("[data-close]").addEventListener("click", () => d.close());
  btn.addEventListener("click", submit);
  // Enter never submits (an explicit click or Space on the Submit button does)
  d.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !(e.target.tagName === "BUTTON" && e.target !== btn)) { e.preventDefault(); e.stopPropagation(); }
    if (e.key === "Escape" && state.running && state.where === "slurm") { e.preventDefault(); }
  });
  d.addEventListener("cancel", (e) => { if (state.running && state.where === "slurm") e.preventDefault(); });
  return new Promise((resolve) => {
    d.addEventListener("close", () => { clearTimeout(timer); state.seq++; if (opener && opener.focus && opener.isConnected) opener.focus(); resolve(done); d.remove(); }, { once: true });
    render();
    d.showModal();
    d.querySelector('[data-act="cancel"]').focus();
    preview();
  });
}
