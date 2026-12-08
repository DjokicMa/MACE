/* The Screen panel (BUILDER BK109, the DEFAULT_PANELS row "group:screen"; §15.10, BK67-BK73): every kind of
 * Build › Screen opens here, document-free:
 *  - the kind's form (setup/schema_form.js from builder/form/<kind>: the generic dialog's labels, sections and
 *    refusals, each under the field its axis names), Run as a pool task with its progress and Cancel;
 *  - a screen index (the input when it is one, else the run's result) as a table, one run at a time: rank,
 *    candidate, formula and the screening numbers with the key registry's units, under the line
 *    "Model: <label> · tier <t> · <reference>" (BK69); sortable by the three keys within the run; a run of
 *    another method is never merged into it (the server refuses an index of two methods with BK68's text);
 *  - Rank… opens Rank Screened Candidates on the shown index; Send to Workflow writes its candidates and a
 *    workflow spec with mace workflow's own defaults (funnel.to_workflow) and opens New Workflow on the CIFs;
 *  - Copy, Save as… and Close (B11 for report kinds).
 * open(H, kind, {job}) prefills the kind's input file with `job` (a served path of a job.json or an index.jsonl). */
import { panel, loadCss } from "./lazy_util.js";
import { grayWhy, render } from "../setup/schema_form.js";
import { gfmt } from "./prop_units.js";

const css = Promise.all([loadCss(import.meta.url, "../../css/dialogs.css"), loadCss(import.meta.url, "../../css/builders.css"),
  loadCss(import.meta.url, "../../css/builder_form.css"), loadCss(import.meta.url, "../../css/builder_screen.css")]);
/** The screening keys: the Properties tab's labels (mace/properties/display.py) with the key registry's units
 * (mace/utils/property_keys.py); sorted as Rank Screened Candidates ranks (lowest first, ΔV by its size). */
export const COLS = [
  { key: "mlip_energy_per_atom", head: "E<sub>MLIP</sub> per atom (eV/atom)", plain: "E_MLIP per atom (eV/atom)", by: "Energy per atom" },
  { key: "mlip_volume_change", head: "ΔV<sub>MLIP</sub> (%)", plain: "ΔV_MLIP (%)", by: "Volume change", abs: true, zero: true },
  { key: "mlip_max_force", head: "F<sub>max, MLIP</sub> (eV/Å)", plain: "F_max, MLIP (eV/Å)", by: "Largest force", zero: true },
];
/** A force or a volume change below this is numerical noise, shown as 0 (U-063). */
export const ZERO = 1e-6;
/** The fields left empty for the model tier's value, and what they show until a model is chosen (U-060). */
const TIER_KEYS = ["screen.fmax", "screen.steps"], TIER_NONE = "Default: set by the model";
const FUNNEL = "funnel.to_workflow", RANK = "screen.rank";
// BK68, verbatim (mace.builder.screen.MIXED_METHODS): an index whose lines carry more than one method shows no numbers
export const MIXED = "energies from different methods are never compared: rank one method at a time";
const NOT_KEPT = new Set(["seed", "atoms"]);
const fieldsOf = (spec) => (spec && Array.isArray(spec.fields) ? spec.fields : []);
const titleOf = (kind) => String((kind.placement && kind.placement.menu_title) || kind.title || "").replace(/…$/, "");
const dirOf = (p) => (String(p).includes("/") ? String(p).slice(0, String(p).lastIndexOf("/")) : "");
const fmtN = (n) => Number(n).toLocaleString("en-US");
const num = (v, zero = false) => (v === null || v === undefined ? "–" : zero && Math.abs(Number(v)) < ZERO ? "0" : gfmt(Number(v), 6));
const sub = (H, f) => H.esc(String(f || "")).replace(/(\d+)/g, "<sub>$1</sub>");
const plural = (n, w) => `${fmtN(n)} ${w}${n === 1 ? "" : "s"}`;
let manifest = null;

/** A served path from an answer's path: the served folder's part of an absolute path (a relative one as it is). */
function relOf(H, p) {
  const s = String(p || ""), root = String((H.root && H.root()) || "").replace(/\/+$/, "");
  return root && s.startsWith(root + "/") ? s.slice(root.length + 1) : s;
}
/** A served text file, every window of it (GET text: 256 KB at a time on line boundaries). */
async function readText(H, rel) {
  let text = "", off = 0;
  for (let k = 0; k < 4000; k++) {
    const w = await H.api(`text?path=${encodeURIComponent(rel)}&offset=${off}`);
    text += w.text || "";
    if (w.eof || !(w.end > off)) break;
    off = w.end;
  }
  return text;
}
/** A run route's answer: at once, or (202) its task's result; `st.task` holds the task while it runs. */
async function ask(H, st, route, body, onUpdate) {
  const r = await H.api(route, { body, withStatus: true });
  if (r.status !== 202 || !r.data || !r.data.task) return r.data;
  st.task = r.data.task;
  try { return await H.shell().awaitTask(r.data.task, onUpdate); } finally { st.task = null; }
}

/** Open `kind` (a manifest entry of group "screen") in this panel; opts.job prefills its input file. */
export async function open(H, kind, opts = {}) {
  if (kind.available === false) {
    H.toast(`${titleOf(kind)}: ${((kind.refusals || [])[0] || {}).reason || "Not available here"}`, "info");
    return null;
  }
  await css;
  const S = H.shell(), id = `builder-${kind.id}`, title = titleOf(kind), funnel = kind.id === FUNNEL;
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(`mace.gui.builder.${kind.id}.v1`) || "{}") || {}; } catch (e) { saved = {}; }
  const values = {};
  for (const f of fieldsOf(kind.form)) if (!NOT_KEPT.has(f.type) && Object.prototype.hasOwnProperty.call(saved, f.key)) values[f.key] = saved[f.key];
  const input = fieldsOf(kind.form).find((f) => f.type === "file");
  if (opts.job && input) values[input.key] = opts.job;
  const st = { kind, spec: kind.form, form: null, academic: false, busy: false, task: null, closed: false, view: null, text: "", n: 0 };
  const body = document.createElement("div");
  body.className = "bld-body bsc-body";
  body.innerHTML = `<div class="bld-alert" role="alert" hidden><ul class="bld-refusals" hidden></ul></div><fieldset class="bld-params"><div class="bld-form"></div></fieldset>
    <div class="bld-error" role="alert" hidden></div><div class="bld-readout bsc-note" aria-live="polite"></div>
    <section class="bsc-view" aria-live="polite" hidden></section>`;
  const foot = `<div class="bld-foot"><button type="button" class="tb-btn-text" data-act="copy" disabled>Copy</button>
    <button type="button" class="tb-btn-text" data-act="save" disabled>Save as…</button><span class="bld-spacer"></span>
    <button type="button" class="tb-btn-text" data-act="cancel" hidden>Cancel</button>
    <button type="button" class="tb-btn-text primary bld-go" data-act="run"><span class="bld-fill"></span><span class="bld-go-label"></span></button>
    <button type="button" class="tb-btn-text" data-act="close">Close</button></div>`;
  const q = (s) => body.querySelector(s), box = q(".bld-form"), refs = q(".bld-refusals"), err = q(".bld-error"), note = q(".bsc-note");
  // the server's form for these values, asked once before the panel draws (the generic dialog's order)
  try { st.spec = await loadForm(values); } catch (e) { /* the manifest's form */ }
  const old = document.getElementById(id);
  if (old) old.remove();
  const dlg = panel(H, { id, title, body, foot, wide: true, resizable: true, onClose: () => { st.closed = true; } });
  dlg.classList.add("builder-dialog", "bsc-dlg");
  dlg.dataset.builder = kind.id;
  dlg.dataset.panel = "builder_screen";
  // under the Model row, which it lists for (U-060); placed again after each drawing of the form
  const acadEl = kind.id === "screen.mlip" ? Object.assign(document.createElement("label"), { className: "bsc-acad" }) : null;
  if (acadEl) acadEl.innerHTML = '<input type="checkbox"> Show academic-license models';
  dlg.addEventListener("close", () => setTimeout(() => { if (!dlg.open) dlg.remove(); }, 0), { once: true });
  const btn = (a) => dlg.querySelector(`[data-act="${a}"]`), go = btn("run"), label = go.querySelector(".bld-go-label");
  // Copy and Save as… wait for a result, and say so while they are grayed (words rule 9; FR-D-9)
  const NO_RESULT = "Available once the run has a result.";
  grayWhy(btn("copy"), NO_RESULT);
  grayWhy(btn("save"), NO_RESULT);
  const gotResult = () => { for (const a of ["copy", "save"]) { btn(a).disabled = false; grayWhy(btn(a), ""); } };
  const runLabel = funnel ? "Send to Workflow" : "Run";
  label.textContent = runLabel;
  const setError = (m) => { err.hidden = !m; err.textContent = m || ""; };
  const rowOf = (key) => box.querySelector(`.sf-field[data-key="${CSS.escape(key)}"]`);

  /** B9: each refusal under the field its axis names (a shown row), the others above the form. */
  function refusals(list) {
    box.querySelectorAll(".bld-field-refusal").forEach((x) => x.remove());
    const top = [];
    for (const r of list || []) {
      const row = r && r.axis ? rowOf(r.axis) : null;
      if (!row || row.hidden) { top.push(r); continue; }
      const p = document.createElement("p");
      p.className = "bld-field-refusal";
      p.setAttribute("role", "alert");
      let t = String(r.reason || "");
      for (const head of [`'${r.axis}': `, `'${r.axis}' `]) if (t.startsWith(head)) t = t.slice(head.length);
      p.textContent = t ? t[0].toUpperCase() + t.slice(1) : t;
      row.appendChild(p);
    }
    refs.innerHTML = top.map((r) => `<li>${H.esc(r.reason)}</li>`).join("");
    refs.hidden = refs.parentElement.hidden = !top.length;
  }
  const failed = (e) => {
    const rs = e && e.data && e.data.refusals;
    if (rs && rs.length) { refusals(rs); setError(""); } else { refusals([]); setError(e && e.message ? e.message : String(e)); }
  };
  const vals = () => (st.form ? st.form.values() : { ...values });
  const unset = (v) => v === undefined || v === null || v === "" || (Array.isArray(v) && !v.length);
  /** The required fields still empty (Run waits for them; its tooltip names the first). */
  const pending = () => fieldsOf(st.spec).filter((f) => f.required && rowOf(f.key) && !rowOf(f.key).hidden && unset(vals()[f.key])
    && (!f.default || f.default.value === null || f.default.value === undefined));
  function gate() {
    const w = pending();
    go.disabled = st.busy || w.length > 0;
    grayWhy(go, w.length ? `${w[0].label || w[0].key} needs a value` : "");
  }
  async function loadForm(v) {
    return H.api(`builder/form/${kind.id}`, { body: { values: v, show_academic: st.academic } });
  }
  /** The model's tier values in the empty Force threshold and Steps (the manifest's tier_defaults), and Show
   * academic-license models under the Model row (U-060). */
  const modelField = fieldsOf(kind.form).find((f) => (f.choices || []).some((c) => c.tier_defaults));
  function tierLines() {
    if (acadEl) {
      const row = modelField && rowOf(modelField.key);
      if (row && acadEl.previousElementSibling !== row) row.after(acadEl);
    }
    if (!modelField) return;
    const m = vals()[modelField.key], c = (modelField.choices || []).find((x) => x.value === m);
    for (const key of TIER_KEYS) {
      const input = rowOf(key) && rowOf(key).querySelector("input"), f = fieldsOf(st.spec).find((x) => x.key === key);
      if (!input) continue;
      const v = c && c.tier_defaults ? c.tier_defaults[key] : undefined;
      input.placeholder = v === undefined ? TIER_NONE : `Default for ${c.label}: ${v}${f && f.units ? ` ${f.units}` : ""}`;
    }
  }
  function draw() {
    st.form = render(box, st.spec, values, (v, { refresh } = {}) => {
      Object.assign(values, v);
      if (refresh) { const k = ++st.n; loadForm(v).then((next) => { if (k === st.n && !st.closed) { st.spec = next; st.form.update(next); gate(); } }, failed); }
      changed();
    }, { segments: true, singleLine: true, tierKey: `builder:${kind.id}`, heading: 3 });
    box.addEventListener("input", () => changed());
    new MutationObserver(() => tierLines()).observe(box, { childList: true, subtree: true });
    gate();
  }
  let showing = "";
  /** The input field holds a screen index: shown as the "Input" table (never merged with another run). */
  function changed() {
    gate();
    tierLines();
    const v = input ? vals()[input.key] : null, rel = v && typeof v === "object" ? v.path : v;
    if (rel && /index\.jsonl$/.test(rel) && rel !== showing) { showing = rel; show(rel, "Input").catch(() => {}); }
  }
  draw();
  const first = box.querySelector("input, select, textarea");
  if (first) first.focus();
  const acad = acadEl && acadEl.querySelector("input");
  if (acad) acad.addEventListener("change", async () => {
    st.academic = acad.checked;
    try { st.spec = await loadForm(vals()); st.form.update(st.spec); } catch (e) { failed(e); }
  });

  /* ---- the table of one screen run */
  async function show(rel, heading) {
    const run = JSON.parse(await readText(H, `${dirOf(rel)}/screen.json`));
    const lines = (await readText(H, rel)).split("\n").filter(Boolean).map((x) => JSON.parse(x));
    if (st.closed) return;
    st.view = { rel, run, lines, heading, sort: "mlip_rank", dir: 1 };
    table();
  }
  function counts(run) {
    const c = run.counts || {}, rest = Object.entries(c).filter(([k]) => !["input", "survived"].includes(k));
    if (run.kind === RANK) {
      const by = COLS.find((x) => x.key === (run.params || {})["rank.by"]);
      return `${fmtN(c.survived || 0)} of ${plural(c.input || 0, "candidate")} kept${by ? ` by ${by.by.toLowerCase()}` : ""}`;
    }
    // the task's last line and the run's summary say the same (mace.builder.screen.screened_line, U-063)
    if (run.kind === "screen.mlip") return `${plural(c.screened || 0, "candidate")} screened${c.failed ? `, ${fmtN(c.failed)} failed` : ""}`;
    return `${plural(c.input || 0, "candidate")}: ${rest.map(([k, n]) => `${fmtN(n)} ${k}`).join(", ")}`;
  }
  function table() {
    const v = st.view, run = v.run, sec = q(".bsc-view");
    const fps = new Set(v.lines.map((x) => x.method_fingerprint).filter(Boolean)), mixed = fps.size > 1, m = mixed ? null : run.method;
    const rows = v.lines.slice();
    // without one method's numbers (a dedupe run, two methods) the rows keep the job's order
    const by = m ? v.sort : "i", col = COLS.find((c) => c.key === by);
    const key = (x) => { const y = x[by]; return y === null || y === undefined ? Infinity : col && col.abs ? Math.abs(y) : Number(y); };
    rows.sort((a, b) => (key(a) - key(b)) * v.dir || (a.i - b.i));
    const sortBtn = (k, html) => `<th scope="col" class="num" aria-sort="${v.sort === k ? (v.dir > 0 ? "ascending" : "descending") : "none"}"><button type="button" class="bsc-sort" data-sort="${k}">${html}</button></th>`;
    const cols = m ? COLS : [];
    sec.innerHTML = `<h3 class="bsc-h">${H.esc(v.heading)} · ${H.esc(v.rel.split("/").slice(-2, -1)[0] || "")}</h3>
      <p class="bsc-counts">${H.esc(counts(run))}</p>
      ${mixed ? `<p class="bsc-model bld-warn" role="status">${H.esc(MIXED[0].toUpperCase() + MIXED.slice(1))} (this index holds lines of ${fps.size} methods; their numbers are not shown)</p>` : ""}
      ${m ? `<p class="bsc-model" data-fingerprint="${H.esc(m.fingerprint || "")}">Model: ${H.esc(m.label)} · tier ${H.esc(m.tier)} · ${H.esc(m.reference)}</p>` : ""}
      <div class="bsc-scroll"><table class="bsc-table"><thead><tr>${m ? sortBtn("mlip_rank", "Rank") : '<th scope="col">#</th>'}
        <th scope="col">Candidate</th><th scope="col">Formula</th>${cols.map((c) => sortBtn(c.key, c.head)).join("")}<th scope="col">Status</th></tr></thead>
      <tbody>${rows.map((x) => `<tr data-token="${H.esc(x.token)}"${x.survived ? "" : ' class="bsc-out"'}><td class="num">${m ? num(x.mlip_rank) : fmtN(x.i + 1)}</td>
        <td class="mono">${H.esc(x.token)}</td><td>${sub(H, x.formula)}</td>${cols.map((c) => `<td class="num">${num(x[c.key], c.zero)}</td>`).join("")}
        <td>${H.esc(x.status || "")}</td></tr>`).join("")}</tbody></table></div>
      <div class="bsc-acts">${m && run.kind !== RANK ? '<button type="button" class="tb-btn-text" data-view="rank">Rank…</button>' : ""}
        ${run.kind === RANK ? `<button type="button" class="tb-btn-text primary" data-view="send">Send to Workflow</button>` : ""}</div>`;
    sec.hidden = false;
    dlg.dataset.view = v.rel;
    st.text = [m ? `Model: ${m.label} · tier ${m.tier} · ${m.reference}` : "", ["Rank", "Candidate", "Formula", ...cols.map((c) => c.plain), "Status"].join("\t"),
      ...rows.map((x) => [m ? x.mlip_rank ?? "" : x.i + 1, x.token, x.formula || "", ...cols.map((c) => x[c.key] ?? ""), x.status || ""].join("\t"))].filter(Boolean).join("\n") + "\n";
    st.saveName = `${v.rel.split("/").slice(-2, -1)[0] || "screen"}.tsv`;
    gotResult();
  }
  q(".bsc-view").addEventListener("click", async (e) => {
    const s = e.target.closest("[data-sort]"), a = e.target.closest("[data-view]");
    if (s && st.view) { const k = s.dataset.sort; st.view.dir = st.view.sort === k ? -st.view.dir : 1; st.view.sort = k; table(); return; }
    if (!a || !st.view || st.busy) return;
    if (a.dataset.view === "rank") {
      try { manifest = manifest || await H.api("builder/manifest"); } catch (x) { failed(x); return; }
      const k = (manifest.kinds || []).find((x) => x.id === RANK);
      if (k) open(H, k, { job: st.view.rel });
    } else await send(st.view.rel, (st.view.run.counts || {}).survived || 0);
  });

  /* ---- Run, and Send to Workflow */
  function busy(on) {
    st.busy = on;
    btn("cancel").hidden = !on;
    if (!on) label.textContent = runLabel;
    gate();
  }
  const progress = (t) => { label.textContent = `Running… ${Math.round((t.progress || 0) * 100)}%`; };
  async function run() {
    if (st.busy || st.closed || pending().length) return;
    const params = vals();
    busy(true);
    note.textContent = "";
    try {
      const r = await ask(H, st, `builder/run/${kind.id}`, { params }, progress);
      try { localStorage.setItem(`mace.gui.builder.${kind.id}.v1`, JSON.stringify(Object.fromEntries(Object.entries(params).filter(([k]) => fieldsOf(st.spec).some((f) => f.key === k && !NOT_KEPT.has(f.type)))))); } catch (x) { /* private window */ }
      refusals([]);
      setError("");
      const rep = (r && r.report) || {};
      if (funnel) { const p = params[input.key]; await opened(rep, typeof p === "object" ? p.path : p); } else {
        // a run with an index: its table and counts line; otherwise its summary
        if (rep.index) { showing = ""; await show(relOf(H, rep.index), "Result"); } else note.textContent = r && r.summary ? r.summary : "";
        // what the run saved into the database, the line the CLI prints (on_finish, BK58)
        const fin = r && r.on_finish_line;
        if (fin && !st.closed) note.textContent = [note.textContent, fin].filter(Boolean).join(" · ");
      }
    } catch (e) { if (!st.closed) failed(e); } finally { if (!st.closed) busy(false); }
  }
  async function send(rel, n) {
    if (!n) { refusals([{ reason: "No candidate survived the screen; nothing to send" }]); return; }
    busy(true);
    try { await opened((await ask(H, st, `builder/run/${FUNNEL}`, { params: { "funnel.screen": rel, "funnel.top_k": n } }, progress)).report, rel); refusals([]); }
    catch (e) { if (!st.closed) failed(e); } finally { if (!st.closed) busy(false); }
  }
  /** The funnel's folder written: its CIFs into New Workflow (the existing dialog, its own defaults). */
  async function opened(rep, rel) {
    const base = [dirOf(rel), rep.folder_name].filter(Boolean).join("/"), paths = (rep.inputs || []).map((x) => `${base}/${x.file}`);
    note.innerHTML = `${H.esc(plural(paths.length, "candidate"))} written to <span class="mono">${H.esc(base)}</span> with a workflow spec
      (${H.esc(rep.template)}: ${H.esc((rep.sequence || []).join(" → "))}). New Workflow opens on them.`;
    dlg.dataset.sent = base;
    st.text = `mace workflow --spec ${base}/workflow_spec.json --write-plan\n`;
    st.saveName = "workflow_command.txt";
    gotResult();
    await S.refreshFiles();
    // New Workflow opens on the written spec (Open Workflow Spec…'s route), so the first step keeps the structures'
    // dimensionality override (F456-123); the CIFs alone when the spec cannot be opened
    let spec = null;
    try { spec = await H.api(`workflow/open-spec?path=${encodeURIComponent(`${base}/workflow_spec.json`)}`); } catch (e) { spec = null; }
    S.newWorkflow(spec && spec.available ? { clone: spec } : { paths });
  }
  go.addEventListener("click", run);
  btn("cancel").addEventListener("click", () => { if (st.task) S.cancelTask(st.task.id); });
  btn("close").addEventListener("click", () => dlg.close());
  btn("copy").addEventListener("click", () => { if (st.text) H.copyText(st.text, "Copied"); });
  btn("save").addEventListener("click", () => {
    if (!st.text) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([st.text], { type: "text/plain" }));
    a.download = st.saveName || "screen.txt";
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 0);
  });
  dlg.__screen = { run, show: (rel) => show(rel, "Input"), state: st, open: (k, o) => open(H, k, o) };
  changed();
  return dlg;
}
