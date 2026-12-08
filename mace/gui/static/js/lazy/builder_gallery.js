/* The results gallery of a Builder job (BUILDER §8 BK65, §6 BK47-BK49, BK54; BUILDER_UX_AUDIT.md §3.5): opened by the
 * Enumerate panel when its job ends. Pages of the job's listing (builder/jobs/<id>, 100 lines a page), each candidate
 * a card: its thumbnail (the candidate file through the structure route, drawn as the strip's), the formula with
 * real subscripts, its label and periodicity. Filters: text over label and formula, and periodicity. Select one or
 * more, then:
 *  - Open: each as a document;
 *  - Save…: each into the chosen materials.db and folder (builder/save, the candidate's own record, BK66; a busy
 *    database answers with the writer's text and the rest waits);
 *  - Save as Class…: the job's recipe as the class's enumerate block (builder/classes, BK54);
 *  - Send to Screen: the Screen panel with this job (builder_screen.open(H, kind, {job})); without that panel the
 *    generic dialog of Remove Duplicates with the job filled in. */
import { panel } from "./lazy_util.js";
import { fmtN } from "./builder_util.js";
import { subs, formulaOf } from "./builder_preview.js";
import * as J from "./builder_job.js";

const PAGE = 100;
const DIMS = ["0D", "1D", "2D", "3D"];
const SCREEN = "screen.dedupe";
// builder_tab.js's texts for the same dialogs (Save to materials.db, Save as Class)
const NO_DB = "No materials.db in this folder or above it. Make one with Analysis › Create or Update Database…, then save.";
const JOB_NOTE = "This folder holds a job's candidates: a name like a candidate's loses its readable part. Save outside the job folder.";
const LIB_KEY = "mace.gui.builder.save.v1";            // builder_tab.js's: the last class library chosen
/** A small dialog in the Builder's look (builders.css); a closed one is removed, as the builders' own are (that
 * stylesheet shows a builder-dialog whether or not it is open). */
const builderLook = (d) => {
  d.classList.add("builder-dialog");
  d.addEventListener("close", () => setTimeout(() => { if (!d.open) d.remove(); }, 0), { once: true });
};

/** Open the gallery of `job` ({job: id, out: its folder, count, capped, reason, kind, title}). */
export async function open(H, job) {
  await J.css;
  const st = { page: 0, lines: [], total: 0, info: null, sel: new Set(), pics: new Map(), formula: new Map(), q: "", dim: "" };
  const parent = String(job.out).includes("/") ? String(job.out).slice(0, String(job.out).lastIndexOf("/")) : ".";
  const body = document.createElement("div");
  body.className = "bg-body";
  body.innerHTML = `<p class="bg-sum" role="status"></p>
    <div class="bg-head"><input type="search" spellcheck="false" placeholder="Filter by label or formula" aria-label="Filter by label or formula">
      <select aria-label="Periodicity"><option value="">All periodicities</option>${DIMS.map((d) => `<option value="${d}">${d}</option>`).join("")}</select>
      <button type="button" class="tb-btn-text" data-act="all">Select All Shown</button></div>
    <div class="bg-grid" role="listbox" aria-multiselectable="true" aria-label="Candidates"></div>
    <div class="bg-pages" hidden><button type="button" class="tb-btn-text" data-act="prev">Previous</button><span></span>
      <button type="button" class="tb-btn-text" data-act="next">Next</button></div>
    <p class="bld-error" role="alert" hidden></p>`;
  const foot = `<div class="bld-foot"><span class="bg-n bld-note"></span><span class="bld-spacer"></span>
    <button class="tb-btn-text" data-act="open">Open</button><button class="tb-btn-text" data-act="save">Save…</button>
    <button class="tb-btn-text" data-act="class">Save as Class…</button><button class="tb-btn-text" data-act="screen">Send to Screen</button>
    <button class="tb-btn-text primary" data-act="close">Close</button></div>`;
  const dlg = panel(H, { id: "bld-gallery", title: `Candidates: ${job.out}`, body, foot, wide: true, resizable: true });
  dlg.classList.add("bld-gallery");
  dlg.dataset.job = job.job;
  const q = (s) => dlg.querySelector(s), grid = q(".bg-grid"), err = q(".bld-error");
  const say = (m) => { err.hidden = !m; err.textContent = m || ""; };
  q(".bg-head input").addEventListener("input", (e) => { st.q = e.target.value.trim().toLowerCase(); draw(); });
  q(".bg-head select").addEventListener("change", (e) => { st.dim = e.target.value; draw(); });
  q('[data-act="all"]').addEventListener("click", () => { shown().forEach((l) => st.sel.add(l.i)); draw(); });
  q('[data-act="prev"]').addEventListener("click", () => load(st.page - 1));
  q('[data-act="next"]').addEventListener("click", () => load(st.page + 1));
  q('[data-act="close"]').addEventListener("click", () => dlg.close());
  q('[data-act="open"]').addEventListener("click", () => picked().forEach((l) => H.openPath(fileOf(l))));
  q('[data-act="save"]').addEventListener("click", () => save());
  q('[data-act="class"]').addEventListener("click", () => saveClass());
  q('[data-act="screen"]').addEventListener("click", () => toScreen(H, `${job.out}/job.json`));
  grid.addEventListener("click", (e) => {
    const c = e.target.closest("[data-i]");
    if (!c) return;
    const i = Number(c.dataset.i);
    if (st.sel.has(i)) st.sel.delete(i); else st.sel.add(i);
    c.setAttribute("aria-selected", String(st.sel.has(i)));
    count();
  });
  grid.addEventListener("dblclick", (e) => { const c = e.target.closest("[data-i]"); if (c) H.openPath(fileOf(st.lines.find((l) => l.i === Number(c.dataset.i)))); });
  const fileOf = (l) => `${job.out}/${l.file}`;
  const shown = () => st.lines.filter((l) => (!st.dim || `${l.periodicity}D` === st.dim)
    && (!st.q || [(l.variant || {}).label, l.formula, st.formula.get(fileOf(l))].some((x) => String(x || "").toLowerCase().includes(st.q))));
  const picked = () => st.lines.filter((l) => st.sel.has(l.i));
  function count() {
    const n = st.sel.size;
    q(".bg-n").textContent = n ? `${fmtN(n)} selected` : "Select candidates to open, save or screen";
    for (const a of ["open", "save"]) q(`[data-act="${a}"]`).disabled = !n;
  }

  async function load(page) {
    say("");
    try {
      const r = await H.api(`builder/jobs/${job.job}?${new URLSearchParams({ offset: page * PAGE, limit: PAGE })}`);
      Object.assign(st, { page, lines: r.lines || [], total: r.total || 0, info: r.job || null });
    } catch (e) { say(e.message); }
    const j = st.info || {}, capped = j.capped ? (job.reason || "stopped at the cap") : "";
    q(".bg-sum").innerHTML = `${H.esc(`${fmtN(st.total)} candidate${st.total === 1 ? "" : "s"} in ${job.out}`)}${j.status && j.status !== "done"
      ? H.esc(` (${j.status})`) : ""}${capped ? ` · <span class="bld-warn">${H.esc(capped)}</span>` : ""}`;
    const pages = q(".bg-pages");
    pages.hidden = st.total <= PAGE;
    pages.querySelector("span").textContent = `${fmtN(page * PAGE + 1)}-${fmtN(Math.min(st.total, (page + 1) * PAGE))} of ${fmtN(st.total)}`;
    q('[data-act="prev"]').disabled = page <= 0;
    q('[data-act="next"]').disabled = (page + 1) * PAGE >= st.total;
    q('[data-act="class"]').disabled = !st.info;
    draw();
  }
  function draw() {
    grid.innerHTML = shown().map((l) => {
      const label = String((l.variant || {}).label || l.token), dim = `${l.periodicity}D`;
      return `<button type="button" class="bg-card" role="option" data-i="${l.i}" aria-selected="${st.sel.has(l.i)}"
        title="${H.esc(`${label} · ${l.formula} · ${fmtN(l.n_atoms)} atoms`)}"><span class="bg-pic" data-pic="${H.esc(fileOf(l))}">${st.pics.get(fileOf(l)) || ""}</span>
        <span class="bg-f">${H.esc(subs(st.formula.get(fileOf(l)) || l.formula))}</span><span class="bg-l">${H.esc(label)}</span><span class="bg-p">${dim} · ${fmtN(l.n_atoms)} atoms</span></button>`;
    }).join("") || `<p class="bld-note">No candidate matches the filter</p>`;
    count();
    pictures();
  }
  /** The cards' thumbnails, four requests at a time, kept while the gallery is open. */
  async function pictures() {
    const core = await import("../geom/core.js");
    const todo = [...grid.querySelectorAll(".bg-pic:empty")].map((el) => el.dataset.pic).filter((p) => !st.pics.has(p));
    const one = async () => {
      for (let path = todo.shift(); path; path = todo.shift()) {
        let svg = "", f = "";
        try {
          const s = core.decodePacked(await H.api(`structure?${new URLSearchParams({ path, packed: 1 })}`));
          svg = J.thumbSvg(H, s, path.split("/").pop());
          f = formulaOf(s.symbols);                // the candidate's whole formula (Hill), as the panel's readout
        } catch (e) { /* no picture */ }
        st.pics.set(path, svg);
        if (f) st.formula.set(path, f);
        const now = grid.querySelector(`.bg-pic[data-pic="${CSS.escape(path)}"]`);
        if (now) { now.innerHTML = svg; if (f) now.parentElement.querySelector(".bg-f").textContent = subs(f); }
      }
    };
    await Promise.all([one(), one(), one(), one()]);
  }

  /** Save… (BK47-BK49): each selected candidate into the database and folder chosen here, one after another. */
  async function save() {
    const ls = picked();
    if (!ls.length) return;
    let d0 = {};
    try { d0 = await H.api("builder/record", { body: { source: { path: fileOf(ls[0]) } } }); } catch (e) { say(e.message); return; }
    const dbs = d0.databases || [];
    const b = document.createElement("div");
    b.className = "bld-body";
    b.innerHTML = `<label class="bld-row"><span>Database</span><select aria-label="Database">${dbs.map((x) => `<option>${H.esc(x)}</option>`).join("")}</select></label>
      <label class="bld-row"><span>Folder</span><input type="text" spellcheck="false" autocomplete="off" aria-label="Folder" placeholder="."></label>
      <p class="bld-note"></p><p class="bld-error" role="alert" hidden></p>`;
    const d = panel(H, { id: "bld-gallery-save", title: "Save to materials.db", body: b,
      foot: `<div class="bld-foot"><span class="bld-spacer"></span><button class="tb-btn-text" data-act="cancel">Cancel</button>
        <button class="tb-btn-text primary" data-act="go">${H.esc(`Save ${ls.length === 1 ? "1 Candidate" : `${fmtN(ls.length)} Candidates`}`)}</button></div>` });
    builderLook(d);
    const db = d.querySelector("select"), folder = d.querySelector("input"), note = d.querySelector(".bld-note"), e2 = d.querySelector(".bld-error");
    const go = d.querySelector('[data-act="go"]');
    folder.value = parent;
    const tell = (m, hint = false) => { e2.hidden = !m; e2.textContent = m || ""; e2.classList.toggle("hint", hint); };
    if (!dbs.length) { db.disabled = true; go.disabled = true; tell(NO_DB, true); }
    const caution = () => { note.textContent = /(^|\/)candidates(\/|$)/.test(folder.value.trim()) ? JOB_NOTE : ""; };
    folder.addEventListener("input", caution);
    caution();
    d.querySelector('[data-act="cancel"]').addEventListener("click", () => d.close());
    go.addEventListener("click", async () => {
      go.disabled = true;
      tell("");
      const done = [];
      for (const l of ls) {
        try {
          const r = await H.api("builder/save", { body: { source: { path: fileOf(l) }, db: db.value, folder: folder.value.trim() || "." } });
          done.push(r);
          go.textContent = `Saved ${fmtN(done.length)} of ${fmtN(ls.length)}`;
        } catch (x) { tell(x.message); go.disabled = false; break; }
      }
      if (!done.length) return;
      document.dispatchEvent(new CustomEvent("mace-db-changed", { detail: { db: done[0].db } }));
      H.toast(`Saved ${done.length === 1 ? done[0].material_id : `${fmtN(done.length)} candidates`} to ${done[0].db}`, "success");
      if (done.length === ls.length) d.close();
    });
  }

  /** Save as Class… (BK54): the job's recipe (its kind, params and seed) as the class's enumerate block; the base
   * the job's source (its file, its material, else the job's recipe). */
  async function saveClass() {
    const j = st.info;
    if (!j) return;
    const rec = j.recipe || {}, input = (rec.inputs || [])[0] || {};
    let listing = { classes: [] };
    try { listing = await H.api("builder/classes"); } catch (x) { /* none listed */ }
    const stem = `${String(rec.kind || job.kind).split(".").pop()}-${String(job.out).split("/").pop()}`.replace(/[^A-Za-z0-9-]+/g, "-")
      .replace(/^-+|-+$/g, "").slice(0, 48) || "class";
    const next = (n) => 1 + Math.max(0, ...(listing.classes || []).filter((c) => c.name === n).map((c) => Number(c.version) || 0));
    let lib0 = "project";
    try { const v = JSON.parse(localStorage.getItem(LIB_KEY) || "null"); if (v && v.library === "user") lib0 = "user"; } catch (x) { /* private window */ }
    const b = document.createElement("div");
    b.className = "bld-body";
    b.innerHTML = `<label class="bld-row"><span>Name</span><input type="text" spellcheck="false" aria-label="Name"></label>
      <label class="bld-row"><span>Version</span><input type="number" min="1" step="1" aria-label="Version"></label>
      <p class="bld-note"></p><label class="bld-row"><span>Notes</span><textarea rows="2" aria-label="Notes"></textarea></label>
      <label class="bld-row"><span>Library</span><select aria-label="Library"><option value="project">Project (.mace/builder/classes)</option>
        <option value="user">User (your MACE folder)</option></select></label><p class="bld-error" role="alert" hidden></p>`;
    const d = panel(H, { id: "bld-gallery-class", title: "Save as Class", body: b,
      foot: `<div class="bld-foot"><span class="bld-spacer"></span><button class="tb-btn-text" data-act="cancel">Cancel</button>
        <button class="tb-btn-text primary" data-act="go">Save</button></div>` });
    builderLook(d);
    const [name, version] = d.querySelectorAll("input"), notes = d.querySelector("textarea"), lib = d.querySelector("select");
    const e2 = d.querySelector(".bld-error"), go = d.querySelector('[data-act="go"]');
    name.value = stem;
    version.value = String(next(stem));
    lib.value = lib0;
    const base = input.material_id ? { material_id: input.material_id } : input.path ? { path: input.path } : { recipe: (j.record || {}).recipe };
    d.querySelector(".bld-note").textContent = `Base: ${input.material_id || input.path || "the job's recipe"}; enumerates ${rec.kind || job.kind} with the job's values and seed`;
    name.addEventListener("input", () => { version.value = String(next(name.value.trim())); });
    d.querySelector('[data-act="cancel"]').addEventListener("click", () => d.close());
    go.addEventListener("click", async () => {
      e2.hidden = true;
      go.disabled = true;
      const doc = { name: name.value.trim(), version: Number(version.value), base, notes: notes.value,
        enumerate: { kind: rec.kind || job.kind, params: rec.params || {}, ...(rec.seed !== undefined && rec.seed !== null ? { seed: rec.seed } : {}) } };
      try {
        const r = await H.api("builder/classes", { body: { class: doc, library: lib.value } });
        try { localStorage.setItem(LIB_KEY, JSON.stringify({ library: lib.value })); } catch (x) { /* private window */ }
        d.close();
        H.toast(`Saved the class ${r.tag} to ${r.path}`, "success");
      } catch (x) { e2.textContent = x.message; e2.hidden = false; go.disabled = false; }
    });
  }

  count();
  await load(0);
  dlg.__gallery = { state: st, load, save, saveClass };
  return dlg;
}

/** Send to Screen: the screen kind's panel with this job (README §2.3), else its generic dialog with the job filled. */
export async function toScreen(H, jobFile) {
  const S = H.shell();
  let kind = null;
  try { kind = ((await H.api("builder/manifest")).kinds || []).find((k) => k.id === SCREEN) || null; } catch (e) { /* below */ }
  if (!kind) { H.toast("Screening is not available in this MACE", "info"); return null; }
  if (kind.panel) return S.builder(kind.panel, "open", kind, { job: jobFile });
  const key = `mace.gui.builder.${SCREEN}.v1`;
  try {
    const v = JSON.parse(localStorage.getItem(key) || "{}") || {};
    localStorage.setItem(key, JSON.stringify({ ...v, "dedupe.job": jobFile }));
  } catch (e) { /* private window: the field starts empty */ }
  return S.builder("builder_dialog", "open", kind);
}
