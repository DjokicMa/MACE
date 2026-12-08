/* The bottom panel's Build tab (BUILDER BK91, PB-A5b): the build record of the document in focus (a
 * structure made with the Builder, held or open for editing) or of the material selected in the
 * Database view, every field and provenance pair as rows of the server's record.display_rows (the
 * function `mace build show` prints too), the parent as a link, Rebuild (a pool task: the verdict, the
 * drift, the refusals), and two dialogs: Save to materials.db (builder/save, under the database's
 * writer lock: a busy database answers 409 with its reason) and Save as Class (builder/classes).
 * Nothing in a value becomes markup (textContent only). Server: mace/gui/builder_routes.py. Loaded the
 * first time the tab is shown; `X` is the shell's part: subject() ({doc} | {db, material_id} | null)
 * and openDb(db, id). */
import { panel, loadCss } from "./lazy_util.js";

const css = () => Promise.all([loadCss(import.meta.url, "../../css/dialogs.css"), loadCss(import.meta.url, "../../css/builders.css")]);
const LIB_KEY = "mace.gui.builder.save.v1";        // the last class library chosen (profile.js: LOCAL_ONLY)
const NO_DB = "No materials.db in this folder or above it. Make one with Analysis › Create or Update Database…, then save.";
const JOB_NOTE = "This folder holds a job's candidates: a name like a candidate's loses its readable part. Save outside the job folder.";
let ui = null;          // { H, X, host, box, cache: Map(key -> entry), key }

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const btn = (label, run, cls = "tb-btn-text") => { const b = el("button", cls, label); b.type = "button"; b.addEventListener("click", run); return b; };

/** Show the tab in `host` (the shell calls it when the tab is shown). */
export async function show(H, host, X) {
  await css();
  if (!ui) {
    ui = { H, X, host, box: null, cache: new Map(), key: null };
    document.addEventListener("mace-doc-switch", () => requestAnimationFrame(() => { if (ui.host.classList.contains("active")) render(); }));
  }
  Object.assign(ui, { H, X, host });
  if (!ui.box || !host.contains(ui.box)) { ui.box = el("div", "bt"); host.appendChild(ui.box); }
  render();
}
/** The subject changed (a material selected, a database written): the records of saved materials are read again. */
export function changed() {
  if (!ui) return;
  for (const k of [...ui.cache.keys()]) if (k.startsWith("db:")) ui.cache.delete(k);
  if (ui.host.classList.contains("active")) render();
}
/** What the tab shows (tests): the subject's key, its rows, the error and the last rebuild. */
export function state() {
  const e = ui && ui.cache.get(ui.key);
  return e ? { key: ui.key, rows: e.data ? e.data.rows : null, error: e.error, rebuild: e.rebuild || null, data: e.data } : null;
}

function keyOf(s) {
  return s.doc ? `doc:${s.doc.id}` : `db:${s.db}|${s.material_id}`;
}
async function bodyOf(s) {
  if (!s.doc) return { db: s.db, material_id: s.material_id };
  return { source: await ui.H.shell().sourceOf(s.doc) };
}

function render() {
  const s = ui.X.subject();
  ui.box.replaceChildren();
  if (!s) { ui.key = null; return; }
  const key = keyOf(s);
  ui.key = key;
  let e = ui.cache.get(key);
  if (!e) {
    e = { state: "loading", data: null, error: null, subject: s };
    ui.cache.set(key, e);
    bodyOf(s).then((b) => ui.H.api("builder/record", { body: b }))
      .then((d) => { e.data = d; e.state = "ok"; }, (err) => { e.error = err.message; e.state = "error"; })
      .then(() => { if (ui.key === key) render(); });
  }
  e.subject = s;
  if (e.state === "loading") { ui.box.appendChild(el("p", "bt-msg", "Reading the build record…")); return; }
  if (e.state === "error") { ui.box.appendChild(noRecord(e) || el("p", "bt-msg err", e.error)); return; }
  draw(e);
}
/* A material of the Database view that was not saved from the Builder has no build record: the neutral sentence the
 * other tabs give for a subject they do not apply to (panelctx.js emptyContent), not the server's refusal in the
 * error color. The refusal names the material (builder_routes.NO_MATERIAL_RECORD). */
function noRecord(e) {
  const s = e.subject;
  if (!s || s.doc || e.error !== `the material ${s.material_id} has no build record`) return null;
  const box = el("div", "bt-none");
  box.setAttribute("role", "status");
  box.append(el("p", "pc-ph-t", `No build record: ${s.material_id} was not saved from the Builder.`),
    el("p", "pc-ph-s", "The Build tab applies to structures made with the Builder, and materials saved from one."));
  return box;
}

function draw(e) {
  const d = e.data, s = e.subject;
  const bar = el("div", "bt-bar");
  bar.appendChild(el("span", "bt-title", s.doc ? `Build record of ${s.doc.title}` : `Build record of ${d.saved_as}`));
  if (d.kind) bar.appendChild(el("span", "bld-chip", d.kind));
  bar.appendChild(el("span", "bld-spacer"));
  bar.appendChild(btn("Rebuild", () => rebuild(e)));
  if (s.doc) bar.appendChild(btn("Save…", () => saveDialog(e)));
  bar.appendChild(btn("Save as Class…", () => classDialog(e)));
  ui.box.appendChild(bar);
  if (e.rebuild) ui.box.appendChild(verdictEl(e.rebuild));          // under the bar, in sight above the rows
  const t = el("table", "bt-rows"), body = el("tbody");
  for (const [label, value] of d.rows) {
    const tr = el("tr");
    tr.dataset.label = label;
    tr.appendChild(el("th", "", label));
    const td = el("td");
    // the parent's fingerprint by its first 12 characters, the whole value in its tooltip (U-063; mace build show
    // prints it whole)
    const short = label === "Parent" && value.length > 13 ? `${value.slice(0, 12)}…` : value;
    if (label === "Parent" && d.parent) {
      const p = d.parent;
      td.appendChild(btn(short, () => (p.path ? ui.H.openPath(p.path) : ui.X.openDb(p.db, p.material_id)), "bt-link"));
      td.firstChild.title = `${value}: ${p.path ? `open ${p.path}` : `show ${p.material_id} in the Database view`}`;
    } else {
      td.textContent = short;
      if (short !== value) td.title = value;
    }
    tr.appendChild(td);
    body.appendChild(tr);
  }
  t.appendChild(body);
  ui.box.appendChild(t);
}

/* ---------------------------------------------------------------- Rebuild */
function verdictEl(r) {
  const box = el("div", "bt-verdict");
  box.setAttribute("role", "status");
  if (r.busy) { box.appendChild(el("p", "bt-msg", "Rebuilding…")); return box; }
  if (r.error) { box.appendChild(el("p", "bt-msg err", `Rebuild failed: ${r.error}`)); return box; }
  const p = el("p", "bt-msg");
  p.append("Rebuild: ", el("b", "", r.verdict));
  p.firstElementChild.dataset.verdict = r.verdict;
  box.appendChild(p);
  const lines = [...(r.notes || []), ...(r.drift || []).map((x) => `drift: ${x}`)];
  if (lines.length) { const ul = el("ul"); lines.forEach((x) => ul.appendChild(el("li", "", x))); box.appendChild(ul); }
  if ((r.refusals || []).length) { const ul = el("ul", "bt-refusals"); r.refusals.forEach((x) => ul.appendChild(el("li", "", x))); box.appendChild(ul); }
  return box;
}
async function rebuild(e) {
  e.rebuild = { busy: true };
  render();
  try {
    const b = await bodyOf(e.subject);
    e.rebuild = await ui.H.apiTask("builder/rebuild", { ...b, doc: e.subject.doc ? e.subject.doc.title : undefined });
  } catch (err) { e.rebuild = { error: err.message }; }
  render();
}

/* ---------------------------------------------------------------- dialogs */
function row(label, control, id) {
  const r = el("label", "bld-row");
  r.appendChild(el("span", "", label));
  control.id = id;
  r.appendChild(control);
  return r;
}
function input(type, value = "", placeholder = "") {
  const i = el("input");
  i.type = type; i.value = value;
  if (placeholder) i.placeholder = placeholder;
  return i;
}
function select(options, value) {
  const s = el("select");
  for (const [v, label] of options) { const o = el("option", "", label); o.value = v; s.appendChild(o); }
  if (value !== undefined) s.value = value;
  return s;
}
const FOOT = (go) => `<div class="bld-foot"><span class="bld-spacer"></span><button class="tb-btn-text" data-act="cancel">Cancel</button>`
  + `<button class="tb-btn-text primary" data-act="go">${go}</button></div>`;
function dlg(id, title, body, go) {
  const d = panel(ui.H, { id, title, body, foot: FOOT(go) });
  d.classList.add("bt-dlg");
  d.querySelector('[data-act="cancel"]').addEventListener("click", () => d.querySelector("[data-close]").click());
  return d;
}
function errorBox() {
  const p = el("p", "bld-error");
  p.setAttribute("role", "alert");
  p.hidden = true;
  return p;
}
const say = (p, text) => { p.textContent = text || ""; p.hidden = !text; };

/** Save to materials.db (§1.5): name (the id it would get as placeholder), database, folder; all editable. */
function saveDialog(e) {
  const d0 = e.data, s = e.subject;
  const body = el("div", "bld-body");
  const name = input("text", "", d0.default_id);
  const dbs = d0.databases || [];
  const db = select(dbs.map((x) => [x, x]), dbs[0]);
  const folder = input("text", d0.folder || ".", ".");
  body.append(row("Name", name, "bt-save-name"), row("Database", db, "bt-save-db"), row("Folder", folder, "bt-save-folder"));
  const note = el("p", "bld-note"), err = errorBox();
  body.append(note, err);
  if (!dbs.length) { db.disabled = true; say(err, NO_DB); err.classList.add("hint"); }
  const d = dlg("bt-save", "Save to materials.db", body, "Save");
  const go = d.querySelector('[data-act="go"]');
  go.disabled = !dbs.length;
  const caution = () => {
    const f = folder.value.trim().replace(/^\.\/?|\/$/g, ""), pre = f ? `${f}/` : "";
    const files = ui.H.files() || [];
    note.textContent = /(^|\/)candidates(\/|$)/.test(f) || files.some((x) => String(x.path).startsWith(`${pre}candidates/`)) ? JOB_NOTE : "";
  };
  folder.addEventListener("input", caution);
  caution();
  go.addEventListener("click", async () => {
    go.disabled = true;
    say(err, "");
    try {
      const source = await ui.H.shell().sourceOf(s.doc);
      const r = await ui.H.api("builder/save", { body: { source, name: name.value.trim() || undefined, db: db.value, folder: folder.value.trim() || "." } });
      d.querySelector("[data-close]").click();
      document.dispatchEvent(new CustomEvent("mace-db-changed", { detail: { db: r.db } }));
      ui.H.toast(`Saved ${r.material_id} to ${r.db}`, "success", { label: "Show in Database", run: () => ui.X.openDb(r.db, r.material_id) });
    } catch (x) { err.classList.remove("hint"); say(err, x.message); go.disabled = false; }
  });
  return d;
}

/** Save as Class (§1.7): the classes found (project, user, the database's), and a new one: name, version,
 * base, notes, the Advanced JSON blocks and the library. */
async function classDialog(e) {
  const d0 = e.data, s = e.subject;
  const db = s.db || (d0.databases || [])[0];
  let listing = { classes: [], problems: [] };
  try { listing = await ui.H.api("builder/classes" + (db ? `?db=${encodeURIComponent(db)}` : "")); } catch (x) { listing.problems = [x.message]; }
  const body = el("div", "bld-body");
  const found = el("div", "bt-found");
  if (listing.classes.length) {
    const t = el("table", "bt-classes"), head = el("tr");
    ["Class", "Source", "Location", "Notes"].forEach((h) => head.appendChild(el("th", "", h)));
    t.appendChild(head);
    for (const c of listing.classes) {
      const tr = el("tr");
      [c.tag, c.source, (c.location || []).join(", "), c.notes || ""].forEach((v) => tr.appendChild(el("td", "", v)));
      t.appendChild(tr);
    }
    found.appendChild(t);
  } else found.appendChild(el("p", "bld-note", "No class is saved yet."));
  listing.problems.forEach((p) => found.appendChild(el("p", "bld-note bld-warn", p)));
  const stem = String(d0.saved_as || d0.kind || "class").replace(/[^A-Za-z0-9-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48) || "class";
  const nextVersion = (n) => 1 + Math.max(0, ...listing.classes.filter((c) => c.name === n).map((c) => Number(c.version) || 0));
  const name = input("text", stem), version = input("number", String(nextVersion(stem)));
  version.min = "1"; version.step = "1";
  const bases = [];
  if (d0.saved_as) bases.push(["material", `This material (${d0.saved_as})`]);
  if (s.doc && s.doc.path && !s.doc.untitled) bases.push(["file", `This file (${s.doc.path})`]);
  bases.push(["recipe", "This recipe"]);
  const base = select(bases, bases[0][0]);
  const notes = el("textarea");
  notes.rows = 2;
  let lib0 = "project";
  try { const v = JSON.parse(localStorage.getItem(LIB_KEY) || "null"); if (v && (v.library === "user" || v.library === "project")) lib0 = v.library; } catch (x) { /* private window */ }
  const library = select([["project", "Project (.mace/builder/classes)"], ["user", "User (your MACE folder)"]], lib0);
  const adv = el("details", "bt-adv");
  adv.appendChild(el("summary", "", "Advanced"));
  const blocks = {};
  for (const [k, label, dflt] of [["sites", "Sites", "[]"], ["allowed_modifications", "Modifications", "[]"], ["enumerate", "Enumerate", ""]]) {
    const ta = el("textarea");
    ta.rows = 2; ta.value = dflt; ta.placeholder = k === "enumerate" ? "none" : "[]"; ta.spellcheck = false;
    blocks[k] = ta;
    adv.appendChild(row(label, ta, `bt-class-${k}`));
  }
  name.addEventListener("input", () => { version.value = String(nextVersion(name.value.trim())); });
  const err = errorBox();
  body.append(found, row("Name", name, "bt-class-name"), row("Version", version, "bt-class-version"), row("Base", base, "bt-class-base"),
    row("Notes", notes, "bt-class-notes"), row("Library", library, "bt-class-library"), adv, err);
  const d = dlg("bt-class", "Save as Class", body, "Save");
  const go = d.querySelector('[data-act="go"]');
  go.addEventListener("click", async () => {
    say(err, "");
    const doc = { name: name.value.trim(), version: Number(version.value), notes: notes.value };
    for (const [k, ta] of Object.entries(blocks)) {
      const t = ta.value.trim();
      if (!t) { if (k === "enumerate") doc[k] = null; else doc[k] = []; continue; }
      try { doc[k] = JSON.parse(t); } catch (x) { say(err, `${k}: not JSON (${x.message})`); adv.open = true; ta.focus(); return; }
    }
    const b = base.value;
    doc.base = b === "material" ? { material_id: d0.saved_as } : b === "file" ? { path: s.doc.path } : { recipe: recipeOf(d0) };
    go.disabled = true;
    try {
      const r = await ui.H.api("builder/classes", { body: { class: doc, library: library.value } });
      try { localStorage.setItem(LIB_KEY, JSON.stringify({ library: library.value })); } catch (x) { /* private window */ }
      d.querySelector("[data-close]").click();
      ui.H.toast(`Saved the class ${r.tag} to ${r.path}`, "success");
    } catch (x) { say(err, x.message); go.disabled = false; }
  });
  return d;
}
/** The record's recipe as its canonical JSON text (a class's recipe base, classes.py). */
const recipeOf = (d) => d.recipe;
