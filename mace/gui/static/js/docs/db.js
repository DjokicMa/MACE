/* The Database document (DB_UX_AUDIT §3): materials.db as an explorer. One document with views addressed by a
 * breadcrumb (materials.db › diamond › Band structure (BAND) · diamond_band.out) and a view history (Back and
 * Forward: Alt+Left / Alt+Right, Backspace outside a text field):
 *   Materials (db/table.js: the paged virtual table, its filters and the Inspector summary) | Calculations (every
 *   calculation, db/material.js's list), the segmented landing view;
 *   a Material page (db/material.js: header, Key results, the calculations as a lineage tree, a timeline or a table);
 *   a Calculation page (db/calc.js: Results in the Properties tab's table, Plots, Settings, Provenance, Files);
 *   Compare (db/compare.js: values, plots and structures of 2 to 6 calculations).
 * Every value comes through mace/properties/rows.py on the server (db/x/ routes, mace/gui/db_routes.py). This module
 * keeps the exports the shell uses (createDbView and the table's methods) and adds openExampleDatabase (Help ›
 * Open Example Database). */
import { createTable, grayReason } from "./db/table.js";
import { createMaterial, createCalcList } from "./db/material.js";
import { createCalc } from "./db/calc.js";
import { createCompare } from "./db/compare.js";

const VIEWS = ["table", "calcs", "material", "calc", "compare"];
// Back and Forward: their tooltips, and why each is grayed (its tooltip and its description, words rule 9)
const NAV = { back: ["Back (Alt+Left)", "There is no earlier view to go back to."],
  fwd: ["Forward (Alt+Right)", "There is no later view to go forward to."] };

export function createDbView(host, detailHost, H) {
  const { esc, icon } = H;
  host.innerHTML = `<div class="dbx">
    <div class="dbx-top">
      <button class="tb-btn-text dbx-back" data-nav="back" title="Back (Alt+Left)" aria-label="Back" disabled>${icon("chevron-left")}</button>
      <button class="tb-btn-text dbx-fwd" data-nav="fwd" title="Forward (Alt+Right)" aria-label="Forward" disabled>${icon("chevron-right")}</button>
      <nav class="dbx-crumbs" aria-label="Where you are in the database"></nav>
      <span class="dbx-seg" role="tablist" aria-label="Landing view">
        <button role="tab" data-seg="table" aria-selected="true">Materials</button><button role="tab" data-seg="calcs" aria-selected="false">Calculations</button>
      </span>
      <span class="dbx-acts"></span>
    </div>
    ${VIEWS.map((v) => `<div class="dbx-view" data-view="${v}"${v === "table" ? "" : " hidden"}></div>`).join("")}
  </div>`;
  const $ = (s) => host.querySelector(s);
  const pane = (v) => host.querySelector(`.dbx-view[data-view="${v}"]`);
  const nav = { stack: [], i: -1 };
  let dbPath = null;
  const cur = () => nav.stack[nav.i] || { view: "table" };

  const HH = { ...H, openMaterial: (id) => go({ view: "material", id }), openCalc: (calc) => go({ view: "calc", calc }),
    compare: (ids) => go({ view: "compare", ids }), db: () => dbPath, openExample: () => openExampleDatabase(H),
    // the Calculation page's "Compare with other runs of this material…": its Material page with that run checked
    compareWith: (calc, materialId) => go({ view: "material", id: materialId, pick: calc }),
    // the top row's place for the Materials view's own actions (Refresh, Update from Folder…) and its status line
    topActs: () => host.querySelector(".dbx-acts") };
  const table = createTable(pane("table"), detailHost, HH);
  const calcs = createCalcList(pane("calcs"), detailHost, HH);
  const material = createMaterial(pane("material"), HH);
  const calc = createCalc(pane("calc"), HH);
  const compare = createCompare(pane("compare"), HH);

  function crumbs(st) {
    const wf = dbPath && window.MACE && window.MACE.fileByPath ? window.MACE.fileByPath(dbPath) : null, name = wf && wf.workflow ? wf.name : dbPath ? dbPath.split("/").pop() : "";
    const parts = [`<button class="link-btn" data-crumb="home">${esc(name)}</button>`];
    if (st.view === "calcs") parts.push(`<span aria-current="page">Calculations</span>`);
    if (st.view === "material" || (st.view === "calc" && st.material)) {
      const id = st.view === "material" ? st.id : st.material;
      parts.push(st.view === "material" ? `<span aria-current="page">${esc(id)}</span>`
        : `<button class="link-btn" data-crumb="material" data-id="${esc(id)}">${esc(id)}</button>`);
    }
    if (st.view === "calc") parts.push(`<span aria-current="page">${esc(st.label || st.calc)}</span>`);
    if (st.view === "compare") parts.push(`<span aria-current="page">Compare ${st.ids.length} calculations</span>`);
    $(".dbx-crumbs").innerHTML = parts.join(`<span class="dbx-sep" aria-hidden="true">›</span>`);
    for (const [b, off] of [[$(".dbx-back"), nav.i <= 0], [$(".dbx-fwd"), nav.i >= nav.stack.length - 1]]) {
      const [title, why] = NAV[b.dataset.nav];
      b.disabled = off;
      grayReason(b, off ? why : "", title);
    }
    host.querySelectorAll("[data-seg]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.seg === st.view)));
  }
  /** A page that opened: focus on its heading (a reader starts at its top; the Material page's first stop follows). */
  function focusHeading(v) {
    const h = pane(v).querySelector("h2, .dbm-title");
    if (!h) return;
    if (!h.hasAttribute("tabindex")) h.setAttribute("tabindex", "-1");
    h.focus({ preventScroll: true });
  }
  let shown = "table";
  async function show(st) {
    // the Inspector follows the view: a calculation the Calculations view showed there goes when the view changes
    if (st.view !== shown) {
      const own = detailHost && detailHost.querySelector('[data-from="calcs"]');
      if (own || st.view === "calcs") detailHost.innerHTML = "";
      shown = st.view;
    }
    for (const v of VIEWS) pane(v).hidden = v !== st.view;
    $(".dbx-acts").hidden = st.view !== "table";
    // the Inspector names what it shows: a calculation in the Calculations view and on a Calculation page
    if (H.setInspectorHeading) H.setInspectorHeading(st.view === "calcs" || st.view === "calc" ? "Selected calculation" : null);
    crumbs(st);
    if (st.view === "material") { await material.open(dbPath, st.id, st.pick || null); focusHeading("material"); }
    else if (st.view === "calc") {
      const doc = await calc.open(dbPath, st.calc);
      if (doc) { st.material = doc.material.material_id; st.label = doc.title; crumbs(st); }
      focusHeading("calc");
    } else if (st.view === "compare") await compare.open(dbPath, st.ids);
    else if (st.view === "calcs") await calcs.open(dbPath);
    else table.focus();
  }
  function go(st) {
    nav.stack = nav.stack.slice(0, nav.i + 1);
    nav.stack.push(st);
    nav.i = nav.stack.length - 1;
    return show(st).catch((e) => H.toast(e.message, "error"));
  }
  function step(d) {
    const i = nav.i + d;
    if (i < 0 || i >= nav.stack.length) return;
    nav.i = i;
    show(nav.stack[i]).catch((e) => H.toast(e.message, "error"));
  }
  host.addEventListener("click", (e) => {
    const n = e.target.closest("[data-nav]");
    if (n) { step(n.dataset.nav === "back" ? -1 : 1); return; }
    const c = e.target.closest("[data-crumb]");
    if (c) { go(c.dataset.crumb === "home" ? { view: "table" } : { view: "material", id: c.dataset.id }); return; }
    const s = e.target.closest("[data-seg]");
    if (s && s.dataset.seg !== cur().view) { go({ view: s.dataset.seg }); return; }
    if (e.target.closest("[data-act=example]")) openExampleDatabase(H);      // the empty database's own button
  });
  host.addEventListener("keydown", (e) => {
    if (e.altKey && (e.key === "ArrowLeft" || e.key === "ArrowRight")) { e.preventDefault(); step(e.key === "ArrowLeft" ? -1 : 1); return; }
    const typing = e.target.closest("input, textarea, select, [contenteditable=true]");
    if (e.key === "Backspace" && !typing && cur().view !== "table") { e.preventDefault(); step(-1); }
  });

  return {
    ...table,
    async open(path, focusId = null) {
      if (path !== dbPath) { nav.stack = []; nav.i = -1; }
      dbPath = path;
      if (cur().view !== "table") { nav.stack = nav.stack.slice(0, nav.i + 1); }
      if (!nav.stack.length || cur().view !== "table") { nav.stack.push({ view: "table" }); nav.i = nav.stack.length - 1; }
      for (const v of VIEWS) pane(v).hidden = v !== "table";
      if (shown !== "table" && detailHost && detailHost.querySelector('[data-from="calcs"]')) detailHost.innerHTML = "";
      shown = "table";
      $(".dbx-acts").hidden = false;
      if (H.setInspectorHeading) H.setInspectorHeading(null);
      crumbs(cur());
      return table.open(path, focusId);
    },
    forget(path) { if (dbPath === path) { dbPath = null; nav.stack = []; nav.i = -1; } table.forget(path); },
    /** The explorer's view (tests): {view, id | calc | ids} */
    view: () => ({ ...cur() }),
    openMaterial: (id) => go({ view: "material", id }),
    openCalc: (id) => go({ view: "calc", calc: id }),
    compare: (ids) => go({ view: "compare", ids }),
    compareWith: (calc, materialId) => go({ view: "material", id: materialId, pick: calc }),
    back: () => step(-1), forward: () => step(1),
  };
}

/** Help › Open Example Database: the example suite's database (built by MACE's own folder build the first time,
 * as mace examples hydrate does; a pool task with progress), opened as a Database document. A database outside
 * the served folder: Open Folder serves its folder first. ``H``: {api, toast, openPath}. */
export async function openExampleDatabase(H) {
  const api = H.api, toast = H.toast || (() => {});
  let st = await api("db/x/example");
  if (!st.available) { toast(st.reason, "error"); return null; }
  if (st.state !== "current") {
    toast(`Building the example database (${st.reason}): this takes a few minutes.`);
    const r = await api("db/x/example", { body: { wait: 0.3 }, withStatus: true });
    const task = r && r.data && r.data.task;
    if (r && r.status === 202 && task) {
      for (;;) {
        await new Promise((ok) => setTimeout(ok, 1500));
        const g = await api(`tasks/${task.id}/result`, { withStatus: true }).catch((e) => ({ status: e.status || 500, data: e.data || {} }));
        if (g.status === 200) break;
        const state = g.data && g.data.task && g.data.task.state;
        if (g.status !== 409 || ["failed", "canceled", "lost"].includes(state)) {
          toast((g.data && (g.data.error || (g.data.task && g.data.task.error))) || "The example database was not built", "error");
          return null;
        }
      }
    } else if (r && r.status >= 400) { toast((r.data && r.data.error) || "The example database was not built", "error"); return null; }
    st = await api("db/x/example");
  }
  if (!st.db_rel) {
    // served elsewhere: serve the database's folder (Open Folder), then open it there
    await api("open-folder", { body: { path: st.folder } });
    await new Promise((ok) => setTimeout(ok, 400));
    st = await api("db/x/example");
  }
  if (st.db_rel && H.openPath) H.openPath(st.db_rel);
  return st;
}
