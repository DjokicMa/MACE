/* The bottom panel's Properties tab (1.1.6): everything materials.db holds
 * for the run of the document in focus (an output, or a plot, spectrum,
 * volume or deck a run wrote), grouped by calculation type and group, with
 * units and where each value came from (the file, the extractor or the GUI's
 * Save to Database, a derived property's version, when). A run that is not
 * in the database shows the same values computed on the fly (nothing
 * written) and offers Extract; with no database, Create Database…. Copy,
 * CSV and JSON as in the Analysis tab. Add Reference… picks the runs a
 * reference energy (formation, cohesive, surface, adsorption, reaction)
 * combines with this one; the extraction computes and stores it and saves
 * the choice with the run. Units (prop_units.js): a preset at the top sets
 * every row's unit (Hartree atomic units, eV/Å, kJ/mol, as stored) and the
 * normalization of the extensive ones (total, per atom, per formula unit); a
 * row's Unit cell picks its own until the preset changes again (Normalize
 * rescales it and keeps its unit). A quantity the
 * database holds in several units (E_D3 in Hartree and eV) is one row.
 * Display only. Server: mace/gui/properties_routes.py;
 * the keys: mace/properties (docs/properties.md). Loaded the first time the
 * tab is shown.
 * Views (a run of a code whose record declares property kinds: the payload's
 * ``views``, mace/properties/registry.views_for): a strip of view chips above
 * the rows; Series draws each stored series row (a property_blobs JSON curve)
 * with js/plotkit.js, Isotherm point the run's single-value rows, Thermo an MD
 * run's thermo view and frame player (results/thermo.js), Frames the frame
 * player alone (a Quantum ESPRESSO or LAMMPS run that is not a stored single
 * point or MD run: properties/frames says what it holds). ``views``
 * null (a CRYSTAL run): the tab as before. Series is not offered when the
 * Thermo view draws every series the run stores (U-100). The tool bar
 * (Filter, the units, Copy, CSV, JSON, Add Reference…, Extract Again) is one
 * component: the Database's Calculation page mounts it on its Results
 * (``tools``, ``bindTools``; U-102). */
import { loadCss } from "./lazy_util.js";
import { dialog } from "../ui.js";
import * as PU from "./prop_units.js";
import * as T from "./prop_table.js";
import * as PK from "../plotkit.js";
import { themed, accent } from "./mx_util.js";

const css = () => Promise.all([loadCss(import.meta.url, "../../css/analysis.css"), loadCss(import.meta.url, "../../css/analysis_results.css"),
  loadCss(import.meta.url, "../../css/properties.css")]);
let ui = null;          // { H, host, scope, filter, cache: Map(path -> entry), busy, units, shown, view }
let thermo = null;      // results/thermo.js once the Thermo view was shown

/* The unit preset, normalization and each row's own unit, kept in this browser (profile.js LOCAL_ONLY). */
const UKEY = "mace.gui.propunits.v1";
function loadUnits() {
  const st = { preset: "stored", norm: "total", over: {} };
  try {
    const s = JSON.parse(localStorage.getItem(UKEY) || "null");
    if (s && typeof s === "object") {
      if (typeof s.preset === "string") st.preset = s.preset;
      if (PU.NORMS[s.norm]) st.norm = s.norm;
      if (s.over && typeof s.over === "object") st.over = s.over;
    }
  } catch (err) { /* private window, blocked storage: the defaults */ }
  return st;
}
function saveUnits() {
  try { localStorage.setItem(UKEY, JSON.stringify(ui.units)); } catch (err) { /* private window */ }
}

const base = (p) => String(p || "").split("/").pop();
const stem = (t) => String(t || "run").replace(/\.[A-Za-z0-9]+$/, "").replace(/[^A-Za-z0-9._-]+/g, "_");

function download(name, text, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url; a.download = name; a.hidden = true;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
/** A label's markup (<sub>, <sup>, from the registry) kept, everything else escaped. */
function labelHtml(esc, label) {
  return esc(label || "").replace(/&lt;(\/?)(sub|sup)&gt;/g, "<$1$2>");
}
function csvCell(v) {
  const s = v == null ? "" : String(v);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}
/* The code that wrote a row, as `mace analyze --list-properties` names it (round 73): each code's reader stores its
 * rows under its own extractor script, <code>_property_extractor.py; its product name from setup/codes. */
let codeNames = null;
function loadCodeNames(H) {
  if (codeNames) return;
  codeNames = {};
  H.api("setup/codes").then((r) => {
    for (const c of r.codes || []) codeNames[c.name] = c.product_name || c.label || c.name;
    later();
  }).catch(() => {});
}
/* The run strip's code: its product name with the run's version, as the Database names it (mace.codes
 * CodeEntry.version_label): a product named by its family and release ("CRYSTAL23") takes the run's release
 * ("17 v1.0.2" -> "CRYSTAL17 v1.0.2"), another is followed by it ("Quantum ESPRESSO 7.4.1"). */
function codeWords(r) {
  const product = (codeNames && codeNames[r.code]) || r.label || r.code, v = String(r.version || "").trim();
  if (!v) return product;
  const [release, ...rest] = v.split(" "), more = rest.join(" ").trim();
  const numbered = !!r.label && product.startsWith(r.label) && /^\d+$/.test(product.slice(r.label.length));
  return numbered && /^\d+$/.test(release) ? `${r.label}${release}${more ? ` ${more}` : ""}` : `${product} ${v}`;
}
const codeOf = (r) => { const m = /^([a-z0-9]+)_property_extractor\.py$/.exec(r.script || ""); return (m && codeNames[m[1]]) || ""; };

/** Show the tab in ``host`` (the shell calls it when the tab is shown and when the document changes). */
export async function show(H, host) {
  await css();
  if (!ui) {
    ui = { H, host, scope: "run", filter: "", cache: new Map(), busy: null, units: loadUnits(), shown: [], view: "properties" };
    document.addEventListener("mace-doc-switch", () => {
      requestAnimationFrame(() => { if (ui.host.classList.contains("active")) render(); });
    });
  }
  ui.H = H; ui.host = host;
  loadCodeNames(H);
  render();
}
/** Forget what was read (a database update, an extraction): the next render asks again. */
export function invalidate(path = null) {
  if (!ui) return;
  if (path) ui.cache.delete(path); else ui.cache.clear();
  if (thermo) thermo.invalidate(path);
  if (ui.host && ui.host.classList.contains("active")) render();
}
/** The rows shown (tests and the parity check), with the unit state and each row's value and unit as shown. */
export function state() {
  if (!ui) return null;
  const e = ui.cache.get(keyOf(currentPath()));
  if (!e) return null;
  const cat = catalogOf(e);
  return { ...e, units: ui.units, rows: shownRows(e).map((r) => {
    const ch = PU.chosen(r, cat, ui.units), s = PU.shown(r, cat, ch);
    return { ...r, shown_value: s.value, shown_text: s.text, shown_unit: s.unit, choice: `${ch.unit}|${ch.norm}` };
  }) };
}
/** The unit catalog of an entry (mace/properties/units.catalog, with the rows). */
function catalogOf(e) {
  return (e.state === "db" ? e.data && e.data.units : e.computed && e.computed.units) || null;
}

function currentPath() {
  const S = ui.H.shell(), d = S.activeDoc();
  return d ? ui.H.docPathOf(d) : null;
}
function keyOf(path) { return `${path}|${ui.scope}`; }

function load(path) {
  const k = keyOf(path);
  let e = ui.cache.get(k);
  if (e) return e;
  e = { path, state: "loading", data: null, computed: null, error: null, computing: false };
  ui.cache.set(k, e);
  const q = new URLSearchParams({ path, scope: ui.scope });
  const hint = ui.H.openDbPath();
  if (hint) q.set("db", hint);
  ui.H.api("properties/run?" + q).then((data) => {
    e.data = data; e.state = data.state;
    // a run of another code shows only what its database holds (the extractor reads CRYSTAL outputs)
    if ((data.state === "not-in-db" || data.state === "no-db") && !data.code) compute(e);
    later();
  }).catch((err) => { e.state = "error"; e.error = err.message; later(); });
  return e;
}
function compute(e) {
  if (e.computing || e.computed) return;
  e.computing = true;
  ui.H.apiTask("properties/compute?" + new URLSearchParams({ path: e.path }), undefined, null, { get: true })
    .then((r) => { e.computed = r; })
    .catch((err) => { e.computeError = err.message; })
    .finally(() => { e.computing = false; later(); });
}
let frame = 0;
function later() { cancelAnimationFrame(frame); frame = requestAnimationFrame(() => { if (ui.host.classList.contains("active")) render(); }); }

function shownRows(e) {
  // a key of a quantity also stored in another unit is shown by that one's row (merged_into)
  const src = (e.state === "db" ? (e.data.rows || []) : ((e.computed && e.computed.rows) || [])).filter((r) => !r.merged_into);
  const rows = T.filterRows(src, ui.filter);
  // the rows come in the one order of every surface (mace/properties/display.rows_sorted, each row's ``order``); all
  // runs of a material are grouped by run type and code, each group's rows in that order
  if (!(e.state === "db" && ui.scope === "material")) return rows;
  return [...rows].sort((a, b) => String(a.calc_type || "").localeCompare(String(b.calc_type || "")) ||
    String(a.script || "").localeCompare(String(b.script || "")));
}

/* ---------------------------------------------------------------- render */
function render() {
  const { H, host } = ui, esc = H.esc, S = H.shell();
  const d = S.activeDoc();
  const path = d ? H.docPathOf(d) : null;
  if (!path) {
    host.innerHTML = `<p class="empty-note">Open a CRYSTAL output (or a plot, spectrum, volume or deck a run wrote) to see its properties.</p>`;
    return;
  }
  const e = load(path);
  const keep = host.querySelector(".prp-body") ? host.querySelector(".prp-body").scrollTop : 0;
  const filterFocused = document.activeElement && document.activeElement.classList.contains("prp-filter");
  const data = e.data || {};
  const chip = (k, t) => `<button type="button" class="anr-scope" role="tab" data-scope="${k}" aria-selected="${ui.scope === k}">${esc(t)}</button>`;
  const mat = data.calc && data.calc.material_id;
  const rows = e.state === "loading" || e.state === "error" ? [] : shownRows(e);
  const tb = ctx(e);
  let where = "";
  if (e.state === "db") {
    const c = data.calc;
    where = `<span class="prp-where">${esc(base(data.run))} · ${esc(c.calc_type || "")} · ${esc(c.calc_id)} · <span title="${esc(data.db)}">${esc(base(data.db))}</span></span>`;
  } else if (data.run) where = `<span class="prp-where">${esc(base(data.run))}</span>`;
  host.innerHTML = `<div class="prp">
    <div class="anr-bar prp-bar" role="tablist" aria-label="Properties of">
      ${chip("run", "This run")}${mat ? chip("material", `All runs of ${mat}`) : ""}${where}
      ${tools(tb)}</div>
    ${viewStrip(data)}
    ${runStrip(data, esc)}
    ${banner(e)}
    <div class="prp-body">${viewBody(rows, e)}${footer(e)}</div></div>`;
  host.querySelectorAll(".anr-scope[data-scope]").forEach((b) => b.addEventListener("click", () => { ui.scope = b.dataset.scope; render(); }));
  host.querySelectorAll("[data-final]").forEach((b) => b.addEventListener("click", () => H.openPath(b.dataset.final)));
  host.querySelectorAll("[data-pview]").forEach((b) => b.addEventListener("click", () => { ui.view = b.dataset.pview; render(); }));
  if (viewOf(data) === "series") drawSeries(e);
  if (viewOf(data) === "thermo") drawThermo(e);
  if (viewOf(data) === "frames") drawFrames(e);
  bindTools(host, tb, { filter: (v) => { ui.filter = v; render(); } });
  const fi = host.querySelector(".prp-filter");
  if (filterFocused) { fi.focus(); fi.setSelectionRange(fi.value.length, fi.value.length); }
  host.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => view(e, b.dataset.view, b.dataset.calc)));
  host.querySelectorAll("[data-addref]").forEach((b) => b.addEventListener("click", () => picker(tb, b.dataset.addref)));
  host.querySelectorAll("select[data-u]").forEach((sel) => sel.addEventListener("change", () => {
    PU.setTop(ui.units, sel.dataset.u, sel.value);
    saveUnits();
    applyUnits(e);
  }));
  host.querySelectorAll("select.prp-usel").forEach((sel) => sel.addEventListener("change", () => {
    const r = ui.shown[Number(sel.closest("tr").dataset.i)];
    ui.units.over[r.name] = sel.value;
    saveUnits();
    host.querySelectorAll("tr[data-i]").forEach((tr) => { if (tr.dataset.name === r.name) updateRow(tr, catalogOf(e)); });
  }));
  const body = host.querySelector(".prp-body");
  if (body && keep) body.scrollTop = keep;
}

function banner(e) {
  const esc = ui.H.esc, data = e.data || {};
  const box = (cls, html) => `<div class="prp-banner ${cls}" role="status">${html}</div>`;
  if (e.state === "loading") return box("busy", "Reading the database…");
  if (e.state === "error") return box("err", `Properties: ${esc(e.error)}`);
  if (e.state === "no-run") return box("", `No run found for ${esc(base(data.path))}: the Properties tab shows CRYSTAL outputs and the files a run wrote.`);
  // a run that did not complete: its status, error class and reason as its row records them
  const c = e.state === "db" ? data.calc : null;
  if (c && c.status && c.status !== "completed" && (c.error_type || c.error_message)) {
    return box("warn", `<b>${esc(c.status[0].toUpperCase() + c.status.slice(1))}${c.error_type ? ` (${esc(c.error_type)})` : ""}:</b> ${esc(c.error_message || "no reason recorded")}`);
  }
  const computedNote = e.computing ? " Computing its values from the run…" : e.computeError ? ` Computing from the run failed: ${esc(e.computeError)}` :
    e.computed ? " Shown: its values computed from the run now (the extractor and the derived properties); nothing is stored." : "";
  if (data.code && (e.state === "not-in-db" || e.state === "no-db")) {
    return box("warn", `<b>Not in the database:</b> ${esc(base(data.run))} has no rows${data.db ? ` in ${esc(data.db)}` : ""}.`);
  }
  if (e.state === "not-in-db") {
    const u = data.untracked && data.untracked.rows ? ` (${data.untracked.rows} untracked rows of ${esc(data.untracked.material_id)} are not tied to this run)` : "";
    return box("warn", `<b>Not in the database yet:</b> ${esc(base(data.run))} has no rows in ${esc(data.db)}${u}.${computedNote}
      <button type="button" class="tb-btn-text primary" data-a="extract"${ui.busy ? " disabled" : ""} title="${esc(data.extract.command)}">Extract</button>
      <code class="anr-cli">${esc(data.extract.command)}</code>`);
  }
  if (e.state === "no-db") {
    return box("warn", `<b>No database</b> for ${esc(base(data.run))} (no materials.db in its folder or above, inside the served folder).${computedNote}
      <button type="button" class="tb-btn-text" data-a="create" title="Create or Update Database from ${esc(data.folder || "the served folder")}">Create Database…</button>`);
  }
  if (e.state === "db" && data.missing && data.missing.length) {
    return box("info", `${data.missing.map(esc).join(", ")} ${data.missing.length === 1 ? "is" : "are"} not in the database for this run yet (it was extracted before ${data.missing.length === 1 ? "it" : "they"} existed or changed).
      <button type="button" class="tb-btn-text" data-a="extract"${ui.busy ? " disabled" : ""}>Extract Again</button>`);
  }
  if (ui.busy) return box("busy", esc(ui.busy));
  return "";
}

/* ---------------------------------------------------------------- another code's run (its row's settings) */
/** The run strip (``run_info``, read from the run's calculations row): for another code's run the code and
 * version, the method, the net charge (neutral when none is recorded) and the run's notes, and Open Final Structure
 * (grayed with the extract command until the run is extracted); for any run whose row has a hand-off record (its
 * geometry came from another run) the record's lines, the same lines as `mace workflow --status`. */
function runStrip(data, esc) {
  const r = data && data.run_info;
  if (!r) return "";
  const handoff = (r.handoff || []).map((n) => `<li>${esc(n)}</li>`).join("");
  const hand = handoff ? `<div class="prp-run-handoff"><span class="prp-run-k">Hand-off</span><ul>${handoff}</ul></div>` : "";
  if (!r.code) return hand ? `<div class="prp-run" role="group" aria-label="Run settings">${hand}</div>` : "";
  const charge = r.charge === null || r.charge === undefined || r.charge === 0 ? "neutral" : `${r.charge > 0 ? "+" : ""}${r.charge} e`;
  const item = (k, v) => `<span class="prp-run-item"><span class="prp-run-k">${esc(k)}</span> ${esc(v)}</span>`;
  const why = `Extract the run first: ${data.extract ? data.extract.command : ""}`;
  const open = r.final ? `<button type="button" class="tb-btn-text" data-final="${esc(r.final)}">Open Final Structure</button>`
    : `<button type="button" class="tb-btn-text" disabled aria-disabled="true" title="${esc(why)}">Open Final Structure</button>`;
  const notes = (r.notes || []).map((n) => `<li>${esc(n)}</li>`).join("");
  return `<div class="prp-run" role="group" aria-label="Run settings">${item("Code", codeWords(r))}`
    + `${r.method ? item("Method", r.method) : ""}${item("Net charge", charge)}${open}`
    + `${notes ? `<ul class="prp-run-notes">${notes}</ul>` : ""}${hand}</div>`;
}

/* ---------------------------------------------------------------- views (by property kind) */
const VIEW_LABEL = { properties: "Properties", series: "Series", isotherm: "Isotherm point", thermo: "Thermo", frames: "Frames" };
/** The run's views: the payload's, and Frames (the frame player) for a Quantum ESPRESSO or LAMMPS run that may hold
 * several geometries: not a stored single point, nor a stored MD run (its Thermo view has the player). The frames
 * route answers what the run holds (its steps, or why there are none to play). */
function viewsOf(data) {
  const all = data && data.views;
  if (!all || !all.length) return all;
  // Series is not offered when the Thermo view draws every series the run stores (an MD run's thermo series)
  const v = all.includes("thermo") && thermoCovers(data) ? all.filter((k) => k !== "series") : all;
  const ct = data.calc && data.calc.calc_type;
  const frames = (data.code === "qe" || data.code === "lammps") && ct !== "SP" && !(ct === "MD" && v.includes("thermo"));
  return frames && !v.includes("frames") ? [...v, "frames"] : v;
}
/** The series the Thermo view draws (results/thermo.js, mace/plotting/thermo.py BLOB). */
const THERMO_SERIES = "md_thermo_series";
/** Whether the Thermo view covers the run: it stores a series, and every series it stores is the thermo series. */
function thermoCovers(data) {
  const ser = seriesRows((data.rows || []).filter((r) => !r.merged_into));
  return ser.length > 0 && ser.every((r) => r.name === THERMO_SERIES);
}
/** The view shown: the one picked when the run has it, else its first (null: the run has no views). */
function viewOf(data) {
  const v = viewsOf(data);
  if (!v || !v.length) return null;
  return v.includes(ui.view) ? ui.view : v[0];
}
function viewStrip(data) {
  const esc = ui.H.esc, cur = viewOf(data);
  if (!cur) return "";
  return `<div class="anr-bar prp-views" role="tablist" aria-label="Views">${viewsOf(data).map((k) =>
    `<button type="button" class="anr-scope" role="tab" data-pview="${esc(k)}" aria-selected="${k === cur}">${esc(VIEW_LABEL[k] || k)}</button>`).join("")}</div>`;
}
function viewBody(rows, e) {
  const esc = ui.H.esc, v = viewOf(e.data);
  if (v === "thermo") return `<div class="thm-host"></div>`;
  if (v === "frames") return `<div class="thm-host frm-host"></div>`;
  if (v === "series") {
    const ss = seriesRows(rows);
    return ss.length ? `<div class="prp-series">${ss.map((r, i) => `<section class="prp-ser" data-ser="${i}" data-name="${esc(r.name)}"></section>`).join("")}</div>`
      : `<p class="empty-note">No series is stored for this run.</p>`;
  }
  if (v === "isotherm") {
    const pts = rows.filter((r) => !r.json);
    return pts.length ? table(pts, e) : `<p class="empty-note">No isotherm point is stored for this run.</p>`;
  }
  return rows.length ? table(rows, e) : "";
}
/* A series key's axis title with real sub/superscripts; a key that ends in a unit gets it in parentheses. */
const SERIES_LABEL = { time_ps: "t (ps)", potential_energy_ev: "E<sub>pot</sub> (eV)", kinetic_energy_ev: "E<sub>kin</sub> (eV)",
  total_energy_ev: "E<sub>tot</sub> (eV)", temperature_k: "T (K)", pressure_bar: "P (bar)", volume_ang3: "V (Å<sup>3</sup>)",
  energy_ev: "E<sub>tot</sub> (eV)", volume_a3: "V (Å<sup>3</sup>)", density_g_cm3: "ρ (g/cm<sup>3</sup>)", pressure_gpa: "P (GPa)" };
const UNIT_TAIL = [["_ev", "eV"], ["_ps", "ps"], ["_fs", "fs"], ["_k", "K"], ["_bar", "bar"], ["_kpa", "kPa"], ["_gpa", "GPa"], ["_ang3", "Å<sup>3</sup>"]];
function seriesLabel(k) {
  if (SERIES_LABEL[k]) return SERIES_LABEL[k];
  const t = UNIT_TAIL.find(([s]) => k.endsWith(s));
  const name = (t ? k.slice(0, -t[0].length) : k).replace(/_/g, " ");
  return t ? `${name} (${t[1]})` : name;
}
/** The curves of a stored series value, [{x, y, xLabel, yLabel, key}]: a summary ({time_ps: [...], series: {name: [...]}}),
 * a curve ({x, y}) or a list of numbers (by step); [] for anything else. */
function curvesOf(r) {
  let v = r.value;
  // a key the extractor does not know comes as its stored JSON text
  if (typeof v === "string") { try { v = JSON.parse(v); } catch (err) { return []; } }
  const nums = (a) => Array.isArray(a) && a.length > 0 && a.every((x) => typeof x === "number");
  if (nums(v)) return [{ x: v.map((_, i) => i + 1), y: v, xLabel: "Step", yLabel: r.label || r.name, key: r.name }];
  if (!v || typeof v !== "object") return [];
  if (nums(v.x) && nums(v.y)) return [{ x: v.x, y: v.y, xLabel: v.x_label || "x", yLabel: v.y_label || r.label || r.name, key: r.name }];
  const xk = Object.keys(v).find((k) => k !== "series" && nums(v[k]));
  if (!xk || !v.series || typeof v.series !== "object") return [];
  return Object.entries(v.series).filter(([, y]) => nums(y) && y.length === v[xk].length)
    .map(([k, y]) => ({ x: v[xk], y, xLabel: seriesLabel(xk), yLabel: seriesLabel(k), key: k }));
}
/** Whether a stored JSON value holds a series: a list of numbers, a curve ({x, y}), a summary ({<x>: [...], series}) or
 * named number lists (a QHA table); a value not read yet counts (it is read, then judged). */
function seriesShaped(r) {
  let v = r.value;
  if (v == null) return true;
  if (typeof v === "string") { try { v = JSON.parse(v); } catch (err) { return false; } }
  const nums = (a) => Array.isArray(a) && a.length > 0 && a.every((x) => typeof x === "number");
  if (nums(v)) return true;
  if (!v || typeof v !== "object" || Array.isArray(v)) return false;
  if (v.series && typeof v.series === "object") return true;
  return Object.values(v).filter(nums).length >= 2;
}
/** The Series view's rows: the stored JSON rows that are series (not a force list, a type map or the provenance). */
function seriesRows(rows) { return rows.filter((r) => r.json && seriesShaped(r)); }
/** The Thermo view (results/thermo.js, loaded the first time it is shown): the server's view model of the run. */
async function drawThermo(e) {
  const host = ui.host.querySelector(".thm-host");
  if (!host) return;
  // the tab's Units, Normalize and Filter act on the property rows, which the Thermo view does not show
  ui.host.querySelectorAll(".prp-bar .prp-filter, .prp-bar .prp-units").forEach((x) => { x.style.display = "none"; });
  thermo = await import("../results/thermo.js");
  if (host.isConnected) thermo.draw(ui.H, host, { path: e.path, db: ui.H.openDbPath() });
}
/** The Frames view: the frame player of results/thermo.js alone, on the frames properties/frames reads. */
async function drawFrames(e) {
  const host = ui.host.querySelector(".frm-host");
  if (!host) return;
  // as on the Thermo view: the tab's Units, Normalize and Filter act on property rows this view does not show
  ui.host.querySelectorAll(".prp-bar .prp-filter, .prp-bar .prp-units").forEach((x) => { x.style.display = "none"; });
  thermo = await import("../results/thermo.js");
  if (host.isConnected) thermo.drawFrames(ui.H, host, { path: e.path, db: ui.H.openDbPath() });
}
function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = name; a.hidden = true;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
/** The Series view: one plot per curve of each series row, plotkit's toolbar on each (Log Y, Export). A value too
 * large to come with the rows is read once (properties/value) and the view drawn again. */
async function drawSeries(e) {
  const { H } = ui, esc = H.esc;
  const rows = seriesRows(shownRows(e));
  const todo = [];
  ui.host.querySelectorAll(".prp-ser").forEach((sec) => {
    const r = rows[Number(sec.dataset.ser)];
    if (!r) return;
    if (r.value == null && e.state === "db" && !r.fetched) {
      r.fetched = true;
      H.api("properties/value?" + new URLSearchParams({ db: e.data.db, calc: r.calc_id || "", name: r.name }))
        .then((x) => { r.value = x.value; }).catch(() => {}).finally(later);
    }
    const cs = curvesOf(r);
    sec.innerHTML = `<h4 class="prp-ser-h"><span class="prp-label">${labelHtml(esc, r.label)}</span></h4>` +
      (cs.length ? cs.map((c, i) => `<div class="prp-ser-plot"><div class="prp-ser-acts" data-c="${i}"></div>
        <div class="prp-ser-chart" data-c="${i}" data-key="${esc(c.key)}" style="width: 100%; height: 240px" aria-label="${esc(c.key)}"></div></div>`).join("")
        : `<p class="empty-note">${r.value == null ? "Reading the series…" : "Not a series the tab can draw."}</p>`);
    cs.forEach((c, i) => todo.push({ r, c, el: sec.querySelector(`.prp-ser-chart[data-c="${i}"]`), acts: sec.querySelector(`.prp-ser-acts[data-c="${i}"]`) }));
  });
  if (!todo.length) return;
  await H.M().loadPlotly();
  if (!window.Plotly) return;
  const plain = (s) => String(s).replace(/<\/?(sub|sup)>/g, "");
  for (const t of todo) {
    if (!t.el.isConnected) continue;
    const opts = { ylog: false };
    const draw = () => window.Plotly.react(t.el, [{ x: t.c.x, y: t.c.y, mode: "lines", line: { color: accent(), width: 1.5 } }],
      themed({ xaxis: { title: { text: t.c.xLabel } }, yaxis: { title: { text: t.c.yLabel }, type: opts.ylog ? "log" : "linear" } }),
      { displaylogo: false, responsive: true });
    await draw();
    const name = `${stem(base(e.data.run))}_${t.c.key}`;
    const image = async (format) => {
      const url = await window.Plotly.toImage(t.el, { format, width: t.el.clientWidth, height: t.el.clientHeight });
      saveBlob(PK.dataUrlBlob(url), `${name}.${format}`);
    };
    PK.attach(t.acts, { name, host: t.el, features: { logY: true, range: false, width: false },
      get: () => opts, set: (patch) => { Object.assign(opts, patch); draw(); },
      table: () => ({ columns: [plain(t.c.xLabel), plain(t.c.yLabel)], rows: t.c.x.map((x, i) => [x, t.c.y[i]]) }),
      axes: () => ({ x: plain(t.c.xLabel), y: plain(t.c.yLabel) }),
      png: () => image("png"), svg: () => image("svg"),
      resetZoom: () => window.Plotly.relayout(t.el, { "xaxis.autorange": true, "yaxis.autorange": true }) },
    { toast: H.toast, download: saveBlob, icon: H.icon });
  }
}

/* ---------------------------------------------------------------- the table (lazy/prop_table.js, one renderer) */
function source(r) { return T.source(r); }
/** Update one row's value and unit in place (nothing else is drawn again). */
function updateRow(tr, cat) { T.updateRow(tr, ui.shown[Number(tr.dataset.i)], cat, ui.units); }
/** The preset or the normalization changed: every row's value and unit, in place. */
function applyUnits(e) {
  const cat = catalogOf(e);
  ui.host.querySelectorAll(".prp-table tr[data-i]").forEach((tr) => updateRow(tr, cat));
}
function table(rows, e) {
  const scope = e.state === "db" && ui.scope === "material";
  ui.shown = rows;
  // all runs of a material: each group under its code and run type ("CRYSTAL23 · OPT · Energy")
  return T.table(ui.H.esc, rows, { cat: catalogOf(e), units: ui.units,
    group: (r) => (scope ? [codeOf(r), r.calc_type || "?", r.group].filter(Boolean).join(" · ") : r.group) });
}
function footer(e) {
  const esc = ui.H.esc;
  const der = (e.state === "db" ? e.data.derived : e.computed && e.computed.derived) || [];
  if (!der.length) return "";
  const add = (x) => e.state === "db" && x.references && x.references.length
    ? ` <button type="button" class="tb-btn-text prp-addref" data-addref="${esc(x.name)}"${ui.busy ? " disabled" : ""}>Add Reference…</button>` : "";
  const item = (x) => `<li data-derived="${esc(x.name)}"><code>${esc(x.name)}</code> <span class="prp-st prp-st-${esc(String(x.status || "").split(" ")[0])}">${esc(x.status)}</span>` +
    (x.reason ? `: ${esc(x.reason)}` : "") + (x.inputs && x.inputs.length > 1 ? ` <span class="insp-hint">(${esc(x.inputs.slice(1).join(", "))})</span>` : "") + add(x) + "</li>";
  const cli = e.state === "db" && e.data.calc ? `<code class="anr-cli">mace database --action properties --material-id ${esc(e.data.calc.material_id)} --from-calc ${esc(e.data.calc.calc_type || "")}</code>` : "";
  return `<div class="prp-foot"><p class="anr-note">Derived properties of this run (mace/properties; docs/properties.md):</p><ul class="prp-derived">${der.map(item).join("")}</ul>${cli}</div>`;
}

/* ---------------------------------------------------------------- the tool bar (one component, U-102) */
/** This tab's context of the tool bar for the entry ``e``. */
function ctx(e) {
  const data = e.data || {};
  return { H: ui.H, data, state: e.state, computed: e.computed, path: e.path, rows: () => shownRows(e), cat: catalogOf(e),
    units: ui.units, filter: ui.filter, busy: ui.busy,
    query: new URLSearchParams({ path: e.path, scope: "run", ...(data.db ? { db: data.db } : {}) }).toString(),
    setBusy: (t) => { ui.busy = t; render(); },
    done: () => { ui.busy = null; for (const k of [...ui.cache.keys()]) if (k.startsWith(`${e.path}|`)) ui.cache.delete(k); render(); } };
}
/** The tool bar of a run's property rows: Filter, the units, Copy, CSV, JSON, Add Reference…, Extract Again; this
 * tab and the Database's Calculation page mount it. ``c``: {H, data (the properties/run payload), state, computed,
 * path, rows() (the rows shown), cat, units, filter, busy, query (properties/run's query of this run), setBusy(text),
 * done(), keys (the Keys switch: undefined for none)}. A run whose output is not in this folder: Add Reference… and
 * Extract Again grayed with the reason. */
export function tools(c) {
  const esc = c.H.esc, data = c.data || {}, rows = c.rows();
  const btn = (a, label, tip, off) => `<button type="button" class="tb-btn-text" data-a="${a}" title="${esc(tip)}"${off ? " disabled" : ""}>${esc(label)}</button>`;
  const gone = c.state === "db" && !data.run ? "The output file is not in this folder." : "";
  const keys = c.keys === undefined ? "" : `<label class="prp-keys" title="Show each row's database key under its label"><input type="checkbox" data-keys${c.keys ? " checked" : ""}> Keys</label>`;
  return `<input type="search" class="field prp-filter" placeholder="Filter" aria-label="Filter properties" value="${esc(c.filter)}">
      ${T.unitBar(esc, rows, c.cat, c.units)}${keys}
      <span class="anr-acts">
        ${btn("copy", "Copy", "Copy the rows shown (tab-separated: label, value, unit, key, source)", !rows.length)}
        ${btn("csv", "CSV", "Download the rows shown (.csv)", !rows.length)}
        ${btn("json", "JSON", "Download the rows shown with their provenance (.json)", !rows.length)}
        ${c.state === "db" && refProps(c).length ? btn("addref", "Add Reference…", gone || "Choose the runs a reference energy (formation, cohesive, surface, adsorption, reaction) combines with this one", c.busy || gone) : ""}
        ${c.state === "db" && !data.code ? btn("extract", "Extract Again", gone || `Extract ${base(data.run)} into ${base(data.db)} again: ${data.extract ? data.extract.command : ""}`, c.busy || gone) : ""}
      </span>`;
}
/** The tool bar's actions, and any other [data-a] button inside ``root`` (the banner's Extract); ``on``: {filter(text),
 * keys(on)}. */
export function bindTools(root, c, on) {
  root.querySelectorAll("[data-a]").forEach((b) => b.addEventListener("click", () => act(b.dataset.a, c, b)));
  const fi = root.querySelector(".prp-filter");
  if (fi && on.filter) fi.addEventListener("input", () => on.filter(fi.value));
  const k = root.querySelector("input[data-keys]");
  if (k && on.keys) k.addEventListener("change", () => on.keys(k.checked));
}
/** The clipboard: the shell's (the Properties tab), else the same steps here (the Database view). */
function copy(H, text, done) {
  if (H.copyText) return H.copyText(text, done);
  window.__maceLastCopy = text;
  return PK.copyText(text).then(() => H.toast(done, "success"));
}
/** A task route: the shell's (its progress in the Tasks list), else one request that waits for the result. */
async function task(H, path, body) {
  if (H.apiTask) return H.apiTask(path, body);
  const r = await H.api(path, { body: { ...body, wait: 600 } });
  if (r && r.detached) throw new Error("still running after 10 minutes; its result is in the Tasks list");
  return r;
}
/** The rows shown, each in the unit shown (value, unit), with the stored value and unit beside it. */
function exportRows(c) {
  const cat = c.cat;
  return c.rows().map((r) => {
    const ch = PU.chosen(r, cat, c.units), s = PU.shown(r, cat, ch);
    return { calc_type: r.calc_type, group: r.group, label: r.label_plain, name: r.name, also: (r.also || []).join(" "),
      value: s.value, unit: s.unit, normalization: s.stored ? "" : ch.norm === "total" ? "" : `per ${ch.norm}`,
      stored_value: r.value, stored_unit: r.unit_text || "", file: r.file, extractor: r.script, derived: r.derived, version: r.version,
      extracted_at: r.extracted_at, calc_id: r.calc_id, material_id: r.material_id, inputs: r.inputs || null, note: r.note || null };
  });
}
function csvText(rows) {
  const cols = ["calc_type", "group", "label", "name", "also", "value", "unit", "normalization", "stored_value", "stored_unit", "file", "extractor",
    "derived", "version", "extracted_at", "calc_id", "material_id"];
  return [cols.join(","), ...rows.map((r) => cols.map((c) => csvCell((c === "value" || c === "stored_value") && r[c] !== null && typeof r[c] === "object" ? JSON.stringify(r[c]) : r[c])).join(","))].join("\n") + "\n";
}
async function act(a, c, b) {
  const { H } = c, data = c.data || {};
  const name = stem(base(data.run || c.path));
  if (a === "copy") {
    const rows = c.rows(), cat = c.cat;
    copy(H, rows.map((r) => {
      const s = PU.shown(r, cat, PU.chosen(r, cat, c.units));
      return [r.label_plain, r.json ? (r.value != null ? JSON.stringify(r.value) : r.display) : s.text, s.unit, [r.name, ...(r.also || [])].join(" "), source(r)].join("\t");
    }).join("\n"), `Copied ${rows.length} properties`);
  } else if (a === "csv") download(`${name}_properties.csv`, csvText(exportRows(c)), "text/csv");
  else if (a === "json") {
    const doc = { run: data.run || null, database: data.db || null, state: c.state, calc: data.calc || (c.computed && c.computed.calc) || null,
      units: { preset: c.units.preset, normalization: c.units.norm, rows: c.units.over },
      provenance: data.provenance || null, derived: (c.state === "db" ? data.derived : c.computed && c.computed.derived) || [], properties: exportRows(c) };
    download(`${name}_properties.json`, JSON.stringify(doc, null, 1), "application/json");
  } else if (a === "create") H.dbBuild({ folder: data.folder || "" });
  else if (a === "extract") extract(c, b);
  else if (a === "addref") picker(c, (refProps(c)[0] || {}).name);
}
/** The derived properties of the run that combine it with other runs (the reference energies). */
function refProps(c) {
  return ((c.state === "db" ? c.data && c.data.derived : null) || []).filter((x) => x.references && x.references.length);
}
async function extract(c) {
  const { H } = c, data = c.data || {};
  if (!data.db || !data.run) return;
  c.setBusy(`Extracting ${base(data.run)} into ${base(data.db)}…`);
  try {
    const res = await task(H, "properties/extract", { path: data.run, db: data.db, wait: 0 });
    H.toast(`Extracted ${base(data.run)} into ${base(data.db)}`, "success");
    for (const n of (res && res.notes) || []) H.toast(n, "warning");          // filed as a second material: why, and what to do
    document.dispatchEvent(new CustomEvent("mace-db-changed", { detail: { db: data.db } }));
  } catch (err) {
    if (!(err && (err.state === "canceled" || (err.data && err.data.canceled)))) H.toast(`Extract: ${err.message}`, "error");
  } finally {
    c.done();
  }
}
async function view(e, name, calc) {
  const { H } = ui;
  let value;
  const rows = e.state === "db" ? e.data.rows : (e.computed && e.computed.rows) || [];
  const r = rows.find((x) => x.name === name && String(x.calc_id || "") === String(calc || ""));
  if (r && r.value != null) value = r.value;
  else if (e.state === "db") {
    try {
      value = (await H.api("properties/value?" + new URLSearchParams({ db: e.data.db, calc, name }))).value;
    } catch (err) { H.toast(`${name}: ${err.message}`, "error"); return; }
  }
  H.showText(`${name} · ${base((e.data && e.data.run) || e.path)}`, JSON.stringify(value, null, 1));
}

/* ---------------------------------------------------------------- Add Reference… */
const CHECK = { ok: "ok", warn: "warning", refuse: "refused" };
/** The picker: for one reference energy, the runs of the database each of its references may be,
 * with whether each may be combined with this run (the server's check: same functional, basis set,
 * CRYSTAL version, D3/gCP; spin and unknown settings warn). Compute and Save runs the run's
 * extraction with --reference NAME=CALC_ID (the command shown), which stores the property and saves
 * the choice with the run; Use the Database's Choice forgets it (NAME=auto). */
async function picker(c, name) {
  const { H } = c, esc = H.esc, data = c.data || {};
  if (c.state !== "db" || c.busy || !data.run) return;
  let info;
  try {
    info = await H.api("properties/references?" + new URLSearchParams({ path: data.run, db: data.db }));
  } catch (err) { H.toast(`Add Reference: ${err.message}`, "error"); return; }
  if (!info.properties || !info.properties.length) { H.toast("No reference energy applies to this run", "info"); return; }
  const st = { prop: info.properties.find((p) => p.name === name) || info.properties[0], all: false, sel: {} };
  const reset = () => {
    st.sel = {};
    for (const r of st.prop.roles) {
      const m = new Map();
      for (const x of (st.prop.saved[r.name] || st.prop.used[r.name] || [])) if (x.calc_id) m.set(x.calc_id, x.weight != null ? String(x.weight) : "");
      st.sel[r.name] = m;
    }
  };
  reset();
  const dl = dialog({ id: "prp-refs", title: "Add Reference", wide: true, body: `<div class="prp-refs"></div>`,
    foot: `<button type="button" class="tb-btn-text" data-r="auto" title="Forget the saved choice: the extraction looks the references up in the database again">Use the Database's Choice</button>
      <span class="prp-grow"></span><button type="button" class="tb-btn-text" data-r="cancel">Cancel</button>
      <button type="button" class="tb-btn-text primary" data-r="save">Compute and Save</button>` });
  const body = dl.querySelector(".prp-refs");
  const args = (clear) => {
    const out = [];
    for (const r of st.prop.roles) {
      if (clear) { out.push(`--reference ${r.name}=auto`); continue; }
      for (const [cid, w] of st.sel[r.name]) out.push(`--reference ${r.name}=${w && r.weighted ? `${w}*` : ""}${cid}`);
    }
    return out;
  };
  const chosen = () => {
    const refs = {};
    for (const r of st.prop.roles) {
      const v = [...st.sel[r.name]].map(([cid, w]) => (w && r.weighted ? `${w}*${cid}` : cid));
      if (v.length) refs[r.name] = v;
    }
    return refs;
  };
  const roleHtml = (r) => {
    const sel = st.sel[r.name];
    const rank = { ok: 0, warn: 1, refuse: 2 };
    const rows = info.candidates.filter((c) => st.all || sel.has(c.calc_id) || c.fits.includes(r.name))
      .sort((a, b) => (sel.has(b.calc_id) - sel.has(a.calc_id)) || rank[a.check] - rank[b.check]);
    const kind = r.many ? "checkbox" : "radio";
    const tr = (c) => {
      const on = sel.has(c.calc_id), off = c.check === "refuse" && !on;
      const why = (c.reasons || []).join("\n");
      return `<tr data-cid="${esc(c.calc_id)}" class="prp-ref-${c.check}">
        <td><input type="${kind}" name="prp-ref-${esc(r.name)}" data-role="${esc(r.name)}" value="${esc(c.calc_id)}"${on ? " checked" : ""}${off ? " disabled" : ""} aria-label="${esc(c.label)}"></td>
        ${r.weighted ? `<td><input type="number" class="field prp-coef" min="0" step="any" placeholder="auto" data-coef="${esc(r.name)}" data-cid="${esc(c.calc_id)}" value="${esc(sel.get(c.calc_id) || "")}" aria-label="Coefficient of ${esc(c.label)}"${on ? "" : " disabled"}></td>` : ""}
        <td class="prp-ref-run" title="${esc(c.label)}">${esc(c.label)}</td><td>${esc(c.calc_type || "")}</td><td>${esc(c.formula)}</td>
        <td>${c.dim == null ? "" : `${c.dim}D`}</td><td>${esc(c.functional || "?")}</td><td>${esc(c.basis_set || "?")}</td>
        <td class="num">${c.energy_au == null ? "" : Number(c.energy_au).toFixed(6)}</td>
        <td class="prp-ref-check" title="${esc(why)}"><span class="prp-st prp-st-${c.check}">${esc(CHECK[c.check])}</span>${why ? ` <span class="insp-hint">${esc(c.reasons[0])}${c.reasons.length > 1 ? ` (+${c.reasons.length - 1})` : ""}</span>` : ""}</td></tr>`;
    };
    return `<fieldset class="prp-ref-role" data-role="${esc(r.name)}"><legend><b>${esc(r.name)}</b>${r.required ? "" : " (optional)"}: ${esc(r.description)}${r.weighted ? "; a blank coefficient: balanced from the compositions" : ""}</legend>
      ${rows.length ? `<table class="an-table prp-ref-table"><thead><tr><th></th>${r.weighted ? "<th>Coefficient</th>" : ""}<th>Run</th><th>Type</th><th>Formula</th><th>Dim.</th><th>Functional</th><th>Basis set</th><th>E (Ha)</th><th>Check</th></tr></thead>
      <tbody>${rows.map(tr).join("")}</tbody></table>` : `<p class="empty-note">No run of the database fits; Show All Runs lists every one.</p>`}</fieldset>`;
  };
  const draw = () => {
    const p = st.prop;
    body.innerHTML = `<div class="prp-refs-top">
        <label>Property <select class="field" data-prop aria-label="Reference energy">${info.properties.map((x) => `<option value="${esc(x.name)}"${x === p ? " selected" : ""}>${esc(x.name)}</option>`).join("")}</select></label>
        <span class="prp-where">${esc(base(info.run))} · ${esc(info.formula || "?")} · ${esc(info.functional || "?")}, ${esc(info.basis_set || "?")}</span>
        <label class="prp-refs-all"><input type="checkbox" data-all${st.all ? " checked" : ""}> Show All Runs</label></div>
      <p class="anr-note">${esc(p.description)} Now: <b class="prp-ref-status">${esc(p.status)}</b>${p.reason ? `: ${esc(p.reason)}` : ""}</p>
      ${p.roles.map(roleHtml).join("")}
      <code class="anr-cli prp-refs-cli">${esc([info.command, ...args(false)].join(" "))}</code>`;
    body.querySelector("[data-prop]").addEventListener("change", (ev) => { st.prop = info.properties.find((x) => x.name === ev.target.value); reset(); draw(); });
    body.querySelector("[data-all]").addEventListener("change", (ev) => { st.all = ev.target.checked; draw(); });
    body.querySelectorAll("input[data-role]").forEach((inp) => inp.addEventListener("change", () => {
      const m = st.sel[inp.dataset.role], role = st.prop.roles.find((x) => x.name === inp.dataset.role);
      if (!role.many) m.clear();
      if (inp.checked) m.set(inp.value, m.get(inp.value) || ""); else m.delete(inp.value);
      draw();
    }));
    body.querySelectorAll("input[data-coef]").forEach((inp) => inp.addEventListener("input", () => {
      const m = st.sel[inp.dataset.coef];
      if (m.has(inp.dataset.cid)) m.set(inp.dataset.cid, inp.value.trim());
      body.querySelector(".prp-refs-cli").textContent = [info.command, ...args(false)].join(" ");
    }));
  };
  draw();
  const run = async (clear) => {
    const refs = chosen();
    if (!clear && !Object.keys(refs).length) { H.toast("Choose at least one run", "info"); return; }
    dl.close();
    c.setBusy(clear ? `Looking up the references of ${st.prop.name} again…` : `Computing ${st.prop.name} of ${base(data.run)}…`);
    const prop = st.prop.name;
    try {
      await task(H, "properties/references", { path: data.run, db: data.db, property: prop, references: refs, clear, wait: 0 });
      document.dispatchEvent(new CustomEvent("mace-db-changed", { detail: { db: data.db } }));
      const now = await H.api("properties/run?" + c.query);
      const d = (now.derived || []).find((x) => x.name === prop) || {};
      if (d.status === "stored") H.toast(`${prop}: computed and stored in ${base(data.db)}`, "success");
      else H.toast(`${prop}: ${d.status || "not stored"}${d.reason ? ` (${d.reason})` : ""}`, "warning");
    } catch (err) {
      if (!(err && (err.state === "canceled" || (err.data && err.data.canceled)))) H.toast(`${prop}: ${err.message}`, "error");
    } finally {
      c.done();
    }
  };
  dl.querySelector("[data-r=cancel]").addEventListener("click", () => dl.close());
  dl.querySelector("[data-r=save]").addEventListener("click", () => run(false));
  dl.querySelector("[data-r=auto]").addEventListener("click", () => run(true));
}
