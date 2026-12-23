/* The Database explorer's Calculation page (DB_UX_AUDIT §3.3): its header (code and version, method, basis, the run's
 * own dates, wall time, MPI processes), its parent and children (recorded or inferred), and the tabs
 *   Results: every stored row in the Properties tab's table (lazy/prop_table.js; properties/run?db=&calc=, the tab's
 *     JSON addressed by calculation, so it shows whether or not the output is in this folder: DB-6) under the tab's
 *     tool bar (lazy/properties_tab.js tools: Filter, the units, Copy, CSV, JSON, Add Reference…, Extract Again), the
 *     source said once when every row has one, the database keys under the labels by the Keys switch;
 *   Plots: what the database can draw (db/x/plot: a band structure, DOS, transport plot or mode table from the file,
 *     else from the arrays the database stored, tagged "from the database"); the other stored classes named;
 *     PLOT_HOOKS add more;
 *   Settings: the run's input settings (MACE's own record) and its run settings;
 *   Provenance: the extraction record (MACE version, registry, the derived properties), the lineage;
 *   Files: input, output and data files, present here, missing, stored in the database.
 * Server: db/x/calc, db/x/plot, properties/run. */
import * as T from "../../lazy/prop_table.js";
import * as PT from "../../lazy/properties_tab.js";
import * as PU from "../../lazy/prop_units.js";
import { loadCss } from "../../lazy/lazy_util.js";
import { robustRange } from "../../maprange.js";
import * as BF from "../bandfig.js";
import * as PK from "../../plotkit.js";

// the Properties tab's table styles (the tab may not have been opened yet)
const css = Promise.all([loadCss(import.meta.url, "../../../css/analysis.css"), loadCss(import.meta.url, "../../../css/analysis_results.css"),
  loadCss(import.meta.url, "../../../css/properties.css")]);

/** Plot hooks: {cls, label, draw(host, doc, H)}, drawn where the calculation's stored classes include cls. The cube
 * files and the trajectory the database stores (mace.database.arrays) are the first two; a COOP/COHP run's curves
 * the third. */
export const PLOT_HOOKS = [
  { cls: "cube", label: "Volume", draw: drawCubes },
  { cls: "trajectory", label: "Frames", draw: drawFrames },
  { cls: "coop", label: "Bonding populations (COOP/COHP)", draw: drawCoop },
  { cls: "map", label: "2D maps", draw: drawMaps },
  { cls: "xfac", label: "Structure factors (XFAC)", draw: drawXfac },
];
/** An XFAC run's powder pattern from its computed structure factors (class xfac, R456-B-8): db/x/plot's xfac payload
 * (the file, or the factors the database stored when it is gone; `mace analyze pxrd --factors computed`), the profile
 * and the reflections as sticks. */
async function drawXfac(host, doc, H) {
  const esc = H.esc;
  try {
    if (!window.Plotly && window.MACE && window.MACE.loadPlotly) await window.MACE.loadPlotly();
    const d = await H.api("db/x/plot?" + H.q({ path: H.db ? H.db() : "", calc: doc.calc_id, kind: "xfac" }));
    if (d.powder === false) {      // a slab, chain or molecule: no powder pattern; its note and the stored factors
      const rows = (d.table || []).map((r) => `<tr>${r.map((v, i) => `<td class="num">${esc(i < 3 ? String(v) : Number(v).toPrecision(6))}</td>`).join("")}</tr>`).join("");
      host.innerHTML = `<p class="muted small dbc-cap">${esc(d.note || "")}</p><table class="an-table num dbc-modes" aria-label="Structure factors"><thead><tr><th scope="col">h</th><th scope="col">k</th><th scope="col">l</th><th scope="col">|F|</th></tr></thead><tbody>${rows}</tbody></table>`;
      host.dataset.source = doc.output_rel ? "file" : "database";
      return;
    }
    if (!window.Plotly) { host.textContent = "Plots need plotly."; return; }
    const top = Math.max(1e-12, ...d.intensity);
    const peaks = d.peaks || [];
    const sx = [], sy = [];
    for (const k of peaks) { sx.push(k.two_theta, k.two_theta, null); sy.push(0, k.intensity, null); }
    const ptop = Math.max(1e-12, ...peaks.map((k) => k.intensity));
    const traces = [{ x: d.two_theta, y: d.intensity.map((v) => (100 * v) / top), name: "profile", mode: "lines", line: { width: 1.2 } },
      { x: sx, y: sy.map((v) => (v === null ? null : (100 * v) / ptop)), name: "reflections", mode: "lines", line: { width: 1 } }];
    const note = document.createElement("p");
    note.className = "muted small dbc-cap";
    note.textContent = [d.formula, d.source, "computed structure factors", doc.output_rel ? "from the output" : "from the database"]
      .filter(Boolean).join(" · ");
    const fig = document.createElement("div");
    host.replaceChildren(note, fig);
    await window.Plotly.react(fig, traces, { margin: { l: 56, r: 12, t: 56, b: 40 }, showlegend: true,
      legend: { orientation: "h", x: 0, xanchor: "left", y: 1.02, yanchor: "bottom" }, paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)", font: { color: getComputedStyle(document.body).color },
      yaxis: { ...axisLook(), title: { text: "Intensity (%)" }, rangemode: "tozero" },
      xaxis: { ...axisLook(), title: { text: "2θ (°)" } } }, PAGE_CONFIG);
    host.dataset.traces = String(traces.length);
    host.dataset.peaks = String(peaks.length);
    host.dataset.source = doc.output_rel ? "file" : "database";
  } catch (e) { host.innerHTML = `<p class="muted">${esc(e.message || "The pattern could not be read.")}</p>`; }
}
/** A run's 2D maps (class map: ECHG, POTM): db/x/plot's map payload (mace.gui.maps.map_payload: the file, or the
 * arrays the database stored when it is gone), each map as the map plot draws it: contours in the plane of A, B, C
 * (Å), a log scale for a positive map, the color range of maprange.js (1st to 99th percentile, signed about 0). */
async function drawMaps(host, doc, H) {
  const esc = H.esc;
  try {
    if (!window.Plotly && window.MACE && window.MACE.loadPlotly) await window.MACE.loadPlotly();
    const d = await H.api("db/x/plot?" + H.q({ path: H.db ? H.db() : "", calc: doc.calc_id, kind: "map" }));
    if (!window.Plotly) { host.textContent = "Plots need plotly."; return; }
    const note = document.createElement("p");
    note.className = "muted small dbc-cap";
    note.textContent = `${d.maps.map((m) => m.label).join(" · ")} · ${d.source === "database" ? "from the database" : `from ${d.file}`}`;
    const figs = d.maps.map(() => { const f = document.createElement("div"); f.className = "dbc-map"; return f; });
    host.replaceChildren(note, ...figs);
    for (let k = 0; k < d.maps.length; k++) {
      const m = d.maps[k], log = m.min > 0, signed = m.min < 0 && m.max > 0;
      const z = m.values.map((col) => col.map((v) => (log ? Math.log10(v) : v)));
      const zr = robustRange(z, { signed: signed && !log });
      // the top margin keeps the color bar's title clear of Plotly's mode bar (top right)
      await window.Plotly.react(figs[k], [{ type: "contour", x: m.x, y: m.y, z, zauto: false, zmin: zr[0], zmax: zr[1],
        colorscale: signed ? "RdBu" : "Viridis", reversescale: signed, autocontour: false,
        contours: { start: zr[0], end: zr[1], size: (zr[1] - zr[0]) / 20 || 1 },
        colorbar: { title: { text: `${log ? "log<sub>10</sub> " : ""}${m.label}${m.unit ? `<br>(${m.unit})` : ""}` }, thickness: 12 } }],
      { margin: { l: 56, r: 14, t: 34, b: 44 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
        font: { color: getComputedStyle(document.body).color },
        xaxis: { title: { text: "along AB (Å)" }, scaleanchor: "y", constrain: "domain", showgrid: false },
        yaxis: { title: { text: "toward C (Å)" }, showgrid: false } }, PAGE_CONFIG);
    }
    host.dataset.maps = String(d.maps.length);
    host.dataset.source = d.source;
    openAsPlot(host, d.source === "database" ? null : relOf(doc, d.file), "map");
    followTheme(host);
  } catch (e) { host.innerHTML = `<p class="muted">${esc(e.message || "The maps could not be read.")}</p>`; }
}
/** A hook's figures in the theme's text and line colors after a theme switch, as the Plots tab's band and DOS plots
 * (retheme: "mace-theme"); the listener goes when the host leaves the page. */
function followTheme(host) {
  if (host._theme) return;
  host._theme = () => {
    if (!host.isConnected) { document.removeEventListener("mace-theme", host._theme); host._theme = null; return; }
    const look = axisLook(), upd = { "font.color": getComputedStyle(document.body).color };
    for (const ax of ["xaxis", "yaxis"]) for (const [k, v] of Object.entries(look)) upd[`${ax}.${k}`] = v;
    for (const fig of host.querySelectorAll(".js-plotly-plot")) if (fig._fullLayout) window.Plotly.relayout(fig, upd);
  };
  document.addEventListener("mace-theme", host._theme);
}
/** A COOP/COHP run's curves (class coop): the DOS payload of the run's fort.25 (results.dos_data, db/x/plot: the
 * file, or the arrays the database stored when it is gone; the file route for a database whose plot route does not
 * know the class), each interaction against E − E_F, β dashed, as mace plotting --coop draws them. Quantity: mace
 * plotting --coop-quantity's choices, Both (the default: one figure each, as the CLI writes one file each), COOP or
 * −COHP; each figure's axis title and sign note are its payload's. */
async function drawCoop(host, doc, H) {
  const esc = H.esc, dir = doc.output_rel ? doc.output_rel.replace(/[^/]*$/, "") : null;
  const f = doc.files.find((x) => x.stored.includes("coop_energy"));
  const rel = f && (f.rel || (dir !== null && f.present ? dir + f.name : null));
  const get = async (coop) => {
    const want = coop ? { coop } : {};
    let d = null;
    try { d = await H.api("db/x/plot?" + H.q({ path: H.db ? H.db() : "", calc: doc.calc_id, kind: "dos", ...want })); } catch (e) { d = null; }
    if (!d || !d.coop) d = rel ? await H.api("dos?" + H.q({ path: rel, ...want })) : null;
    return d;
  };
  try {
    if (!window.Plotly && window.MACE && window.MACE.loadPlotly) await window.MACE.loadPlotly();
    const first = await get(null);
    if (!first) {
      host.innerHTML = `<p class="muted">${f && !f.present ? `${esc(f.name)} is not in this folder. <code>mace plotting --coop ${esc(f.name)} --db materials.db</code> draws the curves the database stored.` : "The run's folder is not served, so its curves cannot be read here."}</p>`;
      return;
    }
    if (!window.Plotly) { host.textContent = "Plots need plotly."; return; }
    const kinds = ["COOP", "COHP"].filter((k) => (first.quantities || [first.coop]).includes(k));
    const got = { [first.coop]: first };
    const bar = document.createElement("div");
    bar.className = "dbm-bar-row dbc-coop-q";        // the Material page's row of choices (its Show select)
    if (kinds.length > 1) {
      bar.innerHTML = `<label>Quantity <select class="field" aria-label="Quantity">${[["both", "Both"], ["COOP", "COOP"], ["COHP", "−COHP"]]
        .map(([v, t]) => `<option value="${v}">${t}</option>`).join("")}</select></label>`;
    }
    const figs = document.createElement("div");
    host.replaceChildren(bar, figs);
    const draw = async (want) => {
      const shown = want === "both" ? kinds : [want];
      for (const k of shown) if (!got[k]) got[k] = await get(k);
      const blocks = [];
      for (const k of shown) {
        const d = got[k], stored = d.source === "database", traces = [];
        // the plot document's legend rule (bandfig.js coopOneSet): β is drawn and named only when it differs from α
        const two = BF.coopOneSet(d).spin_polarized;
        for (const p of d.projections || []) {
          traces.push({ x: d.energy, y: p.up, name: p.label, mode: "lines", line: { width: 1.2 } });
          if (p.down && two) traces.push({ x: d.energy, y: p.down, name: `${p.label} (β)`, mode: "lines", line: { width: 1.2, dash: "dash" } });
        }
        const note = document.createElement("p");
        note.className = "muted small dbc-cap";
        note.textContent = `${(d.notes || []).join(" · ")} · ${stored ? "from the database" : "from the output's fort.25"}`;
        const fig = document.createElement("div");
        fig.className = "dbc-coop";
        fig.dataset.coop = k;
        blocks.push([note, fig, traces, d]);
      }
      figs.replaceChildren(...blocks.flatMap(([note, fig]) => [note, fig]));
      for (const [, fig, traces, d] of blocks) {
        // the legend under the axis: Plotly's mode bar (top right) never covers it
        await window.Plotly.react(fig, traces, { margin: { l: 56, r: 12, t: 28, b: 40 }, showlegend: true,
          legend: { orientation: "h", x: 0, xanchor: "left", y: -0.22, yanchor: "top" }, paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: "rgba(0,0,0,0)", font: { color: getComputedStyle(document.body).color },
          yaxis: { ...axisLook(), title: { text: d.axis_title || "COOP" }, zeroline: true },
          xaxis: { ...axisLook(), title: { text: "E − E<sub>F</sub> (eV)" } } }, PAGE_CONFIG);
      }
      // the curves of one figure (every figure draws the same interactions and spins) and the figures drawn
      host.dataset.traces = String(blocks[0][2].length);
      host.dataset.figures = shown.join(",");
      host.dataset.source = blocks[0][3].source === "database" ? "database" : "file";
    };
    const sel = bar.querySelector("select");
    if (sel) sel.addEventListener("change", () => draw(sel.value).catch((e) => H.toast && H.toast(e.message, "error")));
    await draw(kinds.length > 1 ? "both" : first.coop);
    openAsPlot(host, rel && f.present ? rel : null, "coop");
    followTheme(host);
  } catch (e) { host.innerHTML = `<p class="muted">${esc(e.message || "The curves could not be read.")}</p>`; }
}
const CUBE_TYPES = { cube_density: "density", cube_potential: "potential", cube_spin: "spin density" };
/** The run's stored cube files, each opened as a Volume document (from the file, or from the grid the database
 * stored when the file is gone: mace/gui/volume.read). */
function drawCubes(host, doc, H) {
  const esc = H.esc, dir = doc.output_rel ? doc.output_rel.replace(/[^/]*$/, "") : null;
  const cubes = doc.files.filter((f) => f.stored.some((n) => n in CUBE_TYPES));
  host.innerHTML = `<table class="an-table dbc-cubes" aria-label="Cube files"><thead><tr><th>File</th><th>Grid</th><th>From</th><th></th></tr></thead><tbody>${cubes.map((f) => {
    const rel = f.rel || (dir !== null ? dir + f.name : null);
    return `<tr><td>${esc(f.name)}</td><td>${esc(f.stored.filter((n) => n in CUBE_TYPES).map((n) => CUBE_TYPES[n]).join(", "))}</td>
      <td>${f.present ? "the file" : "the database"}</td><td>${rel ? `<button class="link-btn" data-volume="${esc(rel)}">Open Volume</button>` : `<span class="muted small">the run's folder is not served</span>`}</td></tr>`;
  }).join("")}</tbody></table>`;
  host.dataset.cubes = String(cubes.length);
  // a cube that is gone is no file the Explorer knows: it opens as a Volume document by name (as anim_export asks
  // the shell for its bonds)
  host.addEventListener("click", (e) => {
    const b = e.target.closest("[data-volume]");
    if (!b) return;
    const shell = window.__mace;
    if (shell && shell.openVolume) shell.openVolume(b.dataset.volume); else H.openPath(b.dataset.volume);
  });
}
/** The run's frames in the frame player of the Properties tab's Frames view (results/thermo.js drawFrames: the
 * file's frames, or those the database stored when the file is gone). */
async function drawFrames(host, doc, H) {
  if (!doc.output_rel) { host.innerHTML = `<p class="muted">The frame player reads the run's output, which is not in this folder.</p>`; return; }
  const thermo = await import("../../results/thermo.js");
  const TH = { ...H, M: () => window.MACE, copyText: (t, msg) => navigator.clipboard.writeText(t).then(() => H.toast(msg, "info")) };
  if (host.isConnected) thermo.drawFrames(TH, host, { path: doc.output_rel, db: H.db ? H.db() : null });
}
// axis lines in the line color of the theme, as the band viewer draws them (docs/bandfig.js: --line)
const axisLook = () => { const g = getComputedStyle(document.body).getPropertyValue("--line").trim(); return g ? { gridcolor: g, zerolinecolor: g, linecolor: g } : {}; };
const TABS = ["Results", "Plots", "Settings", "Provenance", "Files"];
const day = (t) => String(t || "").replace("T", " ").slice(0, 16);
const NOT_STORED = "Not stored in this database. Extract the output again to store the arrays and draw them here.";
// a calculation that draws nothing (a pre-screen; a SPOLBP chain's runs, whose results are numbers; an ORBITALS run,
// whose orbitals open from the output): no advice
const NO_PLOT_TYPES = ["SPOLBP", "ORBITALS"];
const NO_PLOT = "This calculation has no plot. Its values are in the Results tab.";
// the types whose runs store arrays a plot of this page draws (mace.database.arrays: band, DOS, fort.25, phonon,
// COOP, transport, modes, spectra, maps and cubes, structure factors, frames): only these can be extracted again
const PLOT_TYPES = ["BAND", "DOSS", "COOP", "FREQ", "TRANSPORT", "XFAC", "CHARGE+POTENTIAL", "MD", "QHA"];
// a type whose output opens as a results document of its own (the shell's openResults views) and its button
const RESULT_DOCS = { ELASTIC: ["results", "Open Results"], EOS: ["results", "Open Results"], QHA: ["results", "Open Results"],
  CPHF: ["results", "Open Results"], OPT: ["run", "Open Run Analysis"], SP: ["run", "Open Run Analysis"], MD: ["thermo", "Open Thermo"] };
const GONE = "The output file is not in this folder.";
const FROM_DB = "The run's files are not in this folder; this figure is drawn from the database.";
// the page's figures: no Plotly mode bar (Open as Plot is the way to the plot's tools and exports)
const PAGE_CONFIG = { displaylogo: false, responsive: true, displayModeBar: false };
// a grayed control's reason: its tooltip and its accessible description (aria-describedby to a hidden node)
let whyN = 0;
const why = (esc, text) => { const id = `dbc-why-${++whyN}`; return [` disabled title="${esc(text)}" aria-describedby="${id}"`, `<span class="sr-only" id="${id}">${esc(text)}</span>`]; };
/** A file of the run by its bare name (db/x/plot's `file`): its path in the served folder, or null. */
const relOf = (doc, name) => { const f = name ? doc.files.find((x) => x.name === name) : null; return f && f.present && f.rel ? f.rel : null; };
/** The "Open as Plot" button beside a drawn section's heading (the plot document of the run's file, H.openPlot);
 *  grayed with the reason when the figure is drawn from the database. */
function openAsPlot(host, rel, kind) {
  const sec = host.closest(".dbc-plot"), h = sec && sec.querySelector("h4");
  if (!h) return;
  let b = sec.querySelector(".dbc-open-plot");
  if (!b) {
    const row = document.createElement("div");
    row.className = "dbc-ph";
    h.replaceWith(row);
    b = document.createElement("button");
    b.type = "button";
    b.className = "tb-btn-text dbc-open-plot";
    b.textContent = "Open as Plot";
    row.append(h, b);
  }
  b.dataset.plot = rel || "";
  b.dataset.plotKind = kind;
  b.disabled = !rel;
  let note = sec.querySelector(".dbc-ph > .sr-only");
  if (rel) { b.removeAttribute("title"); b.removeAttribute("aria-describedby"); if (note) note.remove(); return; }
  if (!note) { note = document.createElement("span"); note.className = "sr-only"; note.id = `dbc-why-${++whyN}`; b.after(note); }
  note.textContent = FROM_DB;
  b.title = FROM_DB;
  b.setAttribute("aria-describedby", note.id);
}

// the record keys the Settings and Provenance tabs show, in words; another key: its words, the first capitalized
const KV_LABELS = { mace_version: "MACE version", registry_version: "Registry version", extractor: "Extractor",
  output_file: "Output file", input_file: "Input file", lineage: "Lineage", method_source: "Method from",
  dates: "Dates from", recorded_at: "Recorded", host: "Node", cpu_model: "CPU model", mpi_processes: "MPI processes",
  pools: "k-point pools" };
/** An academic-license model's chip after its name (the Database's lists draw the same: material.js acadChip). */
export const acadChip = (esc, c) => (c && c.academic ? ` <span class="chip db-acad" title="${esc(`Academic-license model; acknowledged ${c.academic.date || "(no date recorded)"}.`)}">Academic</span>` : "");
const kvLabel = (k) => KV_LABELS[k] || (k.charAt(0).toUpperCase() + k.slice(1)).replace(/_/g, " ");
// a file's kind as stored (files.file_type) in words: an extracted output is the output
const FILE_KINDS = { output_extracted: "output", output: "output", input: "input", data: "data" };
const fileKind = (k) => FILE_KINDS[k] || String(k || "").replace(/_/g, " ");
const ISO = /^\d{4}-\d\d-\d\dT\d\d:\d\d/;

function kvTable(esc, obj, label) {
  const rows = Object.entries(obj || {}).filter(([, v]) => v !== null && v !== undefined && v !== "");
  if (!rows.length) return `<p class="muted">None recorded.</p>`;
  return `<table class="kv dbc-kv" aria-label="${esc(label)}"><tbody>${rows.map(([k, v]) => `<tr><th scope="row" title="${esc(k)}">${esc(kvLabel(k))}</th><td>${esc(typeof v === "object" ? JSON.stringify(v) : ISO.test(String(v)) ? day(v) : String(v))}</td></tr>`).join("")}</tbody></table>`;
}

export function createCalc(host, H) {
  const { api, q, esc, icon } = H;
  let doc = null, res = null, tab = "Results", path = null;
  const units = { preset: "stored", norm: "total", over: {} };
  // Results: the filter, the Keys switch (off), what the tool bar is doing, the rows shown
  let filter = "", keys = false, busy = null, shown = [];
  host.innerHTML = `<div class="dbc" aria-label="Calculation"></div>`;
  const root = host.querySelector(".dbc");

  function header() {
    const c = doc.calc, s = doc.screen;
    // a machine-learned pre-screen: the engine, its model, tier and training reference (no SCF, no follow-up)
    // the method by its name, an academic model's with its chip (the name alone: method_name)
    const name = c.method_name || c.method, method = name ? esc(name) + acadChip(esc, c) : "";
    const bits = (s ? [esc(c.code_label || ""), method, s.tier != null ? `tier ${s.tier}` : "", esc(s.reference || "")]
      : [esc(c.code_label || ""), method ? `${method}${c.method_source === "parent" ? " (its parent's)" : ""}` : "",
        c.basis_set ? `basis ${esc(c.basis_set)}` : "",
        c.completed_at ? `finished ${esc(day(c.completed_at))}${c.dates === "file time" ? " (the file's time)" : " (from the output)"}` : "",
        c.wall_time_s != null ? `wall ${Math.round(c.wall_time_s)} s` : "", c.mpi_processes ? `${esc(String(c.mpi_processes))} MPI processes` : ""]).filter(Boolean);
    const p = doc.parent, inferred = !!doc.lineage_note;
    // each grayed button says why, as its tooltip and its description (words rule 9)
    const [outOff, outWhy] = doc.output_rel ? ["", ""] : why(esc, "The output is not in this folder");
    const [nextOff, nextWhy] = doc.output_rel ? ["", ""] : why(esc, "Needs the output in this folder");
    const [stOff, stWhy] = hasStructure() ? [` title="The final structure, from the database (an untitled document)"`, ""]
      : why(esc, "No final structure is stored for this calculation");
    return `<div class="dbm-top"><h2 class="dbm-title">${esc(doc.title)}</h2><span class="dbm-acts">
      <button class="tb-btn-text" data-open="${esc(doc.output_rel || "")}"${outOff}>${icon("file-text")}<span>Open Output</span></button>${outWhy}
      ${s ? "" : `<button class="tb-btn-text" data-act="next"${nextOff}>${icon("flask-conical")}<span>Set Up Next Calculation…</span></button>${nextWhy}`}
      ${s ? "" : `<button class="tb-btn-text" data-act="structure"${stOff}>${icon("atom")}<span>Open Structure</span></button>${stWhy}`}
      <button class="tb-btn-text" data-act="compare" title="Compare with other runs of this material…">${icon("columns-2")}<span>Compare…</span></button></span></div>
      <p class="dbc-line">${bits.join(" · ")}</p>${statusLine(c)}
      <p class="dbc-line">Parent: ${p ? `<button class="link-btn" data-calc="${esc(p.calc_id)}">${esc(p.type_label || p.calc_id)}${p.file ? ` · ${esc(p.file)}` : ""}</button>${p.edge === "inferred" && !inferred ? ` <span class="muted" title="inferred from matching geometry">(inferred)</span>` : ""}` : "—"}
      &nbsp; Children: ${doc.children.length ? doc.children.map((c) => `<button class="link-btn" data-calc="${esc(c.calc_id)}">${esc(c.type_label)}</button>`).join(", ") : "—"}
      &nbsp; Lineage: ${esc(doc.lineage_note || doc.lineage || "—")}</p>`;
  }
  // a run that did not finish says so, with its class and message as stored (round 145; DBV-SPEC §3.5)
  function statusLine(c) {
    if (!c.status || c.status === "completed") return "";
    const word = { failed: "Failed", running: "Running", submitted: "Submitted", pending: "Pending", held: "Held",
      cancelled: "Canceled", resubmitted: "Resubmitted" }[c.status] || c.status;  // british-ok: the stored status value
    const msg = c.error_message ? ` ${c.error_message}${/[.!?]$/.test(c.error_message) ? "" : "."}` : "";
    // the failure class in words (error_text); a run whose class was never stored: no reason recorded
    const cls = c.error_type ? c.error_text || c.error_type : null;
    const why = cls ? `: ${cls}.${msg}` : c.status === "failed" ? ". No reason was recorded." : "";
    const rec = c.recorded ? " Recorded by Update from Folder…; MACE did not track this run." : "";
    return `<p class="dbc-line dbc-status"><span class="status ${esc(c.status)}">${esc(word)}</span>${esc(why + rec)}</p>`;
  }
  /** The tool bar's context (lazy/properties_tab.js tools: the Properties tab's own component). */
  function tools() {
    return { H, data: res, state: res.state, computed: null, path: doc.calc.file || doc.calc_id, cat: res.units, units, filter, busy, keys,
      rows: () => T.filterRows(res.rows.filter((r) => !r.merged_into), filter), query: q({ db: path, calc: doc.calc_id }),
      setBusy: (t) => { busy = t; render(); },
      done: () => { busy = null; load(doc.calc_id).catch((e) => H.toast(e.message, "error")); } };
  }
  function results() {
    if (!res) return `<p class="insp-hint"><span class="spinner"></span> Reading the stored values…</p>`;
    const all = res.rows.filter((r) => !r.merged_into), rows = T.filterRows(all, filter);
    shown = rows;
    // the derived values by count, their names (in words) the tooltip
    const nd = doc.derived_count || 0, der = nd ? ` · <span class="dbc-derived" title="${esc((doc.derived_names || []).join(", "))}">${nd} derived ${nd === 1 ? "value" : "values"}</span>` : "";
    // one source for every row: said once here, and the table has no Source column
    const one = T.oneSource(all), file = one && all[0].file;
    const from = one ? ` from <span class="dbc-src" title="${esc(one)}">${esc(file || one)}</span>` : "";
    return `<p class="muted small dbc-count">${all.length} values${from}${der}${res.run ? "" : " · the output is not in this folder: the values are the database's"}</p>
      ${all.length ? `<div class="anr-bar prp-bar dbc-tools" role="group" aria-label="Values">${PT.tools(tools())}</div>` : ""}
      ${busy ? `<p class="insp-hint dbc-busy" role="status"><span class="spinner"></span> ${esc(busy)}</p>` : ""}
      ${rows.length ? T.table(esc, rows, { cat: res.units, units, compact: { keys, one: !!one } }) : all.length ? `<p class="muted">No value matches the filter.</p>` : `<p class="muted">No values are stored for this calculation.</p>`}${storedArrays()}`;
  }
  // WO-7: the final geometry's three arrays open as a structure ([Open Structure] in the header)
  function hasStructure() {
    const arr = doc.stored_arrays || [];
    return ["geometry_cell", "geometry_cart", "geometry_numbers"].every((n) => arr.some((a) => a.name === n));
  }
  // WO-7: the stored arrays no plot reads, each with "View"
  function storedArrays() {
    const arr = doc.stored_arrays || [];
    if (!arr.length) return "";
    return `<h4>Stored arrays</h4>
      <table class="an-table dbm-table dbc-arrays" aria-label="Stored arrays"><thead><tr><th>Array</th><th>Holds</th><th class="num">Shape</th><th></th></tr></thead><tbody>${arr.map((a) => `<tr data-array="${esc(a.name)}"><td><span class="nw">${esc(a.name)}</span></td><td>${esc(a.what)}</td><td class="num"><span class="nw">${esc(a.shape.join(" × "))}</span></td><td><button type="button" class="tb-btn-text dbc-array-view" data-array="${esc(a.name)}">View</button></td></tr>`).join("")}</tbody></table>`;
  }
  /** The band and DOS kinds the run's stored classes draw (db/x/calc plot_kinds: a fort.25 or a phonon run lists
   * the ones it has), band first. */
  function bandKinds(have) {
    const pk = doc.plot_kinds || {}, out = new Set();
    const guess = { band: ["band"], dos: ["dos"], f25: ["band", "dos"], phonon: ["band", "dos"] };
    for (const c of ["band", "dos", "f25", "phonon"]) if (have.includes(c)) for (const k of pk[c] || guess[c]) out.add(k);
    return ["band", "dos"].filter((k) => out.has(k));
  }
  // the band and DOS section's heading (i1's phonon headings)
  const BAND_HEADS = { electronic: { band: "Band structure", dos: "Density of states", both: "Band structure and DOS" },
    phonon: { band: "Phonon bands", dos: "Phonon DOS", both: "Phonon bands and DOS" } };
  const bandHead = (kinds, domain) => BAND_HEADS[domain][kinds.length > 1 ? "both" : kinds[0]];
  // the line of a type whose output has its own results document: one button, grayed when the output is gone
  function resultsLine() {
    const r = RESULT_DOCS[doc.calc.calc_type];
    if (!r || doc.screen) return "";
    const [off, note] = doc.output_rel ? ["", ""] : why(esc, GONE);
    return `<p class="dbc-more"><button type="button" class="tb-btn-text" data-results="${r[0]}"${off}>${esc(r[1])}</button>${note}</p>`;
  }
  // a FREQ run's stored IR and Raman spectra: their plot documents (no third spectrum renderer)
  function spectraLine() {
    const which = [["spectra_ir", "ir", "IR"], ["spectra_raman", "raman", "Raman"]].map(([n, kind, word]) => {
      const f = doc.files.find((x) => x.stored.includes(n));
      return f ? { kind, word, rel: f.present && f.rel ? f.rel : null } : null;
    }).filter(Boolean);
    if (!which.length) return "";
    const what = which.length > 1 ? "IR and Raman spectra" : `${which[0].word} spectrum`;
    return `<p class="muted small dbc-more">Also stored: ${what} ${which.map((w) => {
      const [off, note] = w.rel ? ["", ""] : why(esc, GONE);
      return `<button type="button" class="tb-btn-text" data-plot="${esc(w.rel || "")}" data-plot-kind="${w.kind}"${off}>Open ${w.word} Spectrum</button>${note}`;
    }).join(" ")}</p>`;
  }
  function plots() {
    const have = doc.plots.map((p) => p.class);
    const kinds = bandKinds(have), domain = have.includes("phonon") ? "phonon" : "electronic";
    const transport = have.includes("transport"), modes = have.includes("modes");
    const hooks = PLOT_HOOKS.filter((h) => have.includes(h.cls));
    const other = doc.plots.filter((p) => !["band", "dos", "f25", "phonon", "transport", "modes", "spectra"].includes(p.class) && !hooks.some((h) => h.cls === p.class));
    const more = resultsLine() + spectraLine();
    if (!kinds.length && !transport && !modes && !hooks.length) {
      // one sentence for a run that draws nothing here; "Extract the output again" only where its arrays are missing
      const c = doc.calc, none = doc.screen || c.status === "failed" || NO_PLOT_TYPES.includes(c.calc_type) || !PLOT_TYPES.includes(c.calc_type);
      return `<p class="muted">${esc(none ? NO_PLOT : NOT_STORED)}</p>${more}`;
    }
    const src = `<span class="dbc-src muted small"></span>`;
    return (kinds.length ? `<section class="dbc-plot" data-kind="${kinds[0]}" data-kinds="${kinds.join(" ")}"><h4><span class="dbc-head">${esc(bandHead(kinds, domain))}</span> ${src}</h4><div class="dbc-fig dbc-bf" role="img" aria-label="${esc(bandHead(kinds, domain))}"></div></section>` : "") +
      (transport ? `<section class="dbc-plot" data-kind="transport"><h4>Transport ${src}</h4><p class="muted small dbc-cap"></p><div class="dbc-fig" role="img" aria-label="Transport"></div></section>` : "") +
      (modes ? `<section class="dbc-plot" data-kind="modes"><h4>Normal modes ${src}</h4><div class="dbc-tab"></div></section>` : "") +
      hooks.map((h) => `<section class="dbc-plot" data-hook="${esc(h.cls)}"><h4>${esc(h.label)}</h4><div class="dbc-fig"></div></section>`).join("") +
      (other.length ? `<p class="muted small">Also stored: ${other.map((p) => esc(p.label)).join(", ")}. ${doc.output_rel ? `<button class="link-btn" data-open="${esc(doc.output_rel)}">Open the Output</button> to plot them.` : "Their plots read the run's files, which are not in this folder."}</p>` : "") + more;
  }
  async function drawPlots() {
    if (!window.Plotly && window.MACE && window.MACE.loadPlotly) await window.MACE.loadPlotly();
    watch();
    for (const sec of root.querySelectorAll(".dbc-plot[data-kind]")) {
      const kind = sec.dataset.kind, fig = sec.querySelector(".dbc-fig");
      if (sec.dataset.kinds) { await drawBandDos(sec); continue; }
      try {
        const d = await api("db/x/plot?" + q({ path, calc: doc.calc_id, kind }));
        sec.querySelector(".dbc-src").textContent = d.source === "database" ? "from the database" : "from the output file";
        sec.dataset.source = d.source;
        if (kind === "modes") { modesTable(sec.querySelector(".dbc-tab"), d.modes); sec.dataset.traces = String(d.modes.length); continue; }
        if (!window.Plotly) { fig.textContent = "Plots need plotly."; continue; }
        if (kind === "transport") {
          await transportPlot(sec, fig, d);
          openAsPlot(fig, d.source === "database" ? null : relOf(doc, d.file), "transport");
        }
      } catch (e) { fig.innerHTML = `<p class="muted">${esc(e.message || NOT_STORED)}</p>`; }
    }
    for (const sec of root.querySelectorAll(".dbc-plot[data-hook]")) {
      const h = PLOT_HOOKS.find((x) => x.cls === sec.dataset.hook);
      if (h) h.draw(sec.querySelector(".dbc-fig"), doc, H);
    }
  }
  /** The band and DOS section (electronic or phonon): db/x/plot's band and dos payloads drawn by the plot document's
   * figure builder (bandfig.js), as the plot document of the same file draws them. */
  async function drawBandDos(sec) {
    const fig = sec.querySelector(".dbc-fig"), got = {};
    let why = null;
    for (const kind of sec.dataset.kinds.split(" ")) {
      try { got[kind] = await api("db/x/plot?" + q({ path, calc: doc.calc_id, kind })); } catch (e) { why = why || e.message; }
    }
    const d = got.band || got.dos;
    if (!d) { fig.innerHTML = `<p class="muted">${esc(why || NOT_STORED)}</p>`; return; }
    sec.querySelector(".dbc-src").textContent = d.source === "database" ? "from the database" : "from the output file";
    sec.dataset.source = d.source;
    const head = bandHead(Object.keys(got).sort(), d.domain === "phonon" ? "phonon" : "electronic");
    sec.querySelector(".dbc-head").textContent = head;
    fig.setAttribute("aria-label", head);
    if (!window.Plotly) { fig.textContent = "Plots need plotly."; return; }
    fig._payload = { band: got.band || null, dos: got.dos || null };
    await builderFigure(fig);
    const rel = d.source === "database" ? null : relOf(doc, d.file);
    openAsPlot(fig, rel, got.band && got.dos ? "bandos" : got.band ? "band" : "dos");
  }
  /** One figure of the plot document's builder (bandfig.js bandFigure through figureEnv, with the E_F key beside a
   * DOS as the plot document has it): the user's plot defaults (plot.js plotLook, plotBandOptions), the theme's plot
   * tokens and paper from window.MACE, the box's size; the legends fitted as the plot document fits them. Drawn
   * again on a theme or color change. */
  async function builderFigure(fig) {
    const M = window.MACE || {}, PP = window.MACE_PRESETS || null, PV = await import("../plot.js"), pl = fig._payload;
    if (!fig.isConnected || !window.Plotly) return;
    const setting = PV.settingOf(H.setting), opts = PV.plotBandOptions(setting), base = PV.plotLook(setting, M.plotPreset);
    const css = (n) => (M.plotVar ? M.plotVar(n, "band") : M.cssVar ? M.cssVar(n) : "");
    const page = { css, presets: PP, tone: () => (M.plotTone ? M.plotTone() : "light"), paper: () => (M.plotPaper ? M.plotPaper() : {}),
      elementColors: () => (M.elementColors ? M.elementColors() : {}) };
    const width = fig.clientWidth || 900, height = fig.clientHeight || 420;
    const env = BF.figureEnv(page, PP ? BF.lookOf(opts, base, PP) : base, { width, height }, !!pl.dos);
    const out = BF.bandFigure(pl.band, pl.dos, opts, env);
    if (M.styleFigure) M.styleFigure(out.traces, out.layout, "band", null, null);
    if (out.legendBase && out.layout.margin) out.legendBase.t = Math.max(out.legendBase.t, out.layout.margin.t);
    if (fig._fullLayout) window.Plotly.purge(fig);
    await window.Plotly.newPlot(fig, out.traces, out.layout, PAGE_CONFIG);
    fig._legendBase = out.legendBase || null;
    await fitFigure(fig);
    fig.closest(".dbc-plot").dataset.traces = String(out.traces.length);
  }
  // the legends in the margins the figure has room for (plotkit fitLegends: the k labels' rows follow the width)
  const fitFigure = (fig) => (fig._legendBase ? PK.fitLegends(fig, fig._legendBase, (r) => (fig._payload && fig._payload.band && fig.layout.xaxis
    ? BF.bandTickLayout(fig._payload.band, fig.layout.xaxis.range, fig._payload.dos, fig.clientWidth || 900, r) : {})) : Promise.resolve());
  /* The figures take their box's width once the page's layout settles (its scroll bar shown, a pane resized): one
     ResizeObserver on the sections, at most one resize per frame, never a timer. */
  let fitQueued = false;
  const sized = typeof ResizeObserver === "function" ? new ResizeObserver(() => {
    if (fitQueued) return;
    fitQueued = true;
    requestAnimationFrame(() => {
      fitQueued = false;
      if (!root.isConnected || !window.Plotly) return;
      for (const g of root.querySelectorAll(".dbc-plot .js-plotly-plot")) {
        const fl = g._fullLayout;
        if (!fl || !g.clientWidth || Math.abs(fl.width - g.clientWidth) <= 2) continue;
        window.Plotly.Plots.resize(g);
        if (g._legendBase) fitFigure(g);
      }
    });
  }) : null;
  function watch() {
    if (!sized) return;
    sized.disconnect();
    for (const sec of root.querySelectorAll(".dbc-plot")) sized.observe(sec);
  }
  /** The drawn plots in the theme's colors after a theme or color switch: the band and DOS figures built again by
   * the builder, the others' axis lines, grid and text, as the plot hosts that follow the theme do (docs/plot.js,
   * docs/runplot.js: "mace-theme"). */
  function retheme() {
    if (!root.isConnected || tab !== "Plots" || !window.Plotly) return;
    const look = axisLook(), color = getComputedStyle(document.body).color;
    for (const fig of root.querySelectorAll(".dbc-plot[data-kind] .dbc-fig")) {
      if (!fig._fullLayout) continue;
      if (fig._payload) { builderFigure(fig); continue; }
      const upd = { "font.color": color };
      for (const ax of ["xaxis", "yaxis"]) for (const [k, v] of Object.entries(look)) upd[`${ax}.${k}`] = v;
      window.Plotly.relayout(fig, upd);
    }
  }
  document.addEventListener("mace-theme", retheme);
  document.addEventListener("mace-colors", retheme);
  /** The transport payload of results.transport_data with transport_plot.traces' curves (the run's SEEBECK data at
   * its first temperature, the average of the diagonal), as the transport plot and mace plotting --transport draw. */
  async function transportPlot(sec, fig, d) {
    const traces = d.traces.map((t) => ({ x: t.x, y: t.y, name: t.name, mode: "lines", line: { width: 1.4, dash: t.dash === "solid" ? undefined : t.dash } }));
    sec.querySelector(".dbc-cap").textContent = `${d.temperature != null ? `${d.temperature} K · ` : ""}${d.components.length > 1 ? `average of ${d.avg_label}` : d.avg_label}${d.notes.length ? ` · ${d.notes.join("; ")}` : ""}`;
    await window.Plotly.react(fig, traces, { margin: { l: 64, r: 12, t: 8, b: 44 }, showlegend: traces.length > 1, paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)", font: { color: getComputedStyle(document.body).color }, yaxis: { ...axisLook(), title: { text: d.ytitle } },
      xaxis: { ...axisLook(), title: { text: d.xtitle } } }, PAGE_CONFIG);
    sec.dataset.traces = String(traces.length);
  }
  /** The mode table of freq.read_modes (the FREQ viewer's columns, heads and formats, docs/freq.js; a translation or
   * rotation, |ν| below 1 cm⁻¹, shows no activity). */
  function modesTable(host, ms) {
    const zeroMode = (m) => Math.abs(Number(m.freq) || 0) < 1;
    const fmt = (x, n) => (x === null || x === undefined ? "—" : Number(x).toFixed(n));
    host.innerHTML = `<table class="an-table dbc-modes" aria-label="Normal modes"><thead><tr><th>#</th><th class="num">cm⁻¹</th><th>Irrep</th><th class="num">IR (km/mol)</th><th class="num">Raman (arb. units)</th><th>Active</th></tr></thead><tbody>${ms.map((m) =>
      `<tr${m.imaginary ? ` class="imag" title="imaginary"` : ""}><td>${m.mode}</td><td class="num">${fmt(m.freq, 1)}</td><td>${esc(m.irrep || "")}</td><td class="num">${m.ir_active ? fmt(m.ir_intens, 2) : "—"}</td><td class="num">${m.raman_active ? fmt(m.raman_intens, 2) : "—"}</td><td>${zeroMode(m) ? "—" : [m.ir_active ? "IR" : "", m.raman_active ? "Raman" : ""].filter(Boolean).join(" · ") || "silent"}</td></tr>`).join("")}</tbody></table>`;
  }
  function render() {
    // the filter keeps the focus while it is typed in (the page is drawn again on each key)
    const focused = document.activeElement && document.activeElement.classList.contains("prp-filter") && root.contains(document.activeElement);
    root.innerHTML = header() + `<div class="dbx-seg dbc-tabs" role="tablist" aria-label="Calculation">${TABS.map((t) => `<button role="tab" data-tab="${t}" aria-selected="${tab === t}">${t}</button>`).join("")}</div>
      <h3 class="sr-only">${esc(tab)}</h3><div class="dbc-body" role="tabpanel" aria-label="${esc(tab)}">${tab === "Results" ? results() : tab === "Plots" ? plots()
        : tab === "Settings" ? `<h4>Input settings</h4>${doc.settings ? kvTable(esc, doc.settings, "Input settings") : doc.screen ? kvTable(esc, null, "Input settings") : `<p class="muted">MACE did not set this run up; its SCF settings are in Results (SCF settings).</p>`}<h4>Run settings</h4>${kvTable(esc, doc.run_settings, "Run settings")}`
        : tab === "Provenance" ? `${kvTable(esc, { ...(doc.provenance || {}), derived: undefined, lineage: undefined }, "Extraction record")}<h4>Lineage</h4>${kvTable(esc, { lineage: doc.lineage_note || doc.lineage, method_source: doc.calc.method_source, dates: doc.calc.dates, recorded_at: doc.calc.created_at }, "Lineage")}${doc.node && Object.keys(doc.node).length ? `<h4>Where it ran</h4>${kvTable(esc, doc.node, "Where it ran")}` : ""}`
        : files()}</div>`;
    if (tab === "Plots") drawPlots();
    if (tab === "Results" && res) {
      PT.bindTools(root, tools(), { filter: (v) => { filter = v; render(); }, keys: (v) => { keys = v; render(); root.querySelector("input[data-keys]").focus(); } });
      const fi = root.querySelector(".prp-filter");
      if (fi && focused) { fi.focus(); fi.setSelectionRange(fi.value.length, fi.value.length); }
    }
  }
  function files() {
    return `<table class="an-table dbc-files" aria-label="Files"><thead><tr><th>File</th><th>Kind</th><th>Here</th><th>In the database</th><th></th></tr></thead><tbody>${doc.files.map((f) =>
      `<tr><td>${esc(f.name)}</td><td>${esc(fileKind(f.kind))}</td><td>${f.present ? "present" : `<span class="muted">${f.why ? `not opened: ${esc(f.why)}` : "missing"}</span>`}</td><td>${f.stored.length ? esc(f.stored.join(", ")) : "—"}</td>
      <td>${f.rel ? `<button class="link-btn" data-open="${esc(f.rel)}">Open</button>` : ""}</td></tr>`).join("")}</tbody></table>`;
  }
  root.addEventListener("click", (e) => {
    const t = e.target.closest("[data-tab]");
    if (t) { tab = t.dataset.tab; render(); return; }
    const o = e.target.closest("[data-open]");
    if (o && o.dataset.open) { H.openPath(o.dataset.open); return; }
    const pl = e.target.closest("[data-plot]");
    if (pl && pl.dataset.plot && !pl.disabled) {
      if (!H.openPlot || H.openPlot(pl.dataset.plot, pl.dataset.plotKind) === false) H.toast(`${pl.dataset.plot.split("/").pop()} cannot be opened as a plot here.`, "error");
      return;
    }
    const rd = e.target.closest("[data-results]");
    if (rd && !rd.disabled && doc.output_rel) {
      if (!H.openResults || H.openResults(doc.output_rel, rd.dataset.results) === false) H.toast(GONE, "error");
      return;
    }
    const c = e.target.closest("[data-calc]");
    if (c) { H.openCalc(c.dataset.calc); return; }
    const a = e.target.closest("[data-act]");
    if (a && a.dataset.act === "next" && doc.output_rel) H.setupFor(doc.output_rel);
    if (a && a.dataset.act === "compare") H.openMaterial(doc.material.material_id);
    if (a && a.dataset.act === "structure") openStructure();
    const v = e.target.closest(".prp-view");
    if (v) showJson(v.dataset.view);
    const av = e.target.closest(".dbc-array-view");
    if (av) showArray(av.dataset.array);
  });
  root.addEventListener("change", (e) => {
    const s = e.target.closest("[data-u]");
    if (s) { units[s.dataset.u] = s.value; units.over = {}; render(); return; }
    const u = e.target.closest("select.prp-usel");
    if (u) {
      const tr = u.closest("tr[data-i]"), r = shown[Number(tr.dataset.i)];
      units.over[r.name] = u.value;                 // "unit|norm", as prop_units.js chosen() reads it
      T.updateRow(tr, r, res.units, units);
    }
  });
  root.addEventListener("keydown", (e) => {
    const t = e.target.closest("[data-tab]");
    if (!t || !["ArrowLeft", "ArrowRight"].includes(e.key) || e.altKey) return;
    const i = TABS.indexOf(t.dataset.tab) + (e.key === "ArrowRight" ? 1 : -1);
    tab = TABS[(i + TABS.length) % TABS.length];
    render();
    root.querySelector(`[data-tab="${tab}"]`).focus();
    e.preventDefault();
  });
  async function showArray(name) {
    let got;
    try { got = await api("db/x/plot?" + q({ path, calc: doc.calc_id, kind: "array", name })); } catch (e) { H.toast(e.message, "error"); return; }
    const pre = document.createElement("pre");
    pre.className = "dbc-json";
    pre.dataset.array = name;
    // one row of the array per line (its columns in the header's order, attrs.columns when stored)
    const cols = got.attrs && Array.isArray(got.attrs.columns) ? `columns: ${got.attrs.columns.join(", ")}\n` : "";
    // a value the output does not print (stored NaN, sent as null) is blank, never 0
    const cell = (v) => (v === null || v === undefined ? "" : String(v));
    const body = Array.isArray(got.values) && got.values.every(Array.isArray)
      ? got.values.map((r) => r.map(cell).join(", ")).join("\n") : (Array.isArray(got.values) ? got.values.map(cell).join(", ") : cell(got.values));
    pre.textContent = (`${got.name} (${got.shape.join(" × ")}): ${got.what}\n${cols}` + body).slice(0, 200000);
    const box = root.querySelector(".dbc-body");
    box.querySelectorAll(".dbc-json").forEach((x) => x.remove());
    box.prepend(pre);
  }
  async function openStructure() {
    let got;
    try { got = await api("db/x/plot?" + q({ path, calc: doc.calc_id, kind: "array", name: "structure" })); } catch (e) { H.toast(e.message, "error"); return; }
    const S = H.openParsed ? H : null;
    if (!S) { H.toast("This view cannot open a structure here", "error"); return; }
    // untitled, named for where it came from: never taken for a file of the run (saving asks for a name)
    await S.openParsed(got.name, new Blob([got.text], { type: "text/plain" }), `${doc.short}: final structure, from the database`,
      { title: `${doc.short} · final structure, from the database`, save: `${doc.calc_id}_final` });
  }
  async function showJson(name) {
    const r = res.rows.find((x) => x.name === name);
    let v = r && r.value;
    if (v == null) v = (await api("properties/value?" + q({ db: path, calc: doc.calc_id, name }))).value;
    const pre = document.createElement("pre");
    pre.className = "dbc-json";
    pre.textContent = JSON.stringify(v, null, 1).slice(0, 200000);
    const box = root.querySelector(".dbc-body");
    box.querySelectorAll(".dbc-json").forEach((x) => x.remove());
    box.prepend(pre);
  }
  /** Read the calculation ``id`` and its values (again after an extraction: the tab stays). */
  async function load(id) {
    doc = await api("db/x/calc?" + q({ path, calc: id }));
    // the page's title names the type in words; a document opened from it (a tab) by the keyword alone
    doc.title = `${doc.calc.calc_type_label || doc.calc.type_label}${doc.calc.file ? ` · ${doc.calc.file}` : ""}`;
    doc.short = `${doc.calc.type_label}${doc.calc.file ? ` · ${doc.calc.file}` : ""}`;
    res = null;
    render();
    res = await api("properties/run?" + q({ db: path, calc: id }));
    if (PU && tab === "Results") render();
  }
  return {
    async open(p, id) {
      path = p;
      await css;
      root.innerHTML = `<p class="insp-hint"><span class="spinner"></span> Reading ${esc(id)}…</p>`;
      filter = ""; busy = null;
      await load(id);
      const first = root.querySelector(`[data-tab="${tab}"]`);
      if (first) first.focus({ preventScroll: true });
      return doc;
    },
    tab: (t) => { tab = t; render(); },
    state: () => doc && { calc: doc.calc_id, tab, rows: res ? res.rows.length : null, run: res ? res.run : null,
      sources: [...root.querySelectorAll(".dbc-plot[data-kind]")].flatMap((s) => (s.dataset.kinds || s.dataset.kind).split(" ")
        .map((k) => [k, s.dataset.source || null, Number(s.dataset.traces || 0)])) },
  };
}
