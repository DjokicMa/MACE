/* The Database explorer's Compare (DB_UX_AUDIT §3.4): 2 to 6 calculations side by side.
 *   Values: the union of their rows (mace/properties/rows.compare, as mace database --action compare --calcs A,B
 *     --json prints them), grouped as the Properties tab; energies only across calculations of one method (equal
 *     method fingerprints), else one line in the energy block's place (energy_note) and the reason; "differences
 *     only"; each column headed by its run (material, type, code), its method and the kind of cell its rows are of;
 *   Plots: their band structures overlaid at the valence band maximum, their DOS, from the database or the files
 *     (db/x/plot; only the kinds each run stores, `plots`), one ink per run, phonons in cm⁻¹;
 *   Structures: the lattice rows side by side, and each calculation's output to open.
 * Server: db/x/compare, db/x/plot. */
import * as PK from "../../plotkit.js";
import { acadChip } from "./calc.js";

const TABS = ["Values", "Plots", "Structures"];
// axis lines in the line color of the theme, as the band viewer draws them (docs/bandfig.js: --line)
const axisLook = () => { const g = getComputedStyle(document.body).getPropertyValue("--line").trim(); return g ? { gridcolor: g, zerolinecolor: g, linecolor: g } : {}; };
// a label in plot markup (E<sub>D3</sub>) as HTML: only its sub- and superscripts are kept
const labelHtml = (esc, label) => esc(label || "").replace(/&lt;(\/?)(sub|sup)&gt;/g, "<$1$2>");
// a 503 {busy} answer (a job is recording its result) is not "no data": asked again after 1, 2 and 4 s (the
// Materials view's retry, table.js untilFree), then said
const isBusy = (e) => e && e.status === 503 && e.data && e.data.busy;
const BUSY_WAITS = [1000, 2000, 4000];
const BUSY_TEXT = "The database is busy (a job is recording its result): open Plots again in a moment.";
// the figure's config: Plotly's mode bar on hover, without its camera (Open as Plot's exports are the plot document's)
const CMP_CONFIG = { displaylogo: false, responsive: true, displayModeBar: "hover", modeBarButtonsToRemove: ["toImage"] };
// below this width of the figure the panels stack (bands over DOS); the figure is never lower than MIN_H
const STACK_W = 900, MIN_H = 420;
// the panels a set of runs can need, in their order: [kind, domain, the energy or frequency axis title]
const PANELS = [["band", "electronic", "E − E<sub>VBM</sub> (eV)"], ["band", "phonon", "Frequency (cm<sup>−1</sup>)"],
  ["dos", "electronic", "E − E<sub>F</sub> (eV)"], ["dos", "phonon", "Frequency (cm<sup>−1</sup>)"]];
// a run's ink: the theme's series colors of the band plots (tokens.css --plot-1 to --plot-10)
const ink = (i) => { const n = `--plot-${(i % 10) + 1}`, M = window.MACE;
  return (M && M.plotVar ? M.plotVar(n, "band") : "") || getComputedStyle(document.body).getPropertyValue(n).trim(); };

export function createCompare(host, H) {
  const { api, q, esc } = H;
  let doc = null, tab = "Values", diffOnly = false, path = null, got = null, stacked = null;
  host.innerHTML = `<div class="dbcmp" aria-label="Compare"></div>`;
  const root = host.querySelector(".dbcmp");
  // a column's run: material, calculation type in words, the code by its prose name (i1's fields)
  const runWords = (c) => [c.material_id, c.calc_type_label || c.type_label, c.code_name].filter(Boolean).join(" · ");
  const head = () => `<tr><th scope="col">Property</th>${doc.calcs.map((c) => `<th scope="col"><button class="link-btn" data-calc="${esc(c.calc_id)}">${esc(runWords(c))}</button>
    <div class="muted small dbcmp-method">${esc(c.method_name || c.method || "method not recorded")}${acadChip(esc, c)}</div>${c.cell_kind ? `<div class="muted small dbcmp-cell">${esc(c.cell_kind)}</div>` : ""}</th>`).join("")}</tr>`;
  function values() {
    let rows = doc.rows;
    // values in units without a conversion are neither equal nor different: never marked, and kept in both lists
    const differ = (r) => !r.mixed_units && new Set(r.values.map((v) => v ?? "")).size > 1;
    if (diffOnly) rows = rows.filter((r) => differ(r) || r.mixed_units);
    const span = doc.calcs.length + 1;
    let html = "", group = null;
    if (doc.energy_note) {        // runs of different methods: one line where the energies would be
      group = "Energy";
      html += `<tr class="prp-gh"><th colspan="${span}" scope="rowgroup">Energy</th></tr><tr class="dbcmp-note"><td colspan="${span}" class="muted">${esc(doc.energy_note)}</td></tr>`;
    }
    for (const r of rows) {
      if (r.group !== group) { group = r.group; html += `<tr class="prp-gh"><th colspan="${span}" scope="rowgroup">${esc(group)}</th></tr>`; }
      html += `<tr data-name="${esc(r.name)}"${differ(r) ? ' class="differs"' : ""}${r.mixed_units ? ' title="These runs store the value in units that MACE cannot convert into each other"' : ""}><th scope="row">${r.label ? labelHtml(esc, r.label) : esc(r.label_plain)}${r.unit_text ? ` <span class="muted">(${esc(r.unit_text)})</span>` : ""}</th>` +
        r.values.map((v) => `<td class="num">${v === null || v === undefined || v === "" ? "—" : esc(v)}</td>`).join("") + "</tr>";
    }
    return `${doc.reason ? `<p class="muted small dbcmp-reason">${esc(doc.reason.charAt(0).toUpperCase() + doc.reason.slice(1))}.</p>` : ""}
      <table class="an-table dbcmp-table" aria-label="Values"><thead>${head()}</thead><tbody>${html}</tbody></table>`;
  }
  function structures() {
    const lat = doc.rows.filter((r) => /^(primitive|crystallographic)_(a|b|c|alpha|beta|gamma|cell_volume|cell_area|cell_length)$|^density$/.test(r.name));
    return `<table class="an-table dbcmp-table" aria-label="Lattice"><thead>${head()}</thead><tbody>${lat.map((r) => `<tr><th scope="row">${r.label ? labelHtml(esc, r.label) : esc(r.label_plain)}${r.unit_text ? ` <span class="muted">(${esc(r.unit_text)})</span>` : ""}</th>${r.values.map((v) => `<td class="num">${esc(v ?? "—")}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  }
  /** The band and DOS payloads of the runs, each asked once and only for the kinds the run stores (`plots`), all at
   *  once; "Reading…" beside the figure (never in it: a busy retry keeps the figure) until they are in. */
  async function plots() {
    const fig = root.querySelector(".dbcmp-fig");
    const reading = document.createElement("p");
    reading.className = "insp-hint dbcmp-reading";
    reading.innerHTML = `<span class="spinner"></span> Reading…`;
    fig.before(reading);
    if (!window.Plotly && window.MACE && window.MACE.loadPlotly) await window.MACE.loadPlotly();
    let busy = false;
    const ask = async (c, kind) => {
      for (let k = 0; ; k++) {
        try { return await api("db/x/plot?" + q({ path, calc: c.calc_id, kind })); } catch (e) {
          if (!isBusy(e) || k >= BUSY_WAITS.length) throw e;
          await new Promise((r) => setTimeout(r, BUSY_WAITS[k]));
        }
      }
    };
    const jobs = [];
    for (const kind of ["band", "dos"]) {
      doc.calcs.forEach((c, i) => {
        if (!(c.plots || []).includes(kind)) return;
        jobs.push(ask(c, kind).then((d) => ({ kind, i, d }), (e) => { busy = busy || isBusy(e); return null; }));
      });
    }
    got = (await Promise.all(jobs)).filter(Boolean);
    reading.remove();
    if (!fig.isConnected) return;
    if (!got.length) { fig.innerHTML = `<p class="muted">${busy ? BUSY_TEXT : "None of these calculations has a band structure or DOS stored or in this folder."}</p>`; return; }
    if (busy) fig.insertAdjacentHTML("beforebegin", `<p class="muted small dbcmp-busy">${BUSY_TEXT}</p>`);
    if (!window.Plotly) { fig.textContent = "Plots need plotly."; return; }
    stacked = null;
    await draw(fig);
    watch(fig);
  }
  /** The figure from the payloads read: one panel per kind and domain present, each with its own axes; one ink per
   *  run and its name once in the legend; the panels side by side, stacked below STACK_W px of width. */
  async function draw(fig) {
    const used = PANELS.filter(([kind, domain]) => got.some((g) => g.kind === kind && (g.d.domain === "phonon" ? "phonon" : "electronic") === domain));
    const n = used.length;
    stacked = fig.clientWidth > 0 && fig.clientWidth < STACK_W && n > 1;
    const traces = [], named = new Set(), f = PK.PHONON_UNITS["cm-1"];
    const layout = { grid: { rows: stacked ? n : 1, columns: stacked ? 1 : n, pattern: "independent", ygap: 0.18, xgap: 0.12 },
      margin: { l: 64, r: 12, t: 8, b: 44 }, height: Math.max(MIN_H, stacked ? 300 * n : MIN_H), showlegend: true,
      legend: { orientation: "h", x: 0, xanchor: "left", y: -0.12, yanchor: "top" },
      // the plot surface as the plot document has it (see-through on the theme's own, else the forced one)
      ...(window.MACE && window.MACE.plotPaper ? window.MACE.plotPaper() : {}), font: { color: getComputedStyle(document.body).color } };
    used.forEach(([kind, domain, title], p) => {
      const s = p ? String(p + 1) : "", ph = domain === "phonon";
      const dosTitle = ph ? "DOS (states/cm<sup>−1</sup>)" : "DOS (states/eV)";
      layout[`xaxis${s}`] = { ...axisLook(), ...(kind === "band" ? { showticklabels: false } : { title: { text: title } }) };
      layout[`yaxis${s}`] = { ...axisLook(), title: { text: kind === "band" ? title : dosTitle } };
      for (const { i, d } of got.filter((g) => g.kind === kind && (g.d.domain === "phonon" ? "phonon" : "electronic") === domain)) {
        const c = doc.calcs[i], name = c.head || runWords(c), line = { color: ink(i), width: 1.2 };
        const one = { mode: "lines", line, name, legendgroup: c.calc_id, xaxis: `x${s}`, yaxis: `y${s}` };
        const show = () => { const first = !named.has(c.calc_id); named.add(c.calc_id); return first; };
        if (kind === "band") {
          // aligned at the valence band maximum (E_F for a metal): the highest band energy at or below 0; phonon
          // branches as they are, in cm⁻¹
          const vbm = ph ? 0 : Math.max(...(d.up || []).flat().filter((y) => y <= 0.01), -1e9);
          const shift = vbm > -1e8 ? vbm : 0, k = ph ? f : 1;
          (d.up || []).forEach((b) => traces.push({ ...one, x: d.x, y: b.map((y) => (y - shift) * k), showlegend: show() }));
        } else {
          (d.projections || []).slice(0, 1).forEach((pr) => traces.push({ ...one, x: ph ? d.energy.map((e) => e * f) : d.energy,
            y: ph ? pr.up.map((v) => v / f) : pr.up, showlegend: show() }));
        }
      }
    });
    await window.Plotly.react(fig, traces, layout, CMP_CONFIG);
    if (fig.clientWidth && Math.abs(fig._fullLayout.width - fig.clientWidth) > 2) await window.Plotly.Plots.resize(fig);
    fig.dataset.traces = String(traces.length);
    fig.dataset.panels = used.map(([k, dm]) => `${k}:${dm}`).join(" ");
    fig.dataset.stacked = String(stacked);
  }
  // the figure takes its box's width (one pass per frame), its panels stacked or side by side again when the width
  // crosses STACK_W; a theme switch draws the figure again in the theme's inks
  let sized = null, queued = false;
  function watch(fig) {
    if (typeof ResizeObserver !== "function") return;
    if (sized) sized.disconnect();
    sized = new ResizeObserver(() => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        if (!fig.isConnected || !got || !fig._fullLayout) { sized.disconnect(); return; }
        const want = fig.clientWidth > 0 && fig.clientWidth < STACK_W && fig.dataset.panels.split(" ").length > 1;
        if (want !== stacked) draw(fig);
        else if (fig.clientWidth && Math.abs(fig._fullLayout.width - fig.clientWidth) > 2) window.Plotly.Plots.resize(fig);
      });
    });
    sized.observe(fig);
  }
  const retheme = () => {
    const fig = root.querySelector(".dbcmp-fig");
    if (root.isConnected && tab === "Plots" && got && fig && fig._fullLayout) draw(fig);
  };
  document.addEventListener("mace-theme", retheme);
  document.addEventListener("mace-colors", retheme);
  function render() {
    root.innerHTML = `<div class="dbm-top"><h2 class="dbm-title">Compare ${doc.calcs.length} calculations</h2>
      <span class="dbm-acts"><label><input type="checkbox" data-act="diff"${diffOnly ? " checked" : ""}> Differences only</label></span></div>
      <div class="dbx-seg" role="tablist" aria-label="Compare">${TABS.map((t) => `<button role="tab" data-tab="${t}" aria-selected="${tab === t}">${t}</button>`).join("")}</div>
      <div class="dbcmp-body" role="tabpanel" aria-label="${esc(tab)}">${tab === "Values" ? values() : tab === "Structures" ? structures() : `<div class="dbcmp-fig" role="img" aria-label="Band structures and DOS overlaid"></div>`}</div>`;
    if (tab === "Plots") plots();
  }
  root.addEventListener("click", (e) => {
    const t = e.target.closest("[data-tab]");
    if (t) { tab = t.dataset.tab; render(); return; }
    const c = e.target.closest("[data-calc]");
    if (c) H.openCalc(c.dataset.calc);
  });
  root.addEventListener("change", (e) => { if (e.target.dataset.act === "diff") { diffOnly = e.target.checked; render(); } });
  return {
    async open(p, ids) {
      path = p;
      got = null;
      root.innerHTML = `<p class="insp-hint"><span class="spinner"></span> Reading ${ids.length} calculations…</p>`;
      doc = await api("db/x/compare?" + q({ path, calcs: ids.join(",") }));
      render();
      return doc;
    },
    doc: () => doc,
  };
}
