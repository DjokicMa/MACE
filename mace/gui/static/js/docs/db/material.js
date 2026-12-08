/* The Database explorer's Material page and the flat Calculations view (DB_UX_AUDIT §3.2, §3.5).
 * Material page: the header (Hill formula, dimensionality, symmetry, codes, runs, last finished), the Key results
 * (mace/properties/rows.key_results: each value names its calculation and method), and the calculations as a
 * Lineage tree (parents recorded or inferred; an inferred edge dashed, "inferred from matching geometry"), a
 * Timeline (the runs' own dates) or a Table. Tens of calculations stay readable: "newest per type and method" by
 * default (repeats folded into "SP × 3 (newest shown)"), "Show all N", a filter box. Click a calculation for its
 * page; Ctrl- or Shift-click selects up to six for Compare. A material whose runs hold two or more magnetic
 * orderings of one method has a "Magnetic orderings" card between Key results and Calculations (orderingsCard).
 * Server: db/x/material, db/x/calcs. */
import { grayReason, grayedWhy, hiddenSentence } from "./table.js";
import { dialog } from "../../ui.js";

const MAX_COMPARE = 6;
// what Compare needs, its tooltip and, while it is grayed, its description (words rule 9): the Material page's, the
// Calculations view's
const CMP_WHY = "Check 2 to 6 calculations (or Ctrl- or Shift-click them)";
const DBL_CMP_WHY = "Ctrl- or Shift-click 2 to 6 calculations";
// the Timeline's lanes, by calculation type
const FAMILY = { OPT: "Optimization", SP: "Electronic", BAND: "Electronic", DOSS: "Electronic", ORBITALS: "Electronic", COOP: "Electronic", XFAC: "Structure", SPOLBP: "Electronic",
  CPHF: "Electronic", "CHARGE+POTENTIAL": "Volumetric", FREQ: "Vibrational", QHA: "Vibrational", ELASTIC: "Mechanical",
  EOS: "Mechanical", TRANSPORT: "Transport", MD: "Dynamics" };
// every family of FAMILY has its lane (an XFAC run, Structure, had none and was not drawn: F2-EXPL-LAYOUT)
const LANES = ["Optimization", "Electronic", "Vibrational", "Mechanical", "Transport", "Volumetric", "Structure", "Dynamics",
  "Other"];

const day = (t) => String(t || "").replace("T", " ").slice(0, 16);
const date = (t) => String(t || "").slice(0, 10);
const labelHtml = (esc, label) => esc(label || "").replace(/&lt;(\/?)(sub|sup)&gt;/g, "<$1$2>");
function wall(s) {
  if (s === null || s === undefined) return "—";
  s = Number(s);
  return s < 120 ? `${s.toFixed(s < 10 ? 1 : 0)} s` : s < 7200 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(1)} h`;
}
const statusIcon = (st) => (st === "completed" ? "✓" : st === "failed" ? "✗" : "…");
// a machine-learned pre-screen's mark in its Type cell (shown at every width: the Code column gives way when narrow)
const screenChip = (esc, c) => (c.screen ? ` <span class="chip dbl-screen" title="Machine-learned pre-screen: not counted in the calculations">pre-screen</span>` : "");
// an academic-only model's run (the payload's academic: {date}): a chip after its method, the name alone before it
const acadChip = (esc, c) => (c && c.academic ? ` <span class="chip db-acad" title="${esc(`Academic-license model; acknowledged ${c.academic.date || "(no date recorded)"}.`)}">Academic</span>` : "");
export const methodHtml = (esc, c) => `${esc((c.academic && c.method_name) || c.method || "")}${acadChip(esc, c)}`;
const NOTE_LIMIT = "Compare takes up to 6 runs.";
const NOTE_FROM = "Check one to five more runs, then Compare.";

/** The header line of a material (the Material page, the Calculation page). */
export function headerHtml(esc, m) {
  const formula = m.formula_note ? `<span title="${esc(m.formula_note)}">—</span>`
    : `${esc(m.reduced_formula || m.formula || "")}${m.z > 1 ? ` <span class="muted">Z = ${m.z}</span>` : ""}`;
  const runs = m.runs ? `${m.runs.total} calculation${m.runs.total === 1 ? "" : "s"} (${m.runs.finished} finished)` : "";
  return `<div class="dbm-head"><span class="dbm-formula">${formula}</span>` +
    [`<span title="${esc(m.dim_word || "")}">${esc(m.dim_label || "")}</span>`, `<span title="${esc(m.symmetry_title || "")}">${esc(m.symmetry || "")}</span>`,
      ...(m.codes || []).map((c) => `<span class="badge">${esc(c)}</span>`), `<span>${esc(runs)}</span>`,
      m.finished_at ? `<span>last finished ${esc(date(m.finished_at))}</span>` : ""].filter((x) => x && !/^<span[^>]*><\/span>$/.test(x)).join(" · ") + "</div>";
}

/** The timeline's axis: runs less than a day apart form one stretch drawn to its own time scale; a longer idle stretch
 * between them is a short break (GAP_W of the width, labeled with its length), so months between two batches of
 * runs do not push every bar into one corner. {at(time) -> 0..1, segs: [{a, x}], gaps: [{x, w, text}]} */
const IDLE = 24 * 3600e3, GAP_W = 0.04;
const ymd = (ms) => { const d = new Date(ms); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; };
function timeAxis(spans) {
  const cl = [];
  for (const [a, b] of [...spans].sort((p, q) => p[0] - q[0])) {
    const last = cl[cl.length - 1];
    if (last && a - last[1] <= IDLE) last[1] = Math.max(last[1], b);
    else cl.push([a, b]);
  }
  // each stretch keeps a margin of a twentieth of its length (an hour at least) on both sides: one short run is a
  // short bar, not the whole stretch
  for (const c of cl) { const pad = Math.max(3600e3, 0.05 * (c[1] - c[0])); c[0] -= pad; c[1] += pad; }
  const total = cl.reduce((n, [a, b]) => n + Math.max(b - a, 1), 0), room = 1 - (cl.length - 1) * GAP_W;
  let x = 0;
  const segs = cl.map(([a, b]) => {
    // half of the room shared evenly, half by duration: a short stretch stays visible
    const w = room * (0.5 / cl.length + 0.5 * Math.max(b - a, 1) / total), s = { a, b, x, w };
    x += w + GAP_W;
    return s;
  });
  const gaps = segs.slice(1).map((s, i) => {
    const d = (s.a - segs[i].b) / (24 * 3600e3);
    return { x: segs[i].x + segs[i].w, w: GAP_W, text: d >= 60 ? `${Math.round(d / 30.44)} months` : `${Math.round(d)} days` };
  });
  const at = (t) => {
    const s = segs.find((g) => t <= g.b) || segs[segs.length - 1];
    return s.x + s.w * Math.min(1, Math.max(0, (t - s.a) / Math.max(s.b - s.a, 1)));
  };
  return { at, segs, gaps };
}

export function createMaterial(host, H) {
  const { api, q, esc, icon } = H;
  // chosen: the view the user picked (Lineage by default when any edge exists, else Table)
  // selected: the runs checked for Compare (check boxes, or Ctrl- and Shift-click); note: the line beside Compare
  let doc = null, mode = "lineage", chosen = null, showAll = false, filter = "", selected = [], note = "";
  host.innerHTML = `<div class="dbm" aria-label="Material"></div>`;
  const root = host.querySelector(".dbm");

  /** The calculations shown: newest per type and method unless Show all; the folded repeats counted. The newest
   * finished run leads its group and the older runs fold under it; a run newer than it that did not finish (failed,
   * running) is a row of its own, never folded under the finished one or hiding it. */
  function visible() {
    let cs = doc.calculations.filter((c) => !filter || [c.type_label, c.calc_type_label, c.method, c.status, c.calc_id, c.file].join(" ").toLowerCase().includes(filter));
    const groups = new Map();
    for (const c of cs) {
      const k = `${c.type_label}|${c.method || ""}|${c.code || ""}`;
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k).push(c);
    }
    if (showAll) return { cs, folded: new Map() };
    const keep = [], folded = new Map();
    for (const list of groups.values()) {
      // oldest first from the server: the newest finished run, else the newest run
      const done = list.filter((c) => c.status === "completed");
      const lead = done.length ? done[done.length - 1] : list[list.length - 1];
      const newer = list.slice(list.indexOf(lead) + 1);
      keep.push(lead, ...newer);
      const n = list.length - newer.length;
      if (n > 1) folded.set(lead.calc_id, n);
    }
    const order = new Map(cs.map((c, i) => [c.calc_id, i]));
    keep.sort((a, b) => order.get(a.calc_id) - order.get(b.calc_id));
    return { cs: keep, folded };
  }
  /** A run's check box for Compare: a sibling before its node or in its table row, never inside a button. */
  function pick(c) {
    return `<input type="checkbox" class="dbm-pick" data-pick="${esc(c.calc_id)}"${selected.includes(c.calc_id) ? " checked" : ""} aria-label="${esc(`Compare ${c.calc_type_label || c.type_label} ${c.calc_id}`)}">`;
  }
  function node(c, folded) {
    const sel = selected.includes(c.calc_id);
    const key = c.key ? ` <span class="dbm-kv">${labelHtml(esc, c.key.label)} ${esc(c.key.display)}${c.key.unit_text ? ` ${esc(c.key.unit_text)}` : ""}</span>` : "";
    const n = folded && folded.get(c.calc_id);
    // the failure in words from the payload's error_text (no class table here)
    const failed = c.error_text && c.status !== "completed" ? ` <span class="bad small">Failed: ${esc(c.error_text)}</span>` : "";
    return `<button type="button" class="dbm-node ${esc(c.status || "")}${sel ? " sel" : ""}" data-calc="${esc(c.calc_id)}" tabindex="-1"
      title="${esc(`${c.calc_id}${c.file ? ` · ${c.file}` : ""}`)}"><span class="dbm-st" aria-label="${esc(c.status || "")}">${statusIcon(c.status)}</span>
      <b>${esc(c.calc_type_label || c.type_label)}${n ? ` × ${n} <span class="muted">(newest shown)</span>` : ""}</b>` +
      `${c.method ? ` <span class="chip">${esc((c.academic && c.method_name) || c.method)}</span>${acadChip(esc, c)}` : ""}${new Set(doc.calculations.map((x) => x.code_label || x.code)).size > 1 ? ` <span class="badge">${esc(c.code_label || c.code || "")}</span>` : ""}${key}` +
      ` <span class="muted small">${esc(date(c.completed_at))}${c.dates ? " (file time)" : ""}</span>${failed}</button>`;
  }
  function lineage(cs, folded) {
    const ids = new Set(cs.map((c) => c.calc_id));
    const kids = new Map();
    for (const c of cs) {
      const p = c.parent && ids.has(c.parent) ? c.parent : null;
      if (!kids.has(p)) kids.set(p, []);
      kids.get(p).push(c);
    }
    const walk = (c, depth) => {
      const edge = depth ? `<span class="dbm-edge ${c.edge === "inferred" ? "inferred" : "recorded"}" title="${c.edge === "inferred" ? "inferred from matching geometry" : "recorded by the run's workflow"}" aria-hidden="true"></span>` : "";
      const below = kids.get(c.calc_id) || [];
      return `<li role="treeitem" aria-level="${depth + 1}" aria-expanded="${below.length ? "true" : "false"}" data-edge="${esc(depth ? c.edge || "" : "")}">${edge}${pick(c)}${node(c, folded)}` +
        (below.length ? `<ul role="group">${below.map((k) => walk(k, depth + 1)).join("")}</ul>` : "") + "</li>";
    };
    return `<ul class="dbm-tree" role="tree" aria-label="Calculations by parent">${(kids.get(null) || []).map((c) => walk(c, 0)).join("")}</ul>`;
  }
  function timeline(cs) {
    const t = (c) => Date.parse(String(c.started_at || c.completed_at || "").replace(" ", "T"));
    const end = (c) => Math.max(t(c), Date.parse(String(c.completed_at || "").replace(" ", "T")) || t(c));
    const dated = cs.filter((c) => Number.isFinite(t(c))).sort((a, b) => t(a) - t(b));
    if (!dated.length) return `<p class="muted">No dates are recorded for these calculations.</p>`;
    const ax = timeAxis(dated.map((c) => [t(c), end(c)]));
    const pct = (x) => (x * 96).toFixed(2);
    const gaps = ax.gaps.map((g) => `<span class="dbm-gap" style="left:${pct(g.x)}%;width:${pct(g.w)}%" aria-hidden="true"></span>`).join("");
    const lanes = LANES.filter((l) => dated.some((c) => (FAMILY[c.calc_type] || "Other") === l));
    // each bar: its number in the list below, the status color, 14 px at least; bars that would overlap stack in
    // their lane (a bar's own row is the first one whose last bar ends before it starts, with room for 14 px)
    const num = new Map(dated.map((c, i) => [c.calc_id, i + 1]));
    const MIN = 0.06;          // a 14 px bar and its number beside it, in a lane 350 px wide or wider
    return `<div class="dbm-time" role="group" aria-label="Calculations by date">${lanes.map((l) => {
      const ends = [];
      const bars = dated.filter((c) => (FAMILY[c.calc_type] || "Other") === l).map((c) => {
        const a = ax.at(t(c)), b = ax.at(end(c));
        let row = ends.findIndex((e) => e <= a);
        if (row < 0) { row = ends.length; ends.push(0); }
        ends[row] = Math.max(b, a + MIN) + 0.005;
        return `<button type="button" class="dbm-bar ${esc(c.status || "")}" data-calc="${esc(c.calc_id)}" data-row="${row}" style="left:${pct(a)}%;width:max(14px, ${pct(b - a)}%);top:${3 + 16 * row}px"
          title="${esc(`${num.get(c.calc_id)}. ${c.calc_type_label || c.type_label} · ${c.status || ""} · ${day(c.started_at)} → ${day(c.completed_at)}`)}"><span class="dbm-bar-n" aria-hidden="true">${num.get(c.calc_id)}</span><span class="sr">${esc(`${num.get(c.calc_id)}. ${c.calc_type_label || c.type_label}, ${c.status || ""}`)}</span></button>`;
      }).join("");
      return `<div class="dbm-lane"><span class="dbm-lane-h">${esc(l)}</span><div class="dbm-lane-b" style="height:${2 + 16 * Math.max(1, ends.length) + 2}px">${gaps}${bars}</div></div>`;
    }).join("")}
      <div class="dbm-lane dbm-axis" aria-hidden="true"><span class="dbm-lane-h"></span><div class="dbm-axis-b">${ax.segs.map((s) =>
        `<span class="dbm-tick" style="left:${pct(s.x)}%">${esc(ymd(s.a))}</span>`).join("")}${ax.gaps.map((g) =>
        `<span class="dbm-gap-l" style="left:${pct(g.x + g.w / 2)}%" title="${esc(g.text)} without a run">${esc(g.text)}</span>`).join("")}</div></div>
      <ol class="dbm-order">${dated.map((c) => `<li data-calc-order="${esc(c.calc_id)}">${esc(day(c.started_at || c.completed_at))} ${esc(c.calc_type_label || c.type_label)}</li>`).join("")}</ol></div>`;
  }
  /** The timeline's numbers: inside a bar wide enough for its number, else beside it. */
  function fitNumbers() {
    for (const b of root.querySelectorAll(".dbm-bar")) {
      const n = b.querySelector(".dbm-bar-n");
      if (!n) continue;
      b.classList.remove("n-out");
      const r = b.getBoundingClientRect(), t = n.getBoundingClientRect();
      b.classList.toggle("n-out", t.right > r.right - 2 || t.left < r.left);
    }
  }
  function tableHtml(cs, folded) {
    // the Type cell is narrow: the keyword alone (the long name is its title); a folded row says "× N" as the node does
    return `<table class="an-table dbm-table" aria-label="Calculations"><thead><tr><th class="c-pick"><span class="sr">Compare</span></th><th>Type</th><th class="c-code">Code</th><th>Method</th><th>Status</th><th class="c-started">Started</th>
      <th class="c-wall">Wall time</th><th class="c-key">Key result</th><th class="c-parent">Parent</th><th>Files</th></tr></thead><tbody>${cs.map((c) => `<tr data-calc="${esc(c.calc_id)}" tabindex="-1">
      <td class="c-pick">${pick(c)}</td><td><button type="button" class="link-btn" data-calc="${esc(c.calc_id)}" title="${esc(c.calc_type_label || "")}">${esc(c.type_label)}</button>${folded && folded.get(c.calc_id) ? ` <span class="muted">× ${folded.get(c.calc_id)}</span>` : ""}${screenChip(esc, c)}</td><td class="c-code">${esc(c.code_label || c.code || "")}</td><td>${methodHtml(esc, c)}</td>
      <td><span class="status ${esc(c.status || "")}">${esc(c.status || "")}</span></td><td class="c-started">${esc(day(c.started_at))}</td><td class="num c-wall">${esc(wall(c.wall_time_s))}</td>
      <td class="c-key">${c.key ? `${labelHtml(esc, c.key.label)} <span class="nw">${esc(c.key.display)} ${esc(c.key.unit_text || "")}</span>` : ""}</td>
      <td class="c-parent">${c.parent ? `<span title="${esc(`${c.parent}${c.edge === "inferred" ? ", inferred from matching geometry" : ", recorded"}`)}">${esc(c.parent_label || c.parent)}${c.edge === "inferred" ? " (inferred)" : ""}</span>` : "—"}</td>
      <td>${c.output_rel ? `<button type="button" class="link-btn" data-open="${esc(c.output_rel)}" title="Open Output"><span class="c-long">Open </span>Output</button>` : ""} ${c.input_rel ? `<button type="button" class="link-btn" data-open="${esc(c.input_rel)}" title="Open Input"><span class="c-long">Open </span>Input</button>` : ""}${!c.output_rel && !c.input_rel ? `<span class="muted small">not in this folder</span>` : ""}</td></tr>`).join("")}</tbody></table>`;
  }
  /** Key results: the primary method's rows (the heading names the method: no method on them), a, b and c in one row
   * when one run gives them; every other method's rows folded under one closed "Other methods (N)". */
  function keyRows(k) {
    const out = [];
    for (const r of k) {
      const last = out[out.length - 1];
      const abc = ["b", "c"].includes(r.family) && last && last.cell && last.calc_id === r.calc_id && last.method === r.method
        && last.unit_text === r.unit_text && last.family === (r.family === "b" ? "a" : "a,b");
      if (abc) {
        last.family += "," + r.family;
        last.labels.push(r.label);
        last.displays.push(r.display);
      } else out.push({ ...r, cell: ["a"].includes(r.family), labels: [r.label], displays: [r.display] });
    }
    return out.map((r) => {
      // "a (primitive)", "b (primitive)" -> "a, b (primitive)": the cell's words once
      const tail = (s) => (s.match(/ \(.*\)$/) || [""])[0];
      const label = r.labels.length > 1 && r.labels.every((x) => tail(x) === tail(r.labels[0]))
        ? r.labels.map((x) => x.slice(0, x.length - tail(x).length)).join(", ") + tail(r.labels[0]) : r.labels.join(", ");
      return `<tr class="${r.primary ? "" : "other"}" data-family="${esc(r.family)}"><th scope="row">${labelHtml(esc, label)}</th>
      <td class="num">${r.displays.length > 1 && r.displays.every((d) => d === r.displays[0]) ? `${esc(r.displays[0])}${r.unit_text ? ` <span class="muted">${esc(r.unit_text)}</span>` : ""} <span class="muted small">(each)</span>` : r.displays.map((d) => esc(d)).join(", ") + (r.unit_text ? ` <span class="muted">${esc(r.unit_text)}</span>` : "")}${r.note ? ` <span class="muted small">(${esc(r.note)})</span>` : ""}</td>
      <td class="dbm-kt"><button type="button" class="link-btn" data-calc="${esc(r.calc_id)}" title="${esc(r.calc_id)}">${esc(r.type_label)}</button></td>
      <td class="muted small dbm-src">${r.primary ? "" : `${methodHtml(esc, r)} (other method)&nbsp;· `}${esc(date(r.completed_at))}</td></tr>`;
    }).join("");
  }
  function keyCard() {
    const k = doc.key_results.rows;
    if (!k.length) return `<p class="muted">No finished calculation of this material stores a headline value yet.</p>`;
    const own = k.filter((r) => r.primary), other = k.filter((r) => !r.primary);
    const n = new Set(other.map((r) => r.method)).size;
    return (own.length ? `<table class="kv dbm-keys" aria-label="Key results"><tbody>${keyRows(own)}</tbody></table>` : "") +
      (n ? `<details class="dbm-other"><summary>Other methods (${n})</summary><table class="kv dbm-keys dbm-keys-other" aria-label="Key results of the other methods"><tbody>${keyRows(other)}</tbody></table></details>` : "");
  }
  /** Magnetic orderings (mace/properties/rows.orderings): one table per group of comparable runs (one code, method,
   * set of numerical settings and calculation type), sorted by the energy per formula unit against the lowest; the
   * lowest row marked by its text and weight; a run that did not keep its order flagged by a mark with its name, a
   * tint and its sentence under the row. Symmetry, Cell and From fold under the row below 900 px of the page, and Set,
   * Net moment and Largest site moment too below 700 px (a word never breaks inside itself). Under the tables, each
   * workflow that chose among these orderings: "Workflow <label> continued with AFM-2." and the decision's warning. */
  function orderingsCard() {
    const o = doc.orderings;
    if (!o || !o.groups || !o.groups.length) return "";
    const table = (g, gi) => {
      const rows = g.rows.map((r) => {
        const mark = r.changed ? `<span class="dbm-ord-mark" role="img" aria-label="Order changed" title="Order changed">⚠</span> ` : "";
        const fold = `<span class="dbm-ord-fold2-t">Set ${esc(r.set)} · Net ${esc(r.net)} μB/f.u. · Largest site moment ${esc(r.max_site)} μB</span>` +
          `<span class="dbm-ord-fold-t">${esc(r.symmetry)} · Cell ${esc(r.cell)} · From <button type="button" class="link-btn" data-calc="${esc(r.calc_id)}" title="${esc(r.calc_id)}">${esc(r.type_label)}</button></span>`;
        const kept = r.kept === false ? "Changed" : esc(r.kept_text) + (r.weak ? `, <span class="muted small">${esc(r.weak)}</span>` : "");
        return `<tr class="dbm-ord-row${r.lowest ? " low" : ""}${r.changed ? " chg" : ""}" data-calc="${esc(r.calc_id)}" data-ordering="${esc(r.ordering || "")}">
          <th scope="row">${mark}<button type="button" class="link-btn" data-calc="${esc(r.calc_id)}"${r.title ? ` title="${esc(r.title)}"` : ""}>${esc(r.label)}</button></th>
          <td class="c-fold2">${esc(r.set)}</td><td class="num">${esc(r.de)}${r.near ? ` <span class="muted small dbm-ord-near">${esc(r.near_text)}</span>` : ""}</td>
          <td class="num">${esc(r.e_vs_fm)}</td><td>${esc(r.state)}</td><td>${kept}</td><td class="num c-fold2">${esc(r.net)}</td><td class="num c-fold2">${esc(r.max_site)}</td>
          <td class="c-fold">${esc(r.symmetry)}</td><td class="c-fold">${esc(r.cell)}</td>
          <td class="c-fold"><button type="button" class="link-btn" data-calc="${esc(r.calc_id)}" title="${esc(r.calc_id)}">${esc(r.type_label)}</button></td></tr>
          <tr class="dbm-ord-sub${r.changed ? " has-note chg" : ""}"><td colspan="11">${r.changed ? `<span class="dbm-ord-note">${esc(r.kept_text)}</span>` : ""}${fold}</td></tr>`;
      }).join("");
      return `<div class="dbm-ord-group" data-group="${gi}"><div class="dbm-ord-cap"><span class="dbm-ord-cap-t">${esc(g.caption)}</span>
        <button type="button" class="tb-btn-text" data-act="ordcmp" data-ids="${esc(g.compare.join(","))}" title="Compare these ${g.compare.length} runs">${icon("columns-2")}<span>Compare</span></button></div>
        <table class="an-table dbm-ord-table" aria-label="${esc(`Magnetic orderings: ${g.caption}`)}"><thead><tr><th scope="col">Ordering</th><th scope="col" class="c-fold2">Set</th>
        <th scope="col" class="num" title="meV per formula unit, against the lowest of this table">ΔE vs lowest <span class="muted">(meV/f.u.)</span></th>
        <th scope="col" class="num" title="meV per formula unit, against the ferromagnetic run (stored)">E − E(FM) <span class="muted">(meV/f.u.)</span></th>
        <th scope="col">State reached</th><th scope="col">Kept</th><th scope="col" class="num c-fold2">Net moment <span class="muted">(μB/f.u.)</span></th>
        <th scope="col" class="num c-fold2">Largest site moment <span class="muted">(μB)</span></th><th scope="col" class="c-fold">Symmetry</th><th scope="col" class="c-fold">Cell</th><th scope="col" class="c-fold">From</th></tr></thead>
        <tbody>${rows}</tbody></table>
        ${g.lines.map((l) => `<p class="small dbm-ord-line${l.startsWith("Warning:") ? " warn" : " muted"}">${esc(l)}</p>`).join("")}</div>`;
    };
    return `<section class="dbm-card dbm-ord" aria-label="Magnetic orderings"><h3>Magnetic orderings</h3>
      <div class="dbm-ord-acts"><button type="button" class="tb-btn-text" data-act="ordcont">${icon("folder-open")}<span>Continue With…</span></button></div>${o.groups.map(table).join("")}
      ${(o.workflow_choice || []).map((w) => `<p class="small dbm-ord-wf">${esc(w.line)}</p>${w.warning ? `<p class="small dbm-ord-line warn">${esc(w.warning)}</p>` : ""}`).join("")}</section>`;
  }
  /** "Continue With…": the folder, the sequence and the orderings to go on with: the lowest and every
   * near-degenerate one (within the card's NEAR_MEV) with tick boxes, the lowest ticked, "All Orderings" ticking
   * every candidate; the copy is the command line's (db/x/orderings/copy: mace.magnetic.select.copy), its lines are
   * the answer; then Batch Setup or New Workflow on the folder. A material run in more than one code (o.codes:
   * rows.code_choices) asks for the code first, nothing ticked until then: energies of different codes are never
   * ranked together; the chosen code's table is then offered as one code's is, and the copy names the code. */
  /* a selection line as the dialog shows it: the command line's --code is the dialog's Code choice (FR rule 1) */
  const ordLine = (l) => String(l).replace(/ \(--code [\w-]+\)/g, "")
    .replace(/: give --code [\w-]+(?:(?:, | or )--code [\w-]+)* to select from one code's table/, ": choose a code to select from its table");
  function continueWith() {
    const o = doc.orderings, codes = o.codes || [];
    let ch = codes.length ? { selected: [], lines: [], group: null } : o.choices || { selected: [], lines: [] };
    const mid = doc.material.material_id, base = String(doc.db || "").split("/").slice(0, -1).join("/");
    const meV = (v) => String(Math.round(v * 10) / 10);
    const pickHtml = () => {
      const low = ch.selected[0] ? ch.selected[0].de_mev : 0;
      const near = (x) => x.de_mev - low <= o.near_mev + 1e-9;
      const name = (x, i) => (i === 0 ? `${x.label}, the lowest` : `${x.label}, ${meV(x.de_mev - low)} meV above the lowest`);
      const rowsHtml = ch.selected.map((x, i) => `<label class="dbm-ord-pick"${near(x) ? "" : " hidden"}><input type="checkbox" data-ord="${esc(x.ordering)}"${i === 0 ? " checked" : ""} aria-label="${esc(name(x, i))}">
      <span>${esc(x.label)}</span> <span class="muted small">${i === 0 ? "0 (lowest)" : `+${esc(meV(x.de_mev - low))} meV`}</span></label>`).join("");
      return `${ch.group ? `<fieldset class="dbm-ord-set"><legend>${esc(ch.group)}</legend>${rowsHtml}
        ${ch.selected.length > 1 ? `<button type="button" class="link-btn" data-act="ordall">All Orderings</button>` : ""}</fieldset>` : ""}
      ${ch.lines.map((l) => `<p class="muted small dbm-ord-left">${esc(ordLine(l))}</p>`).join("")}`;
    };
    const codeHtml = codes.length ? `<label class="dbm-ord-f">Code <select class="field" data-f="code" aria-label="Code">
        <option value="" selected>Choose a code…</option>${codes.map((c) => `<option value="${esc(c.code)}">${esc(c.name)}</option>`).join("")}</select></label>
      <p class="muted small dbm-ord-codes">${esc(mid)} was run in ${codes.length} codes; their energies are never ranked together. Choose the code whose table to go on with.</p>` : "";
    const body = `<div class="dbm-ord-dlg">
      <label class="dbm-ord-f">Folder <input class="field" data-f="dest" value="${esc((base ? base + "/" : "") + `magnetic-orderings-${mid}`)}" aria-label="Folder"></label>
      <label class="dbm-ord-f">Sequence <input class="field" data-f="seq" value="" placeholder="OPT,SP" aria-label="Sequence"></label>
      <p class="muted small">Leave the sequence empty to copy the files alone; with one, a workflow spec is written beside them.</p>
      ${codeHtml}<div class="dbm-ord-pickset">${pickHtml()}</div>
      <div class="dbm-ord-res" role="status"></div>
      <div class="dbm-ord-next" hidden><button type="button" class="tb-btn-text" data-act="ordbatch">Open in Batch Setup</button>
        <button type="button" class="tb-btn-text" data-act="ordwf">Plan a Workflow…</button></div></div>`;
    const d = dialog({ id: "dbm-ord-continue", title: `Continue With ${mid}`, body,
      foot: `<button type="button" class="btn" data-close-dlg>Cancel</button><button type="button" class="btn primary" data-act="ordcopy">Copy</button>` });
    let dest = null;
    const codeSel = d.querySelector("[data-f=code]");
    // Copy grayed says why, as its tooltip and its description (a hidden line its aria-describedby names): the code
    // still to choose, or no ordering to copy
    const copyOff = () => {
      const b = d.querySelector("[data-act=ordcopy]"), off = !ch.selected.length;
      b.disabled = off;
      const why = !off ? "" : codeSel && !codeSel.value ? "Choose the code whose table to go on with." : "There is no ordering to copy.";
      let line = d.querySelector("#dbm-ord-why");
      if (!line) { line = document.createElement("span"); line.id = "dbm-ord-why"; line.hidden = true; b.after(line); }
      line.textContent = why;
      if (why) { b.title = why; b.setAttribute("aria-describedby", "dbm-ord-why"); }
      else { b.removeAttribute("title"); b.removeAttribute("aria-describedby"); }
    };
    copyOff();
    if (codeSel) codeSel.addEventListener("change", () => {
      const c = codes.find((x) => x.code === codeSel.value);
      ch = c ? c.choices : { selected: [], lines: [], group: null };
      d.querySelector(".dbm-ord-pickset").innerHTML = pickHtml();
      copyOff();
    });
    d.querySelector("[data-close-dlg]").addEventListener("click", () => d.close());
    d.addEventListener("click", async (e) => {
      const a = e.target.closest("[data-act]");
      if (!a) return;
      if (a.dataset.act === "ordall") {
        for (const l of d.querySelectorAll(".dbm-ord-pick")) { l.hidden = false; l.querySelector("input").checked = true; }
        return;
      }
      if (a.dataset.act === "ordbatch" && dest) { d.close(); window.__mace.run("calc.batch", { dir: dest }); return; }
      if (a.dataset.act === "ordwf" && dest) { d.close(); window.__mace.run("calc.newWorkflow", { dir: dest }); return; }
      if (a.dataset.act !== "ordcopy") return;
      const res = d.querySelector(".dbm-ord-res");
      const chosen = [...d.querySelectorAll(".dbm-ord-pick input:checked")].map((x) => x.dataset.ord);
      if (codeSel && !codeSel.value) { res.textContent = "Choose a code."; return; }
      if (!chosen.length) { res.textContent = "Tick at least one ordering."; return; }
      a.disabled = true;
      res.textContent = "Copying…";
      try {
        const got = await api("db/x/orderings/copy", { body: { path: doc.db, id: mid, dest: d.querySelector("[data-f=dest]").value.trim(),
          sequence: d.querySelector("[data-f=seq]").value.trim(), chosen, ...(codeSel ? { code: codeSel.value } : {}) } });
        res.innerHTML = got.lines.map((l) => `<p class="small">${esc(ordLine(l))}</p>`).join("");
        dest = got.dest;
        d.querySelector(".dbm-ord-next").hidden = !Object.keys(got.written || {}).length;
      } catch (err) {
        res.innerHTML = `<p class="small bad">${esc(err && err.message ? err.message : String(err))}</p>`;
        a.disabled = false;
      }
    });
    return d;
  }
  /** Where the material came from: its recorded input files (a file in this folder opens from here). */
  function inputHtml(m) {
    const xs = m.inputs || [];
    if (!xs.length) return "";
    return `<div class="dbm-head" data-part="input"><span class="muted">Input</span> ${xs.map((x) => (x.open
      ? `<button type="button" class="link-btn mono" data-open="${esc(x.open)}" title="Open ${esc(x.open)}">${esc(x.path)}</button>`
      : `<span class="mono" title="Not in this folder">${esc(x.path)}</span>`)).join(", ")}</div>`;
  }
  function render() {
    const m = doc.material, { cs, folded } = visible();
    const total = doc.calculations.length;
    root.innerHTML = `<div class="dbm-top"><h2 class="dbm-title">${esc(m.material_id)}</h2>
      <span class="dbm-acts"><button class="tb-btn-text" data-act="structure"${doc.structure ? ` data-open="${esc(doc.structure)}"` : " disabled title=\"No output or input of this material is in this folder\""}>${icon("atom")}<span>Open Structure</span></button>
      <button class="tb-btn-text" data-act="next"${doc.next_from ? "" : " disabled title=\"Needs a finished calculation's output in this folder\""}>${icon("flask-conical")}<span>Set Up Next Calculation…</span></button>
      <button class="tb-btn-text dbm-cmp" data-act="compare"${selected.length >= 2 ? "" : " disabled"} title="${esc(CMP_WHY)}">${icon("columns-2")}<span class="dbm-cmp-t">${cmpText()}</span></button>
      <span class="dbm-note muted small" role="status">${esc(note)}</span></span></div>
      ${headerHtml(esc, m)}${inputHtml(m)}
      <section class="dbm-card"><h3>Key results <span class="muted small">${esc(m.primary_method ? `primary method ${m.primary_method}` : "")}</span></h3>${keyCard()}</section>
      ${orderingsCard()}
      <section class="dbm-calcs"><h3>Calculations</h3>
        <div class="dbm-bar-row"><span class="dbx-seg" role="tablist" aria-label="Calculations as">${["lineage", "timeline", "table"].map((k) => `<button role="tab" data-mode="${k}" aria-selected="${mode === k}">${k[0].toUpperCase() + k.slice(1)}</button>`).join("")}</span>
          <label>Show <select class="field" data-act="show" aria-label="Show"><option value="newest"${showAll ? "" : " selected"}>newest per type and method</option><option value="all"${showAll ? " selected" : ""}>all ${total}</option></select></label>
          ${!showAll && cs.length < total ? `<button type="button" class="tb-btn-text" data-act="showall">Show All ${total}</button>` : ""}
          <input class="field dbm-filter" type="search" placeholder="Filter: type, method, status" aria-label="Filter the calculations" value="${esc(filter)}"></div>
        <div class="dbm-view">${mode === "lineage" ? lineage(cs, folded) : mode === "timeline" ? timeline(cs) : tableHtml(cs, folded)}</div></section>`;
    if (mode === "timeline") fitNumbers();
    grayedWhy(root.querySelector(".dbm-acts"));
  }
  const cmpText = () => `Compare${selected.length ? ` (${selected.length})` : ""}`;
  /** Check or uncheck a run for Compare: a seventh is refused with a line; the page is not drawn again (the focus
   * stays on the box). */
  function toggle(id, on) {
    const i = selected.indexOf(id);
    note = "";
    if (on && i < 0) {
      if (selected.length >= MAX_COMPARE) note = NOTE_LIMIT; else selected.push(id);
    } else if (!on && i >= 0) selected.splice(i, 1);
    for (const b of root.querySelectorAll(".dbm-pick")) b.checked = selected.includes(b.dataset.pick);
    for (const n of root.querySelectorAll(".dbm-node")) n.classList.toggle("sel", selected.includes(n.dataset.calc));
    const cmp = root.querySelector(".dbm-cmp");
    cmp.disabled = selected.length < 2;
    grayReason(cmp, cmp.disabled ? CMP_WHY : "", CMP_WHY);
    cmp.querySelector(".dbm-cmp-t").textContent = cmpText();
    root.querySelector(".dbm-note").textContent = note;
  }
  root.addEventListener("click", (e) => {
    const o = e.target.closest("[data-open]");
    if (o && !o.disabled) { H.openPath(o.dataset.open); return; }
    const a = e.target.closest("[data-act]");
    if (a && a.dataset.act === "next" && doc.next_from) { H.setupFor(doc.next_from); return; }
    if (a && a.dataset.act === "compare" && selected.length >= 2) { H.compare(selected.slice()); return; }
    if (a && a.dataset.act === "ordcont") { continueWith(); return; }
    if (a && a.dataset.act === "ordcmp") { H.compare(a.dataset.ids.split(",").filter(Boolean).slice(0, MAX_COMPARE)); return; }
    if (a && a.dataset.act === "showall") { showAll = true; render(); return; }
    const m = e.target.closest("[data-mode]");
    if (m) { mode = chosen = m.dataset.mode; render(); return; }
    if (e.target.closest(".dbm-pick")) return;          // a check box: its change event
    const c = e.target.closest("[data-calc]");
    if (!c) return;
    if (e.ctrlKey || e.metaKey || e.shiftKey) { toggle(c.dataset.calc, !selected.includes(c.dataset.calc)); return; }
    H.openCalc(c.dataset.calc);
  });
  root.addEventListener("change", (e) => {
    if (e.target.classList.contains("dbm-pick")) { toggle(e.target.dataset.pick, e.target.checked); return; }
    if (e.target.dataset.act === "show") { showAll = e.target.value === "all"; render(); }
  });
  root.addEventListener("input", (e) => {
    if (!e.target.classList.contains("dbm-filter")) return;
    filter = e.target.value.trim().toLowerCase();
    const pos = e.target.selectionStart;
    render();
    const f = root.querySelector(".dbm-filter");
    f.focus(); f.setSelectionRange(pos, pos);
  });
  root.addEventListener("keydown", (e) => {
    // a check box: Space toggles it (its own), Enter opens its run, Right goes to its node
    const box = e.target.closest(".dbm-pick");
    if (box && e.key === "Enter") { e.preventDefault(); H.openCalc(box.dataset.pick); return; }
    if (box && e.key === "ArrowRight") {
      const n = box.parentElement.querySelector(`.dbm-node, [data-calc="${CSS.escape(box.dataset.pick)}"]:not(tr)`);
      if (n) { e.preventDefault(); n.focus(); }
      return;
    }
    if (e.key === "ArrowLeft" && e.target.closest(".dbm-node")) {
      const b = e.target.closest("li").querySelector(":scope > .dbm-pick");
      if (b) { e.preventDefault(); b.focus(); }
      return;
    }
    // arrow keys move between the calculations of the view (box to box, node to node)
    if (!["ArrowDown", "ArrowUp"].includes(e.key) || !(box || e.target.closest("[data-calc]"))) return;
    const all = [...root.querySelectorAll(box ? ".dbm-view .dbm-pick" : ".dbm-view [data-calc]")];
    const i = all.indexOf(box || e.target.closest("[data-calc]"));
    const n = all[Math.max(0, Math.min(all.length - 1, i + (e.key === "ArrowDown" ? 1 : -1)))];
    if (n) { e.preventDefault(); n.focus(); }
  });
  return {
    /** pick: a run checked on arrival (the Calculation page's Compare…), with the line that says what is next. */
    async open(path, id, pickId = null) {
      if (!doc || doc.material.material_id !== id || pickId) { selected = []; filter = ""; showAll = false; }
      note = "";
      if (pickId) { selected = [pickId]; note = NOTE_FROM; }
      root.innerHTML = `<p class="insp-hint"><span class="spinner"></span> Reading ${esc(id)}…</p>`;
      doc = await api("db/x/material?" + q({ path, id }));
      const edges = doc.calculations.some((c) => c.parent);
      mode = chosen && (chosen !== "lineage" || edges) ? chosen : edges ? "lineage" : "table";
      if (pickId && !visible().cs.some((c) => c.calc_id === pickId)) showAll = true;     // the checked run in view
      render();
      const first = root.querySelector(".dbm-view [data-calc]");
      if (first) first.focus({ preventScroll: true });
      return doc;
    },
    state: () => doc && { id: doc.material.material_id, mode, showAll, selected: selected.slice(), note,
      shown: [...root.querySelectorAll(".dbm-view .dbm-node, .dbm-view tr[data-calc]")].map((x) => x.dataset.calc) },
  };
}

/* ---------------------------------------------------------------- the flat Calculations view (§3.5) */
export function createCalcList(host, detailHost, H) {
  const { api, q, esc } = H;
  let path = null, rows = [], total = 0, sort = "finished", dir = "desc", picked = [];
  host.innerHTML = `<div class="dbl"><div class="dbl-bar"><input class="field dbl-q" type="search" placeholder="Filter by material or formula" aria-label="Filter by material or formula">
    <select class="field dbl-type" aria-label="Type"><option value="">Any type</option></select>
    <select class="field dbl-status" aria-label="Status"><option value="">Any status</option></select>
    <span class="dbl-count muted small" aria-live="polite"></span><span class="dbl-away muted small" hidden></span>
    <button type="button" class="tb-btn-text dbl-cmp" disabled title="${DBL_CMP_WHY}"><span>Compare</span></button></div>
    <div class="dbl-scroll"><table class="an-table dbl-table" aria-label="Calculations"><thead><tr>${[["material_id", "Material"], ["calc_type", "Type"], ["", "Code", "c-code"], ["", "Method"],
      ["status", "Status"], ["finished", "Finished", "c-fin"], ["", "Wall time", "c-wall"], ["", "Key result", "c-key"]].map(([k, t, cls]) => `<th scope="col"${cls ? ` class="${cls}"` : ""}>${k ? `<button class="link-btn" data-sort="${k}">${t}</button>` : t}</th>`).join("")}</tr></thead><tbody></tbody></table>
    <button type="button" class="tb-btn-text dbl-more" hidden>Load More</button></div></div>`;
  grayedWhy(host.querySelector(".dbl-bar"));
  const $ = (s) => host.querySelector(s);
  const filters = () => ({ path, sort, dir, q: $(".dbl-q").value.trim(), calc_type: $(".dbl-type").value, calc_status: $(".dbl-status").value });
  async function load(more = false) {
    const r = await api("db/x/calcs?" + q({ ...filters(), offset: more ? rows.length : 0, limit: 200 }));
    rows = more ? rows.concat(r.rows) : r.rows;
    total = r.total;
    $(".dbl-table tbody").innerHTML = rows.map((c) => `<tr tabindex="0" data-calc="${esc(c.calc_id)}"><td>${esc(c.material_id)}</td><td>${esc(c.type_label)}${screenChip(esc, c)}</td><td class="c-code">${esc(c.code_label)}</td>
      <td>${methodHtml(esc, c)}</td><td class="c-status"${c.error_message && c.status !== "completed" ? ` title="${esc(c.error_message)}"` : ""}><span class="status ${esc(c.status || "")}">${esc(c.status || "")}</span>${(c.error_text || c.error_type) && c.status !== "completed" ? ` · ${esc(c.error_text || c.error_type)}` : ""}</td><td class="c-fin">${esc(day(c.completed_at))}</td><td class="num c-wall">${esc(wall(c.wall_time_s))}</td>
      <td class="c-key">${c.key_result ? `${labelHtml(esc, c.key_result.label)} <span class="nw">${esc(c.key_result.display)} ${esc(c.key_result.unit_text)}</span>` : ""}</td></tr>`).join("");
    $(".dbl-count").textContent = `${total.toLocaleString("en-US")} calculation${total === 1 ? "" : "s"}`;
    $(".dbl-more").hidden = rows.length >= total;
    away();
  }
  /** The columns this width hides (the Code and Wall time columns give way when narrow), said as the Materials
   * view says its own. */
  function away() {
    const names = [...host.querySelectorAll(".dbl-table thead th")].filter((t) => getComputedStyle(t).display === "none")
      .map((t) => t.textContent.trim());
    const el = $(".dbl-away"), text = hiddenSentence(names);
    el.hidden = !text;
    el.textContent = text;
  }
  // after the layout settles (a change made inside the observer's own callback loops)
  new ResizeObserver(() => { if (path) requestAnimationFrame(away); }).observe(host);
  let timer = 0;
  host.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => load(), 120); });
  host.addEventListener("change", () => load());
  host.addEventListener("click", (e) => {
    const s = e.target.closest("[data-sort]");
    if (s) { if (sort === s.dataset.sort) dir = dir === "asc" ? "desc" : "asc"; else { sort = s.dataset.sort; dir = "asc"; } load(); return; }
    if (e.target.closest(".dbl-more")) { load(true); return; }
    const tr = e.target.closest("tr[data-calc]");
    if (tr && (e.ctrlKey || e.metaKey || e.shiftKey)) {
      const i = picked.indexOf(tr.dataset.calc);
      if (i >= 0) picked.splice(i, 1); else if (picked.length < MAX_COMPARE) picked.push(tr.dataset.calc);
      tr.classList.toggle("picked", picked.includes(tr.dataset.calc));
      const b = $(".dbl-cmp"); b.disabled = picked.length < 2; b.querySelector("span").textContent = `Compare${picked.length ? ` ${picked.length} selected` : ""}`;
      grayReason(b, b.disabled ? DBL_CMP_WHY : "", DBL_CMP_WHY);
      return;
    }
    if (e.target.closest(".dbl-cmp") && picked.length >= 2) { H.compare(picked.slice()); return; }
    if (tr) select(tr.dataset.calc);
  });
  host.addEventListener("dblclick", (e) => { const tr = e.target.closest("tr[data-calc]"); if (tr) H.openCalc(tr.dataset.calc); });
  host.addEventListener("keydown", (e) => {
    const tr = e.target.closest("tr[data-calc]");
    if (!tr) return;
    if (e.key === "Enter") { e.preventDefault(); H.openCalc(tr.dataset.calc); }
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      const n = e.key === "ArrowDown" ? tr.nextElementSibling : tr.previousElementSibling;
      if (n) { e.preventDefault(); n.focus(); select(n.dataset.calc); }
    }
  });
  /** The Inspector for a calculation: its header line and the first 8 rows of its Results (§3.6). */
  async function select(id) {
    const c = rows.find((x) => x.calc_id === id);
    if (!c) return;
    host.querySelectorAll("tr.sel").forEach((x) => x.classList.remove("sel"));
    const tr = host.querySelector(`tr[data-calc="${CSS.escape(id)}"]`);
    if (tr) tr.classList.add("sel");
    detailHost.innerHTML = `<div class="dbd" data-from="calcs"><div class="dbd-title">${esc(c.calc_type_label || c.type_label)}</div><p class="muted small">${esc(c.material_id)} · ${esc(c.code_label)}${c.method ? ` · ${methodHtml(esc, c)}` : ""} · ${esc(day(c.completed_at))}</p>
      <div class="dbd-acts"><button class="tb-btn-text" data-calcpage="${esc(id)}">Open Calculation Page</button></div><table class="kv dbd-keys"></table></div>`;
    detailHost.querySelector("[data-calcpage]").addEventListener("click", () => H.openCalc(id));
    try {
      const r = await api("properties/run?" + q({ db: path, calc: id }));
      detailHost.querySelector(".dbd-keys").innerHTML = r.rows.filter((x) => !x.merged_into && !x.json).slice(0, 8).map((x) =>
        `<tr><td>${labelHtml(esc, x.label)}</td><td class="num">${esc(x.display)} <span class="muted">${esc(x.unit_text || "")}</span></td></tr>`).join("");
    } catch (err) { /* the header stays */ }
  }
  return {
    async open(p) {
      if (p !== path) { path = p; rows = []; }
      const s = await api("db/stats?" + q({ path }));
      const fill = (sel, keys) => { const el = $(sel), cur = el.value; el.innerHTML = el.options[0].outerHTML + keys.map((k) => `<option>${esc(k)}</option>`).join(""); el.value = cur; };
      // every run is listed here, the machine-learned pre-screens too (the totals leave them out)
      const keys = (a, b) => [...new Set([...Object.keys(a || {}), ...Object.keys(b || {})])];
      fill(".dbl-type", keys(s.calc_types, s.screen_calc_types));
      fill(".dbl-status", keys(s.calc_status, s.screen_calc_status));
      await load();
    },
    rows: () => rows.slice(),
  };
}
