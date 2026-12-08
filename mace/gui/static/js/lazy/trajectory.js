/* A trajectory's parts of the Timeline: a LAMMPS dump's frames read in the Timeline's shape and opened, its frames
 * table and the parts it shows or hides, its readout, its frames on demand (./traj_frames.js) and the comparison of
 * its frames (./traj_cmp.js); an extended XYZ trajectory (js/shell.js) uses the same. Loaded with the first
 * trajectory opened (app.js trj()), so the page's first load carries none of it; app.js hands over what it uses of
 * itself (init), the rest is window.MACE's. */
import * as frames from "./traj_frames.js";
import * as compare from "./traj_cmp.js";
import * as tables from "./traj_tables.js";

let $, $$, setting, liveChip, api, q, esc, fmt, state, stopLive, loadStructure, setTrajectory, markTab, showTab;
let TF = null, TC = null, TT = null, A = null;
export function init(app) {
  A = app;
  const M = window.MACE;
  ({ $, $$, setting, liveChip } = app);
  ({ api, q, esc, fmt, state, stopLive, loadStructure, setTrajectory, markTab, showTab } = M);
  TF = frames.init({ api, q, setting, state, frameOut: app.frameOut, $ });
  TC = compare.init({ ...app, state, fmt, esc, onCmp: (...a) => TT && TT.shown(...a) });
  TT = tables.init({ ...app, state, fmt, esc, api, q }, TC);
  return { dumpTrajectory, loadDump, parts: dumpParts, markRow: markDumpRow, frameText, readout, step, shown,
    fetchFrames: (...a) => TF.fetchFrames(...a), dumpGrown: (t) => TF.dumpGrown(t), now: (t) => TC.now(t),
    legend: (c) => TC.legend(c), reference: (m) => TC.reference(m), tables: () => TT.tables(), render: () => TT.render(),
    energy: () => TT.energy(), energyTsv: () => TT.energyTsv(), arrows: (...a) => TC.arrows(...a) };
}

/** A dump's frames in the Timeline's shape: properties/frames (animexport.frames_from_path, the reader of the
 * Properties tab's frame player and of Export Animation; the frames materials.db stored when the file is gone), each
 * frame also as the payload the viewer draws. null for a dump it does not read as two frames or more (one frame, no
 * run record): that one opens as one structure, as before; when the file is gone its error is the answer. */
async function dumpTrajectory(path, gone) {
  let r = null;
  try { r = await api("properties/frames?" + q({ path, every: "auto", shape: "structure" })); }
  catch (e) {
    if (gone) throw e;
    // refused for its size (out of memory): its sentence is the answer and an error notice, never the one-structure
    // read or the text view a dump's 400 opens otherwise
    if (e.data && e.data.refused === "size") throw Object.assign(new Error(e.message), { data: e.data });
    return null;
  }
  if (!r || !r.structures || r.structures.length < 2) {
    if (gone) throw new Error(`${path.split("/").pop()}: no frames to play`);
    return null;
  }
  const frames = r.structures.map((s) => ({ ...s, path }));
  const t = { path, dump: true, frames, labels: r.frames.map((f) => f.label), time_ps: r.time_ps || [],
    energy_ev: r.energy_ev || [], step: r.step || [], index: r.index || frames.map((_, i) => i), every: r.every || 1,
    source: r.source || "file", note: r.note || "", title: r.title || "", pending: new Map(), unwrapped: !!r.unwrapped };
  if (Number.isInteger(r.n) && r.steps && r.index && r.n > Math.max(...r.index)) {
    TF.onDemand(t, r);
  }
  return t;
}
/** "LAMMPS dump · 11 frames" (· one frame in 3 shown · where the frames come from) */
function dumpStatus(t) {
  const what = String(t.title || "").replace(/^.*?: /, "") || `${t.frames.length} frames`;
  return `LAMMPS dump · ${what}${t.every > 1 ? ` · one frame in ${t.every} shown` : ""}${t.note ? ` · ${t.note}` : ""}`;
}
async function loadDump(path, t) {
  stopLive(); liveChip(null);                 // a dump is no live run: the last CRYSTAL run's chip goes
  await loadStructure(path, t.frames[t.frames.length - 1]);
  setTrajectory(t, path.split("/").pop(), dumpStatus(t));      // the heading is the file's name, as its tab reads
  markTab("opt", true);
  showTab("opt");
  // the Step row and its buttons in view when a window's document pane is shorter than the viewer card (1280x800)
  requestAnimationFrame(() => { const w = $("#o-transport"); if (w && state.traj === t) w.scrollIntoView({ block: "nearest" }); });
  return "trajectory";
}

/** A dump label's frame and timestep, the readout's part ("Frame 6 of 11 · timestep 5000"); a label without a timestep
 * whole, as it was. */
function dumpShort(label) {
  const parts = String(label || "").split(" · ");
  return parts.length > 1 && /^timestep /.test(parts[1]) ? parts.slice(0, 2).join(" · ") : String(label || "");
}

/** The readout's text of frame i (a dump's own label; "Frame 6 of 11 · timestep 5000" with energy false). */
function frameText(t, i, energy = true) {
  if (t.ondemand) return TF.frameText(t, i, energy);
  return energy ? (t.labels || [])[i] || "" : dumpShort((t.labels || [])[i]);
}
/** The longest readout of the trajectory, in characters, at least n. */
function readout(t, n) {
  if (t.ondemand) return Math.max(n, TF.frameText(t, t.n - 1, false).length, ...t.index.map((k) => TF.frameText(t, k, false).length));
  return Math.max(n, ...(t.labels || []).map((l) => dumpShort(l).length));
}
/** app.js ensureStep for a dump read on demand: frame i read once (a request already on its way is waited for). */
function step(t, i) {
  if (!t.pending.has(i)) TF.fetchFrames(t, i, i + 1, 1).catch(() => {});
  return t.pending.get(i) || t.frames[i] || null;
}
/** The Step slider's frame of a dump read on demand, before it is drawn: read from the file when it is not in the page
 * (false: it failed, or a newer step or another trajectory came meanwhile); the frames beside it asked ahead unless
 * the trajectory plays. */
async function shown(t, want, el) {
  if (!t.frames[want]) {
    A.frameOut(t, want);
    try { await A.ensureStep(t, want, !state.playing); } catch (err) { window.MACE.toast(err.message, true); return false; }
    return Number(el.value) === want && state.traj === t;
  }
  if (!state.playing) A.ensureStep(t, want).catch(() => {});
  return true;
}

/* The Timeline's comparison parts: the looks, arrows and ghost, the scale, the legend and the stats compare a dump's
 * frames too (./traj_cmp.js), and its comparison chips, tables and energy card show them (./traj_tables.js); the
 * CRYSTAL-only ones (the Δr choice, the banner, the SCF card) are off for a dump. Its frames table is built the first
 * time a dump opens, so a CRYSTAL run's Timeline keeps its page as it was (every part a dump touched gets display ""
 * back). */
const CRYSTAL_ONLY = [".opt-head .seg", "#viewer-after","#o-arrows", "#o-ghost", "#o-scale", "#o-legend", "#o-stats",
  "#o-dmode-wrap", "#o-banner", ".cmp-subs", "#o-energy-card", "#o-scf-card", "#o-info > .card[data-sub]"];
const DUMP_OFF = ["#o-dmode-wrap", "#o-banner", "#o-scf-card"];
function dumpParts(on) {
  const box = (el) => (el.matches("input") ? el.closest("label") : el);
  const off = new Set(DUMP_OFF.flatMap((sel) => [...$$(sel)].map(box)));
  for (const sel of CRYSTAL_ONLY) {
    for (const el of $$(sel)) {
      const b = box(el);
      if (b && b.id !== "o-dump") b.style.display = on && off.has(b) ? "none" : "";
    }
  }
  TC.parts(on);
  TT.parts(on);
  let card = $("#o-dump");
  if (!card && !on) return;
  if (!card) {
    card = document.createElement("div");
    card.className = "card";
    card.id = "o-dump";
    card.innerHTML = `<div class="card-label" id="o-dump-label"></div>
      <div class="table-scroll"><table class="data clickable" id="o-dump-table" aria-labelledby="o-dump-label"></table></div>`;
    $("#o-info").appendChild(card);
    card.addEventListener("click", (e) => {
      const tr = e.target.closest("tbody tr[data-frame]");
      if (tr) goFrame(Number(tr.dataset.frame));
    });
    card.addEventListener("keydown", (e) => {
      const tr = e.target.closest && e.target.closest("tbody tr[data-frame]");
      if (tr && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); goFrame(Number(tr.dataset.frame)); }
    });
  }
  card.style.display = on ? "" : "none";
  if (on) renderDumpTable();
}
function goFrame(k) {
  const fr = $("#o-frame");
  if (!fr || Number(fr.value) === k) return;
  fr.value = String(k);
  fr.dispatchEvent(new Event("input"));
}
/** One row a frame: the frame (its number in the file), its LAMMPS timestep, the energy (eV) and, for MD, the time
 * (ps). */
function renderDumpTable() {
  const t = state.traj, tb = $("#o-dump-table");
  if (!t || !t.dump || !tb) return;
  const md = (t.time_ps || []).some((x) => x != null) && /· t = /.test((t.labels || [])[0] || "");
  const at = (i) => (t.ondemand ? t.index[i] : i);
  const word = md ? "Frame" : "Step";
  $("#o-dump-label").innerHTML = `${md ? "Frames" : "Steps"} <span class="muted">${esc(String(t.path || "").split("/").pop())}${t.every > 1 ? `, one in ${t.every}` : ""}</span>`;
  const n = t.ondemand ? t.n : (t.index || []).length ? Math.max(...t.index) + 1 : t.frames.length;
  const steps = (t.step || []).some((x) => x != null);
  const head = `<thead><tr><th class="num">${word}</th>${steps ? '<th class="num">Timestep</th>' : ""}<th class="num">E (eV)</th>` +
    `${md ? '<th class="num">t (ps)</th>' : ""}</tr></thead>`;
  const rows = (t.ondemand ? t.index : t.frames).map((_, i) => {
    const e = (t.energy_ev || [])[i], time = (t.time_ps || [])[i], ts = (t.step || [])[i], f = at(i);
    return `<tr data-frame="${f}" tabindex="${f === state.frame ? 0 : -1}"${f === state.frame ? ' aria-selected="true" class="sel"' : ""} title="${esc((t.labels || [])[f] || "")}">` +
      `<td class="num">${(t.index || [])[i] != null ? t.index[i] + 1 : i + 1}</td>${steps ? `<td class="num">${ts == null ? "—" : ts}</td>` : ""}` +
      `<td class="num">${e == null ? "—" : fmt(e, 4)}</td>` +
      `${md ? `<td class="num">${time == null ? "—" : +Number(time).toPrecision(6)}</td>` : ""}</tr>`;
  }).join("");
  tb.innerHTML = head + `<tbody>${rows}</tbody>`;
  tb.dataset.frames = String(n);
}
function markDumpRow() {
  const tb = $("#o-dump-table");
  if (!tb) return;
  for (const tr of tb.querySelectorAll("tbody tr[data-frame]")) {
    const on = Number(tr.dataset.frame) === state.frame;
    tr.classList.toggle("sel", on);
    tr.setAttribute("aria-selected", String(on));
    tr.setAttribute("tabindex", on ? "0" : "-1");
  }
}

