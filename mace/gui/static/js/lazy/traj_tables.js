/* A trajectory's comparison tables and energy card in the Timeline. Δcell, Δbond and Δsymmetry of the shown frame
 * against its reference come from the comparison route (properties/frames/compare), asked when the shown frame stops
 * (a step, a click, Pause), never while the trajectory plays; the Displacements are the page's own comparison
 * (./traj_cmp.js), whose numbers equal the route's, drawn at most ROWS rows (Copy as TSV and Export Table give all). The
 * energy card plots the frames the open's reply holds against their timestep. app.js's cmpTables, renderComparison,
 * drawEnergy and energyTSV hand a trajectory to these. Loaded with ./trajectory.js. */
let A = null, TC = null;
const M = () => window.MACE;
const ROWS = 1000;             // Displacements rows drawn at once
const WAIT = 150;              // ms after the last step before the route is asked: a scrub asks once
const EL = { cell: "#o-cell", bonds: "#o-bonds", disp: "#o-disp", sym: "#o-sym" };
const GREEK = { alpha: "α", beta: "β", gamma: "γ", volume: "V" };
const touched = new Map();     // element -> its style attribute before a trajectory changed it (put back for a CRYSTAL run)
let timer = 0, seq = 0, relOpt = null, dispWords = null;

export function init(app, tc) {
  A = app; TC = tc;
  document.addEventListener("mace-play-stopped", () => {
    const t = A.state.traj;
    if (t && t.dump && t.cmpNow) { t.tblKey = tableKey(t); render(); M().drawEnergy(); ask(t); }
  });
  return { shown, tables, render, energy, energyTsv, parts };
}

/** ./traj_cmp.js's comparison of the frame drawn (c, null when the two frames cannot be compared: note says why): the
 * tables and the energy card follow it once the frame stops; nothing is asked or drawn per frame while it plays. */
function shown(t, c, r, k, note) {
  t.cmpNow = { c, r, k, note, key: `${r}:${k}` };
  if (A.state.playing || t.tblKey === tableKey(t)) return;
  t.tblKey = tableKey(t);
  render();
  M().drawEnergy();
  ask(t);
}
const tableKey = (t) => `${t.cmpNow.key}:${TC.ref(t).mode}`;      // the route's two frames and the reference's words
function ask(t) {
  clearTimeout(timer);
  const now = t.cmpNow;
  if (!now || now.note || (t.cmpRoute && t.cmpRoute.key === now.key)) return;
  timer = setTimeout(async () => {
    if (A.state.traj !== t || A.state.playing || t.cmpNow.key !== now.key) return;
    const n = ++seq, at = (k) => TC.file(t, k) - 1;
    let r;
    try { r = await A.api("properties/frames/compare?" + A.q({ path: t.path, i: at(now.r), j: at(now.k), sym: 1 })); }
    catch (e) { r = { comparable: false, note: e.message }; }
    if (n !== seq || A.state.traj !== t || t.cmpNow.key !== now.key) return;
    t.cmpRoute = { ...r, key: now.key };
    render();
  }, WAIT);
}

/* ---------------------------------------------------------------- the tables */
/** cmpTables' models for a trajectory: its words (the first, last or pinned reference; the shown or last frame). */
function tables() {
  const t = A.state.traj, now = t && t.cmpNow;
  if (!t || !now) return {};
  const c = now.c, R = t.cmpRoute && t.cmpRoute.key === now.key ? t.cmpRoute : null, ref = TC.ref(t);
  const w0 = ref.mode === "first" ? "first frame" : ref.mode === "last" ? "last frame" : "reference";
  const w1 = A.state.frame === t.frames.length - 1 ? "last frame" : "shown frame";
  const why = now.note || (R && R.comparable === false ? R.note : "");
  const cell = R && R.comparable ? R.cell : c ? c.cell : [];
  const sy = R && R.symmetry_change, es = series(t), e0 = es.length ? es[0].e : null;
  return {
    energy: { title: "energy", cols: [["frame", "frame", 0], ["timestep", "step", 0], ["E (eV)", "e", 6], ["ΔE (meV)", "de", 2]],
      rows: es.map((p) => ({ frame: p.frame, step: p.step, e: p.e, de: (p.e - e0) * 1000 })) },
    cell: { title: "cell", cols: [["", "param"], [w0, "before", 4], [w1, "after", 4], ["Δ", "delta", 4, true], ["%", "percent", 2, true]],
      rows: why ? [] : cell.map((r) => ({ ...r, param: GREEK[r.param] || r.param })), empty: why || "nothing to show" },
    bonds: { title: "bonds", cols: [["pair", "pair"], ["n", "count", 0], [w0, "before", 4], [w1, "after", 4], ["Δ", "delta", 4, true]],
      rows: why || !R ? [] : (R.bonds || []).map((r) => ({ ...r, tip: `e.g. atoms ${r.example.join("-")}` })),
      empty: why || (R ? "no bonded pairs" : "computing…") },
    disp: { title: "displacements", cols: [["atom", "atom"], ["|Δr| Å", "length", 4], ["Δx", "dx", 4, true], ["Δy", "dy", 4, true], ["Δz", "dz", 4, true]],
      rows: c ? A.dispSet(c).list.map((d) => ({ atom: `${d.symbol}${d.atom}`, index: d.atom, length: d.length, dx: d.vector[0], dy: d.vector[1], dz: d.vector[2] })) : [],
      sort: ["length", -1], empty: why || "nothing to show" },
    sym: { title: "symmetry", cols: [["", "end"], ["space group", "group"]],
      rows: !why && sy ? [{ end: w0, group: sy.before || "— (not 3D, or too large)" }, { end: w1, group: sy.after || "— (not 3D, or too large)" },
        { end: "change", group: sy.before && sy.after ? (sy.before === sy.after ? `${sy.before} → ${sy.after} (kept)` : `${sy.before} → ${sy.after}`) : "—" }] : [],
      empty: why || (R ? R.symmetry_note || "—" : "computing…") },
  };
}
/** The four tables written (renderComparison's for a trajectory); the Displacements cut at ROWS rows in the order chosen. */
function render() {
  const t = A.state.traj;
  if (!t || !t.dump || A.state.playing) return;
  const tabs = tables();
  for (const [k, sel] of Object.entries(EL)) {
    const el = A.$(sel), tb = tabs[k];
    if (!el || !tb) continue;
    const cut = tb.rows.length > ROWS;
    el.innerHTML = A.tableHtml(k, cut ? { ...tb, rows: A.sortedRows(k, tb).slice(0, ROWS) } : tb) + (cut ? `<tfoot><tr><td colspan="${tb.cols.length}" class="muted">` +
      `${A.esc(`Showing ${ROWS.toLocaleString("en-US")} of ${tb.rows.length.toLocaleString("en-US")} rows in this order; Copy as TSV copies them all.`)}</td></tr></tfoot>` : "");
    el.setAttribute("role", "grid");
    el.setAttribute("aria-rowcount", String(Math.max(1, tb.rows.length) + 1));
    el.dataset.table = k;
  }
  const w = A.$("#o-disp-details summary .muted");
  if (w) {
    if (dispWords === null) dispWords = w.textContent;
    w.textContent = t.cmpNow && t.cmpNow.c && t.cmpNow.c.aligned === "molecule" ? "Å, rigid motion removed" : "Å, shown frame against the reference";
  }
  M().showSub(A.state.cmpSub, false);
}

/* ---------------------------------------------------------------- the energy card */
/** The frames of the open's reply with an energy: {k (the slider's), frame (the file's, from 1), step, e (eV)}. */
function series(t) {
  const out = [];
  (t.energy_ev || []).forEach((e, i) => {
    if (e === null || e === undefined) return;
    const k = t.ondemand ? t.index[i] : i, s = (t.step || [])[i];
    out.push({ k, frame: TC.file(t, k), step: s === null || s === undefined ? null : s, e: Number(e) });
  });
  return out;
}
function hide(el, yes) {
  if (!el) return;
  if (!touched.has(el)) touched.set(el, el.getAttribute("style"));
  el.style.display = yes ? "none" : "";
}
/** The energy card of a trajectory (drawEnergy's): x the timestep, relative to the first or the last frame or the
 * pinned reference; no card when no frame has an energy (a dump without its run record). */
function energy() {
  const t = A.state.traj, card = A.$("#o-energy-card"), el = A.$("#o-energy");
  if (!t || !card || !el) return;
  const all = series(t);
  hide(card, !all.length);
  hide(A.$('.cmp-subs [data-sub="energy"]'), !all.length);
  hide(A.$("#o-e-plot"), true);
  A.$("#o-e-seg").closest("label").hidden = true;
  if (!all.length) return;
  const o = A.cardOpts(t), f = A.E_UNITS[o.unit] || 1000, ref = TC.ref(t), sel = A.$("#o-e-rel");
  if (ref.mode === "pinned" && !relOpt) { relOpt = document.createElement("option"); relOpt.value = "ref"; relOpt.textContent = "Reference"; sel.appendChild(relOpt); }
  if (ref.mode !== "pinned" && relOpt) { relOpt.remove(); relOpt = null; }
  const rel = o.rel === "ref" && relOpt ? "ref" : o.rel === "final" ? "final" : "first";
  let e0 = rel === "first" ? all[0].e : rel === "final" ? all[all.length - 1].e : TC.energyAt(t, ref.at);
  if (e0 === null || e0 === undefined) e0 = all[0].e;
  sel.value = rel; A.$("#o-e-unit").value = o.unit;
  A.$("#o-e-log").setAttribute("aria-pressed", String(!!o.log));
  card.classList.toggle("no-data", all.length < 2);
  const relTxt = rel === "first" ? "the first frame" : rel === "final" ? "the last frame" : `the reference (frame ${TC.file(t, ref.at).toLocaleString("en-US")})`;
  A.$("#o-energy-label").innerHTML = `Energy along the trajectory <span class="muted">· ${A.esc(o.unit)}, ${o.log ? "log |ΔE|, " : ""}relative to ${relTxt}</span>`;
  const byStep = all.every((p) => p.step !== null);
  for (const p of all) {
    p.x = byStep ? p.step : p.frame;
    p.dE = (p.e - e0) * f;
    p.y = o.log ? (Math.abs(p.e - e0) <= 1e-10 ? null : Math.abs(p.dE)) : p.dE;
  }
  const pts = all.filter((p) => p.y !== null);
  if (all.length < 2 || !pts.length) { el.innerHTML = ""; return; }
  const W = Math.max(240, el.clientWidth || 360), H = 200, R = 12, T = 10, B = 34;
  let L = 60, lo = Math.min(...pts.map((p) => (o.log ? Math.log10(p.y) : p.y))), hi = Math.max(...pts.map((p) => (o.log ? Math.log10(p.y) : p.y)));
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
  const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
  const lg = o.log ? A.decadeTicks(lo, hi) : null;
  if (lg) { lo = lg.lo; hi = lg.hi; L = A.logTickRoom(lg.ticks, L); }
  const x0 = all[0].x, x1 = Math.max(all[all.length - 1].x, x0 + 1), Y = (y) => T + (H - T - B) * (1 - (y - lo) / (hi - lo));
  const X = (x) => L + (W - L - R) * ((x - x0) / (x1 - x0)), yv = (p) => Y(o.log ? Math.log10(p.y) : p.y);
  let svg = `<svg class="echart" viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="Energy along the trajectory" data-plotkit="1">`;
  (lg ? lg.ticks : A.niceTicks(lo, hi, 5)).forEach((v) => { svg += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/>` +
    `<text class="tick" x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${o.log ? A.decadeLabel(v) : +v.toFixed(Math.abs(hi - lo) < 0.1 ? 4 : 2)}</text>`; });
  for (const x of A.niceTicks(x0, x1, 5)) if (x >= x0 && x <= x1) svg += `<text class="tick" x="${X(x)}" y="${H - B + 16}" text-anchor="middle">${x.toLocaleString("en-US")}</text>`;
  svg += `<text class="axis-title" x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">${byStep ? "Timestep" : "Frame"}</text>`;
  svg += `<text class="axis-title" transform="translate(12 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${o.log ? "|ΔE|" : "ΔE"} (${A.esc(o.unit)})</text>`;
  svg += `<polyline class="line" points="${pts.map((p) => `${X(p.x)},${yv(p)}`).join(" ")}"/>`;
  const fmtE = (v) => (v === 0 ? "0" : Math.abs(v) >= 100 ? v.toFixed(1) : Math.abs(v) >= 0.01 ? v.toFixed(2) : v.toExponential(2));
  for (const p of pts) svg += `<circle class="pt" cx="${X(p.x)}" cy="${yv(p)}" r="3" data-frame="${p.k}"><title>${A.esc(`Frame ${p.frame.toLocaleString("en-US")}` +
    `${p.step !== null ? `, timestep ${p.step}` : ""}: ${fmtE(p.dE)} ${o.unit}`)}</title></circle>`;
  const on = pts.find((p) => p.k === A.state.frame);
  if (on) svg += `<circle class="sel" cx="${X(on.x)}" cy="${yv(on)}" r="7"/>`;
  el.innerHTML = svg + "</svg>";
}
/** Copy as TSV of the energy card: frame (from 1), timestep, E (eV) and ΔE in the card's unit, relative as the card is. */
function energyTsv() {
  const t = A.state.traj, all = series(t);
  if (!all.length) return "";
  const o = A.cardOpts(t), f = A.E_UNITS[o.unit] || 1000, ref = TC.ref(t);
  let e0 = o.rel === "ref" && relOpt ? TC.energyAt(t, ref.at) : o.rel === "final" ? all[all.length - 1].e : all[0].e;
  if (e0 === null || e0 === undefined) e0 = all[0].e;
  return [`frame\ttimestep\tE_eV\tdE_${o.unit}`, ...all.map((p) => `${p.frame}\t${p.step ?? ""}\t${p.e}\t${(p.e - e0) * f}`)].join("\n") + "\n";
}

/** Off (a CRYSTAL run): every part a trajectory changed as it was. */
function parts(on) {
  if (on) return;
  clearTimeout(timer);
  for (const [el, s] of touched) { if (s === null) el.removeAttribute("style"); else el.setAttribute("style", s); }
  touched.clear();
  if (relOpt) { relOpt.remove(); relOpt = null; }
  const w = A.$("#o-disp-details summary .muted");
  if (w && dispWords !== null) w.textContent = dispWords;
}
