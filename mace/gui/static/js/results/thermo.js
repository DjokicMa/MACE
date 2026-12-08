/* The Thermo view of the Properties tab (PL-I): an MD run's stored thermo series and averages, and its frame
 * player. The view model is the server's (properties/thermo: mace/plotting/thermo.view_model, the model
 * `mace plotting --thermo` draws), so the curves, the averages and their text are the database's; nothing is
 * computed here. One plot per curve on the run's time axis (plotkit's toolbar on each), the equilibration cut,
 * LC4's note where a 0D/1D/2D run would show pressure, the averages, and the command that draws the same view.
 *
 * The frame player reads the run's <stem>_traj.extxyz (properties/frames: every n-th frame and the time each one
 * stores), draws the frame in the pane and moves a cursor on every plot to that frame's stored time; a frame
 * with no stored time shows no cursor (the dump and thermo strides may differ, so a frame is never matched to a
 * thermo row by its index). The viewport's Timeline is not used: its trajectory view reads CRYSTAL outputs.
 * The Frames view (drawFrames) is the same player alone, for a Quantum ESPRESSO optimization (its .pwo steps)
 * or a LAMMPS dump (an optimization's too), each read by its code's own reader on the server. The camera is
 * fitted once to every frame read (as Animate's one camera), so a molecule that moves stays in view.
 * Loaded by lazy/properties_tab.js the first time the Thermo or Frames chip is shown. */
import * as PK from "../plotkit.js";
import { themed, accent } from "../lazy/mx_util.js";
import { bondRadius, isMetal } from "../geom/core.js";

const models = new Map();     // `${path}|${db}` -> {state: "loading"|"done"|"error", model, error, promise}
const players = new Map();    // the same key -> {every, frame, data, error, loading, playing}
let glEl = null;              // the one 3D viewer of the player, moved into the pane each time it is drawn
let timer = 0;

/** Forget what was read (a database update): the next draw asks again. */
export function invalidate(path = null) {
  for (const m of [models, players]) for (const k of [...m.keys()]) if (!path || k.startsWith(`${path}|`)) m.delete(k);
}

/** What the view shows (tests and the parity check). */
export function state(path, db = "") {
  const k = `${path}|${db || ""}`, e = models.get(k), p = players.get(k);
  return { model: e && e.model, frame: p ? p.frame : null, every: p ? p.every : null, frames: p && p.data ? p.data.frames.length : 0 };
}

const plain = (s) => String(s).replace(/<\/?(sub|sup)>/g, "");
const fmtT = (t) => String(Number(Number(t).toPrecision(6)));
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);
const quote = (s) => (/^[\w./@:+-]+$/.test(s) ? s : `'${String(s).replace(/'/g, "'\\''")}'`);
/** A registry label's markup (<sub>, <sup>) kept, everything else escaped (as the tab's labelHtml). */
const labelHtml = (esc, label) => esc(label || "").replace(/&lt;(\/?)(sub|sup)&gt;/g, "<$1$2>");

/** Draw the view of ``ctx.path`` (the document's file; ``ctx.db``: the open database, a hint) into ``host``. */
export async function draw(H, host, ctx) {
  const key = `${ctx.path}|${ctx.db || ""}`;
  let e = models.get(key);
  if (!e) {
    e = { state: "loading", model: null, error: null };
    const q = new URLSearchParams({ path: ctx.path });
    if (ctx.db) q.set("db", ctx.db);
    e.promise = H.api("properties/thermo?" + q).then((m) => { e.model = m; e.state = "done"; },
      (err) => { e.error = err.message; e.state = "error"; });
    models.set(key, e);
  }
  if (e.state === "loading") {
    host.innerHTML = `<p class="empty-note">Reading the thermo series…</p>`;
    e.promise.then(() => { if (host.isConnected) draw(H, host, ctx); });
    return;
  }
  const esc = H.esc;
  if (e.state === "error") { host.innerHTML = `<p class="empty-note">Thermo: ${esc(e.error)}</p>`; return; }
  const m = e.model;
  if (m.message || !m.curves || !m.curves.length) {
    host.innerHTML = `<p class="empty-note thm-empty">${esc(m.message || "No thermo series is stored for this run.")}</p>`;
    return;
  }
  host.innerHTML = layout(H, m);
  host.querySelector("[data-a=thermo-cli]").addEventListener("click", () => H.copyText(cliText(m), "Copied the mace plotting command"));
  await plots(H, host, m, key);
  player(H, host, m, key, ctx);
}

function cliText(m) { return `mace plotting --thermo ${quote(m.run)}${m.db ? ` --db ${quote(m.db)}` : ""}`; }

/** The Frames view of ``ctx.path``: the frame player alone (no thermo series), and the `mace animate` command
 * that draws the same frames (animexport.frames_from_path, the route's reader). */
export function drawFrames(H, host, ctx) {
  host.innerHTML = `<div class="frm"><div class="thm-player frm-player" role="group" aria-label="Frame player">
    <p class="empty-note">Reading the frames…</p></div></div>`;
  player(H, host, {}, `${ctx.path}|${ctx.db || ""}|frames`, ctx);
}

function layout(H, m) {
  const esc = H.esc;
  const plot = (c, i) => `<section class="thm-plot" data-key="${esc(c.key)}"><div class="thm-plot-h"><h4 class="thm-h">${labelHtml(esc, c.title)}</h4>
    <div class="thm-acts" data-c="${i}"></div></div>
    <div class="thm-chart" data-c="${i}" data-key="${esc(c.key)}" role="img" aria-label="${esc(plain(c.title))} against time"></div></section>`;
  const slot = m.note ? `<section class="thm-plot thm-slot"><div class="thm-plot-h"><h4 class="thm-h">Pressure</h4></div>
    <p class="thm-note" data-slot="pressure">${esc(cap(m.note))}.</p></section>` : "";
  // a text value (the E_tot drift's note) is a sentence under the table: a row of it widened the table over the player
  const text = (s) => s.unit === "category";
  const rows = (m.scalars || []).filter((s) => !text(s)).map((s) => `<tr data-name="${esc(s.key)}" title="${esc(s.description || "")}"><td class="thm-l">${labelHtml(esc, s.label)}</td>
    <td class="thm-v">${esc(s.display)}</td><td class="thm-u">${esc(s.unit_text || "")}</td></tr>`).join("");
  const table = rows ? `<table class="an-table num thm-table" aria-label="Stored MD values"><thead><tr><th scope="col">Property</th>
    <th scope="col">Value</th><th scope="col">Unit</th></tr></thead><tbody>${rows}</tbody></table>`
    : `<p class="empty-note">No MD averages are stored for this run.</p>`;
  const notes = [m.cut_time_ps != null ? `Dashed line: ${cap(m.cut_label)} (${fmtT(m.cut_time_ps)} ps).` : "", m.series_note || ""].filter(Boolean);
  return `<div class="thm">
    <div class="thm-main"><div class="thm-plots">${m.curves.map(plot).join("")}${slot}</div>
      ${notes.map((t) => `<p class="anr-note thm-series-note">${esc(t)}</p>`).join("")}</div>
    <aside class="thm-side" aria-label="Stored MD values and frames">
      <div class="thm-player" role="group" aria-label="Frame player"><p class="empty-note">Reading the frames…</p></div>
      <h4 class="thm-h">Stored MD values</h4>${table}${(m.scalars || []).filter(text).map((s) =>
        `<p class="anr-note thm-tnote" data-name="${esc(s.key)}" title="${esc(s.description || "")}">${labelHtml(esc, s.label)}: ${esc(s.display)}.</p>`).join("")}
      <div class="thm-cli-row"><code class="anr-cli thm-cli">${esc(cliText(m))}</code>
        <button type="button" class="tb-btn-text" data-a="thermo-cli" title="Copy the command that draws this view from materials.db (--format json: its numbers)">Copy Command</button></div>
    </aside></div>`;
}

/* ---------------------------------------------------------------- the plots */
const muted = () => (getComputedStyle(document.documentElement).getPropertyValue("--text-2") || "").trim();
const warn = () => (getComputedStyle(document.documentElement).getPropertyValue("--warning") || "").trim();
function shapes(m, t) {
  const out = [];
  if (m.cut_time_ps != null) out.push({ type: "line", name: "cut", xref: "x", yref: "paper", x0: m.cut_time_ps, x1: m.cut_time_ps, y0: 0, y1: 1,
    line: { dash: "dash", width: 1, color: muted() } });
  if (t != null) out.push({ type: "line", name: "cursor", xref: "x", yref: "paper", x0: t, x1: t, y0: 0, y1: 1, line: { width: 1.5, color: warn() } });
  return out;
}
function cursorTime(key) {
  const p = players.get(key);
  if (!p || !p.data) return null;
  const t = p.data.time_ps[p.frame];
  return t == null ? null : t;
}
async function plots(H, host, m, key) {
  await H.M().loadPlotly();
  if (!window.Plotly || !host.isConnected) return;
  const xt = `${m.time_label} (${m.time_unit})`;
  const t0 = cursorTime(key);
  for (const [i, c] of m.curves.entries()) {
    const el = host.querySelector(`.thm-chart[data-c="${i}"]`), acts = host.querySelector(`.thm-acts[data-c="${i}"]`);
    if (!el || !el.isConnected) continue;
    const opts = { ylog: false };
    const annotations = i === 0 && m.cut_time_ps != null ? [{ x: m.cut_time_ps, y: 1, xref: "x", yref: "paper", text: m.cut_label, showarrow: false,
      xanchor: "left", yanchor: "top", font: { size: 11, color: muted() } }] : [];
    const yt = `${c.label} (${c.unit})`;
    const drawIt = () => window.Plotly.react(el, [{ x: m.time_ps, y: c.y, mode: "lines", line: { color: accent(), width: 1.5 } }],
      themed({ xaxis: { title: { text: xt } }, yaxis: { title: { text: yt }, type: opts.ylog ? "log" : "linear" },
        margin: { l: 64, r: 12, t: 8, b: 40 }, shapes: shapes(m, cursorTime(key)), annotations }),
      { displaylogo: false, responsive: true });
    await drawIt();
    const name = `${String(m.run || "run").split("/").pop().replace(/\.[^.]+$/, "")}_${c.key}`;
    const image = async (format) => {
      const url = await window.Plotly.toImage(el, { format, width: el.clientWidth, height: el.clientHeight });
      save(PK.dataUrlBlob(url), `${name}.${format}`);
    };
    PK.attach(acts, { name, host: el, features: { logY: true, range: false, width: false },
      get: () => opts, set: (patch) => { Object.assign(opts, patch); drawIt(); },
      table: () => ({ columns: [xt, plain(yt)], rows: m.time_ps.map((x, k) => [x, c.y[k]]) }),
      axes: () => ({ x: xt, y: plain(yt) }),
      png: () => image("png"), svg: () => image("svg"),
      resetZoom: () => window.Plotly.relayout(el, { "xaxis.autorange": true, "yaxis.autorange": true }) },
    { toast: H.toast, download: save, icon: H.icon });
  }
  if (t0 !== cursorTime(key)) moveCursor(host, m, key);
}
function save(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = name; a.hidden = true;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
function moveCursor(host, m, key) {
  if (!window.Plotly) return;
  const t = cursorTime(key);
  host.querySelectorAll(".thm-chart").forEach((el) => { if (el.data) window.Plotly.relayout(el, { shapes: shapes(m, t) }); });
}

/* ---------------------------------------------------------------- the frame player */
/* The frames are read on first use (Play, the slider or Every), never when the view is drawn: a long dump is a
 * large read (REVIEW-P1-A finding 21). The first read asks for the default stride (every=auto: about 200 frames,
 * properties_routes.FRAMES_SHOWN), which the Every field then shows and changes. */
function load(H, host, m, key, ctx, p) {
  if (!p.loading) {
    const q = new URLSearchParams({ path: ctx.path, every: p.every == null ? "auto" : String(p.every) });
    if (ctx.db) q.set("db", ctx.db);
    p.loading = H.api("properties/frames?" + q).then((d) => {
      p.data = d; p.every = d.every; p.frame = Math.min(p.frame, d.frames.length - 1); p.refused = null; p.last = null;
    }, (err) => {
      // an Every refused for its size keeps the frames shown and the last Every read; its sentence goes by the field
      if (err.data && err.data.refused === "size") Object.assign(p, p.last || { every: null }, { refused: err.message, last: null, wanted: false });
      else p.error = err.message;
    }).finally(() => { p.loading = null; });
  }
  const box = host.querySelector(".thm-player");
  p.loading.then(() => { if (box && box.isConnected) player(H, host, m, key, ctx); });
}
/** The sentence of an Every refused for its size, by the Every field (the frames read before stay shown). */
function refusedNote(esc, p) {
  return p.refused ? `<p class="insp-hint thm-player-note thm-refused" role="status">${esc(p.refused)}</p>` : "";
}
function player(H, host, m, key, ctx) {
  let p = players.get(key);
  if (!p) { p = { every: null, frame: 0, data: null, error: null, refused: null, last: null, loading: null, playing: false, wanted: false, playNext: false }; players.set(key, p); }
  const box = host.querySelector(".thm-player");
  if (!box) return;
  const esc = H.esc;
  if (!p.data && !p.error) {
    // the Frames view is the player alone: opening it asks for the frames, so it reads them at once
    if (p.wanted || box.classList.contains("frm-player")) { load(H, host, m, key, ctx, p); return; }
    box.innerHTML = `<h4 class="thm-h">Frames</h4>
      <div class="thm-view thm-wait" role="img" aria-label="No frame read yet"><p class="empty-note">Play reads the run's frames.</p></div>
      <div class="thm-ctl">
        <button type="button" class="tb-btn-text thm-play" title="Read the frames and play them">Play</button>
        <input type="range" class="thm-frame" min="0" max="0" step="1" value="0" aria-label="Frame">
        <label class="thm-every-l" title="Read every n-th frame of the file (auto: about 200 frames)">Every <input type="number" class="field thm-every" min="1" step="1" value="${p.every == null ? "" : p.every}" placeholder="auto" aria-label="Read every n-th frame"> frames</label>
      </div>${refusedNote(esc, p)}`;
    const want = (play) => { p.wanted = true; p.playNext = play; load(H, host, m, key, ctx, p); };
    box.querySelector(".thm-play").addEventListener("click", () => want(true));
    const slider = box.querySelector(".thm-frame");
    slider.addEventListener("pointerdown", () => want(false));
    slider.addEventListener("keydown", () => want(false));
    box.querySelector(".thm-every").addEventListener("change", (ev) => {
      const v = Math.floor(Number(ev.target.value));
      if (v >= 1) p.every = v;
      want(false);
    });
    return;
  }
  if (p.error) {
    box.innerHTML = `<h4 class="thm-h">Frames</h4><p class="insp-hint thm-player-note">${esc(cap(p.error))}${/[.!?]$/.test(p.error) ? "" : "."}</p>`;
    return;
  }
  const d = p.data, n = d.frames.length;
  // the unwrapping note is the dump's (LAMMPS); a .pwo prints its positions as they are
  const periodic = !/\.pwo$/i.test(d.path) && d.frames.some((f) => (f.pbc || []).some(Boolean));
  const alone = box.classList.contains("frm-player");
  const animate = `mace animate ${quote(d.path)}`;
  box.innerHTML = `<h4 class="thm-h">Frames <span class="insp-hint thm-name" title="${esc(d.path)}">${esc(String(d.path).split("/").pop())}</span></h4>
    <div class="thm-view" role="img" aria-label="The frame shown"></div>
    <div class="thm-ctl">
      <button type="button" class="tb-btn-text thm-play" title="Play the frames">${p.playing ? "Pause" : "Play"}</button>
      <input type="range" class="thm-frame" min="0" max="${n - 1}" step="1" value="${p.frame}" aria-label="Frame">
      <label class="thm-every-l" title="Read every n-th frame of the file">Every <input type="number" class="field thm-every" min="1" step="1" value="${p.every}" aria-label="Read every n-th frame"> frames</label>
    </div>${refusedNote(esc, p)}
    <p class="thm-frame-out" aria-live="${p.playing ? "off" : "polite"}"></p>
    ${periodic ? `<p class="insp-hint thm-player-note">Atoms are unwrapped one by one, as the dump stores them, not as whole molecules.</p>` : ""}
    ${alone ? `<div class="thm-cli-row"><code class="anr-cli thm-cli">${esc(animate)}</code>
      <button type="button" class="tb-btn-text" data-a="frames-cli" title="Copy the command that writes these frames as an animation (GIF, WebM or MP4)">Copy Command</button></div>` : ""}`;
  if (alone) box.querySelector("[data-a=frames-cli]").addEventListener("click", () => H.copyText(animate, "Copied the mace animate command"));
  const slider = box.querySelector(".thm-frame"), out = box.querySelector(".thm-frame-out"), play = box.querySelector(".thm-play");
  const show = () => {
    const f = d.frames[p.frame], t = d.time_ps[p.frame];
    // a LAMMPS dump's label carries its time already (animexport's label, as Animate draws it)
    out.textContent = t == null || f.label.includes(" · t = ") ? f.label : `${f.label} · t = ${fmtT(t)} ps`;
    slider.value = String(p.frame);
    moveCursor(host, m, key);
    frame3d(H, box.querySelector(".thm-view"), f, d.frames);
  };
  slider.addEventListener("input", () => { p.frame = Number(slider.value); show(); });
  // one of the two (REVIEW-P1-A finding 23): the label says Play or Pause, so no aria-pressed; the frame line is a
  // live region only while paused, not rewritten aloud four times a second
  const setPlaying = (on) => {
    p.playing = on;
    play.textContent = on ? "Pause" : "Play";
    out.setAttribute("aria-live", on ? "off" : "polite");
    clearInterval(timer);
    if (!on) return;
    timer = setInterval(() => {
      if (!slider.isConnected || !p.playing) { clearInterval(timer); p.playing = false; return; }
      p.frame = (p.frame + 1) % n;
      show();
    }, 250);
  };
  play.addEventListener("click", () => setPlaying(!p.playing));
  box.querySelector(".thm-every").addEventListener("change", (ev) => {
    const v = Math.floor(Number(ev.target.value));
    if (!(v >= 1)) { ev.target.value = String(p.every); return; }
    clearInterval(timer);
    Object.assign(p, { every: v, frame: 0, data: null, error: null, refused: null, playing: false, wanted: true, playNext: false,
      last: { data: d, every: p.every, frame: p.frame } });
    player(H, host, m, key, ctx);
  });
  show();
  if (p.playNext) { p.playNext = false; setPlaying(true); }
}

/** The frame in the pane's 3D view (the app's one viewer factory, window.MACE.viewer, as the Builder's preview);
 * ``all``: every frame read, which the camera is fitted to. */
async function frame3d(H, slot, f, all = [f]) {
  const M = H.M();
  try { await M.load3Dmol(); } catch (err) { slot.textContent = err.message; return; }
  if (!slot.isConnected) return;
  if (!glEl) { glEl = document.createElement("div"); glEl.id = "thm-view-gl"; glEl.className = "thm-gl"; }
  const moved = glEl.parentElement !== slot;           // a new pane (the tab drew again): fit the frame afresh
  if (moved) slot.appendChild(glEl);
  const v = M.viewer("thm-view-gl");
  if (!v) return;                                   // no WebGL: the viewer says why in its place
  // the View commands act on the player while it is the view pointed at last (js/view_target.js); Reset View fits
  // the frames again
  v.maceView = { name: "the frame view", kind: "player", cell: () => (f.cell && f.pbc && f.pbc.some(Boolean) ? f.cell : null), pbc: () => f.pbc || [false, false, false],
    reset: () => { glEl.dataset.atoms = ""; frame3d(H, slot, f, all); },
    // its own display state (the View menu's Cell, Bonds, labels, style, range) kept from frame to frame in one pane
    display: !moved && v.maceView ? v.maceView.display : null, redraw: () => frame3d(H, slot, f, all) };
  if (v.resize) v.resize();
  // the bond radii and metals the structure view's bonds use (geom/core.js, the server's structures.BOND_EXTRA)
  const s = { symbols: f.symbols, numbers: f.numbers, cart: f.cart, cell: f.cell, pbc: f.pbc,
    radii: f.numbers.map(bondRadius), metal: f.numbers.map((z) => (isMetal(z) ? 1 : 0)) };
  const keep = v.getModel() ? v.getView() : null;
  v.removeAllModels(); v.removeAllShapes(); v.removeAllLabels();
  const atoms = s.cart.map((c, i) => ({ i, cart: c, image: false }));
  M.addModel(v, s, atoms, M.effDraw("ballstick", true));
  if (s.cell && s.pbc.some(Boolean)) M.drawCell(v, s, M.cssVar("--cell"), 0.03);
  // one camera for every frame (as Animate's, animexport.render_frames): fitted to the atoms (and cells) of all the
  // frames read, around their middle for a molecule, so the frames play as the file holds them (no frame is moved
  // or re-centered) and a molecule that drifts stays in view; it stays put from frame to frame
  const refit = () => {
    // at most about 20000 points: every frame of a short run, evenly spaced frames (the first and last kept) of a long one
    const step = Math.max(1, Math.ceil(all.length * s.cart.length / 20000));
    const used = all.filter((g, k) => k % step === 0 || k === all.length - 1);
    // each frame as a structure of its own (its atoms too: a slab's or polymer's vacuum box is fitted to them)
    const pts = used.flatMap((g) => M.fitPoints({ ...s, cart: g.cart, cell: g.cell, pbc: g.pbc }, g.cart.map((c) => ({ cart: c })), 1));
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const q of pts) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], q[k]); hi[k] = Math.max(hi[k], q[k]); }
    const pivot = s.pbc.some(Boolean) ? undefined : lo.map((x, k) => (x + hi[k]) / 2);
    M.fitView(v, s, atoms, 1, pts, pivot ? { pivot } : {});
    if (v.zoom) v.zoom(0.9);                       // room for the balls drawn at the outermost atoms
  };
  if (!(keep && !moved && glEl.dataset.atoms === String(atoms.length))) refit(); else v.setView(keep);
  glEl.dataset.atoms = String(atoms.length);
  v.render();
  // a viewer just moved into the pane is fitted again once the pane has its size
  if (moved) requestAnimationFrame(() => { if (glEl.isConnected) { if (v.resize) v.resize(); refit(); v.render(); } });
}
