/* The Builder dialog's live preview pane (BUILDER_UX_AUDIT.md §3; UX-BLD2), for every generic kind on both
 * hosts (the shared frame on the open document and the document-free panel):
 *  - one cached 3D viewer (window.MACE.viewer("bld-preview-gl")) moved into the open dialog's pane and back
 *    to a hidden holder on close; the result's atoms drawn as the main viewport draws them (addModel,
 *    drawCell, fitView, effDraw); drag turns, the wheel zooms, Reset view refits; each result is centered and
 *    zoomed by its own fit, and a turn the user gave the preview is kept on every update; without WebGL an SVG projection;
 *  - the update rule (round 59, Builder Q1): every change previews automatically after
 *    clamp(the last preview's time, 150 ms inline or 400 ms pool, 2,000 ms); one running pool preview per
 *    dialog (a change while it runs waits as the one queued request; the running result is dropped when
 *    one is queued; no worker is killed); an inline preview aborts the previous fetch; "Updating…" over the
 *    dimmed last drawing; the Auto-update switch (profile ui.builderAutoPreview, on by default); closing
 *    drops the queued request and cancels the outstanding task;
 *  - the size guards (outline only above 2,000 atoms, view-only above 5,000, refused above 250,000);
 *  - the readout (the server's texts, counts through fmtN) and Create's state (Create equals the preview);
 *  - the name prefill <formula>_<kind suffix>, and the report kinds' Copy and Save as….
 * Enumerating kinds (a candidate strip) have no preview route yet: the run route sends them to a job. */
import { loadCss } from "./lazy_util.js";
import { fmtN, EDIT_MAX, PREVIEW_MAX } from "./builder_util.js";
import * as profile from "../profile.js";

export const css = loadCss(import.meta.url, "../../css/builder_preview.css");
export const AUTO_KEY = "builderAutoPreview", MAX_DELAY = 2000;
/** The kinds whose preview is a request to an outside database: the fetch kinds' group, previewed on Fetch only. */
export const MANUAL_GROUPS = ["fetch"], AUTO_KEY_FETCH = "builderAutoPreviewFetch";
/** The pane's line while the values shown are refused (U-061): the last good preview stays, dimmed, under it. */
export const REFUSED_HINT = "Not built: fix the fields in red";
/** The prompt of an empty required field by its type, one rule for every Builder panel (U-060): a typed field "Enter
 * <label>", a list, an element or a file "Choose a/an <label>" (the label's first word in lower case, "COD ID" stays). */
export function promptOf(f) {
  const l = String(f.label || f.key).replace(/^[A-Z][a-z]*\b/, (w) => w.toLowerCase());
  if (f.type === "elements") return "Choose an element";
  if (f.type === "file") return "Choose a file";
  if (f.type === "atoms") return "Select atoms first";
  return ["choice", "dynamic_choice"].includes(f.type) ? `Choose ${/^[aeiou]/i.test(l) ? "an" : "a"} ${l}` : `Enter ${l}`;
}
/** A field's refusal as a sentence that names the field (U-061; the generic panel and Build Crystal): the leading quoted
 * key ("'crystal.a' " or "'crystal.a': ") becomes the field's label in its own case ("a must be at least 0.5 Å",
 * "Sites: line 2 ..."), a limit at the end takes the field's unit; another refusal keeps its words, a capital first. */
export function fieldSentence(key, label, unit, reason) {
  const t = String(reason || "");
  for (const head of [`'${key}': `, `'${key}' `]) {
    if (!t.startsWith(head)) continue;
    const s = `${label || key}${head.endsWith(": ") ? ": " : " "}${t.slice(head.length)}`;
    return unit && /\d$/.test(s) ? `${s} ${unit}` : s;
  }
  return t ? t[0].toUpperCase() + t.slice(1) : t;
}
const SUB = "₀₁₂₃₄₅₆₇₈₉";
/** A formula with real subscripts (C24 → C₂₄). */
export const subs = (f) => String(f || "").replace(/\d/g, (d) => SUB[d]);
const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,60}$/;
// the size field a refusal above MAX_BUILD_ATOMS is shown under
const SIZE_KEY = { "nano.tube": "tube.length", "nano.ribbon": "ribbon.length", "nano.wire": "wire.length",
  "nano.wulff": "wulff.size", "nano.cluster": "cluster.shells" };
const NOUN = { "nano.tube": "nanotube", "nano.ribbon": "nanoribbon", "nano.wire": "nanowire", "nano.wulff": "nanoparticle",
  "nano.cluster": "cluster" };
export const nounOf = (kind) => NOUN[kind.id] || (kind.id.startsWith("molecule.") ? "molecule" : "structure");

/** §1.1: whether the open document gets the result as ghosts: not for a document-free kind, nor for a kind
 * whose result has another periodicity than the document (a nanowire from bulk is a new object). */
export function ghostOf(kind, pbc) {
  const per = (pbc || []).filter(Boolean).length;
  return (kind.accepts || []).length > 0 && (kind.produces || []).includes(per);
}

/** §1.8: the name prefill, <formula>_<kind suffix> (C24_tube_6-6, Au85_wulff, C9H8O4). */
export function nameOf(kind, formula, v) {
  const t = v["tube.kind"] || "armchair", n = v["tube.n"] ?? 6;
  const suffix = {
    "nano.tube": () => `tube_${n}-${t === "armchair" ? n : t === "zigzag" ? 0 : v["tube.m"] ?? 0}`,
    "nano.ribbon": () => `ribbon_${v["ribbon.edge"] || "zigzag"}`,
    "nano.wire": () => `wire_${(v["wire.direction"] || [0, 0, 1]).join("")}`,
    "nano.wulff": () => "wulff", "nano.cluster": () => v["cluster.shape"] || "icosahedron",
    "molecule.from_smiles": () => "", "molecule.from_file": () => "", "molecule.perceive": () => "bonds",
  }[kind.id];
  const s = suffix ? suffix() : kind.id.split(".").pop();
  return (s ? `${formula}_${s}` : formula).replace(/[^A-Za-z0-9_.-]+/g, "_").slice(0, 61);
}

/** The formula the name uses: the server's readout, or for an outline-only answer (sized from the estimate,
 * which names no formula) a one-element kind's <symbol><N> (Au7789); otherwise null. */
export function formulaOfAnswer(kind, r, v) {
  const f = r && r.readout && r.readout.formula;
  if (f || !r || !r.outline_only) return f || null;
  const k = Object.keys(v).find((x) => x.endsWith(".element")), e = k ? [].concat(v[k] || []) : [];
  return e.length === 1 && /^[A-Z][a-z]?$/.test(String(e[0])) && r.n ? `${e[0]}${r.n}` : null;
}

/** FIX-W20 b20: a 0D result's atoms moved onto the open document's frame. The route boxes a molecule result
 * again (Structure.to_ase with the GUI's vacuum) and the document is drawn in its own box, so the ghost sat
 * away from the molecule it came from. The shift is the one that puts the most result atoms on a document
 * atom of the same element (the atoms a kind keeps: Perceive Bonds, Remove and Cap, Swap, Attach); with
 * fewer than half of them matched (Embed 3D's new coordinates) the centroids are matched instead. A
 * translation only: Embed 3D's new orientation stays (Kabsch registration is backlog). */
export function registered(atoms, doc, tol = 0.05) {
  const A = atoms && atoms.cart, B = doc && doc.cart, sa = (atoms && atoms.symbols) || [], sb = (doc && doc.symbols) || [];
  if (!A || !A.length || !B || !B.length || (atoms.pbc || []).some(Boolean)) return atoms;
  const mean = (P) => [0, 1, 2].map((k) => P.reduce((t, p) => t + p[k], 0) / P.length);
  let best = null, hits = -1;
  // the candidate shifts: the result's rarest element onto each document atom of that element
  const count = {};
  sa.forEach((s) => { count[s] = (count[s] || 0) + 1; });
  const rare = sa.reduce((m, s, i) => (m < 0 || count[s] < count[sa[m]] ? i : m), -1);
  const cands = sb.map((s, j) => (s === sa[rare] ? [0, 1, 2].map((k) => B[j][k] - A[rare][k]) : null)).filter(Boolean);
  if (cands.length * A.length * B.length <= 4e6) {
    for (const t of cands) {
      let n = 0;
      for (let i = 0; i < A.length; i++) {
        const p = [A[i][0] + t[0], A[i][1] + t[1], A[i][2] + t[2]];
        for (let j = 0; j < B.length; j++) {
          if (sb[j] === sa[i] && Math.abs(B[j][0] - p[0]) < tol && Math.abs(B[j][1] - p[1]) < tol && Math.abs(B[j][2] - p[2]) < tol) { n++; break; }
        }
      }
      if (n > hits) { hits = n; best = t; }
    }
  }
  const t = best && hits * 2 >= A.length ? best : ((ca, cb) => [0, 1, 2].map((k) => cb[k] - ca[k]))(mean(A), mean(B));
  return { ...atoms, cart: A.map((p) => [p[0] + t[0], p[1] + t[1], p[2] + t[2]]) };
}

/** A Hill formula of symbols (C and H first when there is carbon), for a report's file name. */
export function formulaOf(symbols) {
  const c = {};
  for (const s of symbols || []) c[s] = (c[s] || 0) + 1;
  const keys = Object.keys(c).sort(), first = c.C ? ["C", "H"].filter((e) => c[e]) : [];
  return first.concat(keys.filter((e) => !first.includes(e))).map((e) => e + (c[e] > 1 ? c[e] : "")).join("") || "structure";
}

/** A report kind's summary ("2D drawing of CH4O; …"): the formula after its first " of " with real subscripts. */
export function reportSummary(H, text) {
  const m = /^([^;]*? of )([A-Z][A-Za-z0-9]*)(?=;|$)/.exec(String(text));
  if (!m || !/^(?:[A-Z][a-z]?\d*)+$/.test(m[2])) return H.esc(text);
  return H.esc(m[1]) + H.esc(subs(m[2])) + H.esc(String(text).slice(m[0].length));
}

/** The readout's HTML (§1.5): the server's texts, never a length formatted here. */
export function readoutHtml(H, r, showSeed) {
  if (!r) return "";
  if (r.report !== undefined) return r.summary ? `<p>${reportSummary(H, r.summary)}</p>` : "";
  const ro = r.readout || {}, est = r.estimate || {}, n = r.n !== undefined ? r.n : est.n_atoms;
  const one = [ro.formula ? `<b>${H.esc(subs(ro.formula))}</b>` : "", n !== undefined && n !== null ? `<b>${fmtN(n)}</b> atoms` : "",
    ro.dimensionality ? H.esc(ro.dimensionality) : ""].filter(Boolean).join(" · ");
  // the seed only while the Seed row shows (FIX-W20 b17): the server's note "ETKDG v3 seed N" (molecule._finish;
  // the build record and the summary keep it whole) reads "ETKDG v3" while the row is hidden
  const seeded = r.seed !== undefined && r.seed !== null, tail = seeded ? ` seed ${r.seed}` : null;
  const notes = (ro.notes || []).map((x) => (tail && !showSeed && String(x).endsWith(tail) ? String(x).slice(0, -tail.length) : x));
  const said = !!tail && notes.some((x) => String(x).endsWith(tail));
  const three = notes.concat(showSeed && seeded && !said ? [`seed ${r.seed}`] : []);
  const warn = [];
  if (r.outline_only) warn.push(`Preview shows the outline only above ${fmtN(PREVIEW_MAX)} atoms`);
  if (est.view_only) warn.push(`Opens view-only: more than ${fmtN(EDIT_MAX)} atoms (the editor's limit)`);
  return [one, ro.diameter || ro.width || "", three.map((x) => H.esc(x)).join(" · ")].filter(Boolean).map((x) => `<p>${x}</p>`).join("")
    + warn.map((x) => `<p class="warn bld-outline-note">${H.esc(x)}</p>`).join("");
}

function download(text, name, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url; a.download = name; a.hidden = true;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** RDKit's drawing as the pane shows it (FIX-W20 b43e): no white background box, and its black ink (bonds,
 * carbon's labels) in the theme's text color; Copy and Save as… keep RDKit's own SVG. */
export function themedSvg(text) {
  const ink = (window.MACE && window.MACE.cssVar && window.MACE.cssVar("--text")) || "currentColor";
  return String(text).replace(/(<rect\b[^>]*?)fill:#[Ff]{6}([^>]*>)/, "$1fill:none$2").replace(/#0{6}\b/g, ink);
}

/** The theme color `name` ("#rrggbb" or "rgb(r, g, b)") as its relative luminance (WCAG), or null. */
function luminance(name) {
  const t = String((window.MACE && window.MACE.cssVar && window.MACE.cssVar(name)) || "").trim();
  const h = /^#([0-9a-f]{6})$/i.exec(t), r = /^rgba?\((\d+),\s*(\d+),\s*(\d+)/i.exec(t);
  const c = h ? [0, 2, 4].map((k) => parseInt(h[1].slice(k, k + 2), 16)) : r ? [r[1], r[2], r[3]].map(Number) : null;
  if (!c) return null;
  const lin = c.map((x) => { x /= 255; return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; });
  return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
}
/** On a dark preview background (FIX-W20 cD2) every atom gets a thin outline in the theme's muted text color,
 * so a carbon's dark gray still stands out (3:1 and more); a light background keeps the viewport's look. */
function outlineOnDark(v) {
  const bg = luminance("--viewport-bg");
  if (!v || !v.setViewStyle || bg === null || (bg >= 0.18 && !v.__bpOutline)) return;
  v.__bpOutline = bg < 0.18;
  try { v.setViewStyle(v.__bpOutline ? { style: "outline", color: window.MACE.cssVar("--text-2"), width: 0.05 } : { style: "" }); } catch (e) { /* WebGL1: no outline */ }
}

/* ---------------------------------------------------------------- the viewer */
let holder = null;
function glElement() {
  let el = document.getElementById("bld-preview-gl");
  if (!el) {
    holder = document.createElement("div");
    holder.className = "bp-holder";
    holder.hidden = true;
    el = document.createElement("div");
    el.id = "bld-preview-gl";
    el.className = "bp-gl";
    holder.appendChild(el);
    document.body.appendChild(holder);
  }
  return el;
}

/** The SVG projection of the atoms (no WebGL): onto the two directions of largest extent, far atoms first. */
function atomsSvg(H, s, box) {
  const M = window.MACE, P = s ? s.cart : [];
  const pts = P.length ? P : box || [];
  if (!pts.length) return "";
  const ext = [0, 1, 2].map((k) => Math.max(...pts.map((p) => p[k])) - Math.min(...pts.map((p) => p[k])));
  const ax = [0, 1, 2].sort((a, b) => ext[b] - ext[a]), [i, j, k] = ax;
  const xs = pts.map((p) => p[i]), ys = pts.map((p) => p[j]), pad = 1.6;
  const x0 = Math.min(...xs) - pad, y1 = Math.max(...ys) + pad, w = Math.max(...xs) + pad - x0, h = y1 - Math.min(...ys) + pad;
  const order = P.map((_, n) => n).sort((a, b) => P[a][k] - P[b][k]);
  const c = order.map((n) => `<circle cx="${(P[n][i] - x0).toFixed(2)}" cy="${(y1 - P[n][j]).toFixed(2)}" r="${s.symbols[n] === "H" ? 0.3 : 0.55}"
    fill="${H.esc(M.elementColor ? M.elementColor(s.symbols[n]) : "var(--text-3)")}" stroke="var(--text-2)" stroke-width="${(h / 180).toFixed(3)}"/>`).join("");
  const outline = !P.length ? `<rect x="${pad}" y="${pad}" width="${(w - 2 * pad).toFixed(2)}" height="${(h - 2 * pad).toFixed(2)}" fill="none"
    stroke="var(--text-3)" stroke-dasharray="${(h / 60).toFixed(2)}" stroke-width="${(h / 250).toFixed(3)}"/>` : "";
  return `<svg class="bp-svg-atoms" viewBox="0 0 ${w.toFixed(2)} ${h.toFixed(2)}" preserveAspectRatio="xMidYMid meet" aria-hidden="true">${outline}${c}</svg>`;
}

/* ---------------------------------------------------------------- the pane */
/** Mount the pane in `dlg`'s body. o: {route, report, body: async () => request, key: () => values key,
 * blocked: () => hint text or "", onAnswer(r), onError(e), gate({label, disabled}), formula: () => text}. */
export function mount(H, kind, dlg, o) {
  const body = dlg.querySelector(".bld-body"), readout = body.querySelector(".bld-readout");
  const S = H.shell();
  const pane = document.createElement("section");
  pane.className = "bp-pane";
  pane.setAttribute("aria-label", "Preview");
  // a fetch kind's preview asks an outside server: it starts with Auto-update off and a Fetch button, its switch
  // kept apart from the other kinds' (Marcus, 2026-11-12: Q-B4 a); every other kind stays automatic
  const asks = MANUAL_GROUPS.includes(kind.group), autoKey = asks ? AUTO_KEY_FETCH : AUTO_KEY;
  const auto0 = asks ? profile.ui(autoKey, false) === true : profile.ui(autoKey, true) !== false;
  pane.innerHTML = `<div class="bp-head"><span class="bp-title">Preview</span><span class="bp-badge" role="status" hidden>Updating…</span>
      <span class="bp-gap"></span><span class="su-switch bp-auto"><input type="checkbox" role="switch" id="bp-auto-${H.esc(kind.id.replace(/\W/g, "_"))}"
        aria-checked="${auto0}"${auto0 ? " checked" : ""} aria-label="Auto-update"><span aria-hidden="true">Auto-update</span></span>
      <button type="button" class="icon-btn sm bp-reset" aria-label="Reset view" data-tip="Reset view">${H.icon("rotate-ccw")}</button></div>
    <div class="bp-view" role="img" aria-label="Preview"><div class="bp-svg"></div><div class="bp-report bld-report" hidden></div>
      <p class="bld-hint bp-hint" role="status" hidden></p><button type="button" class="tb-btn-text bp-update" hidden>${asks ? "Fetch" : "Update preview"}</button></div>`;
  body.classList.add("bp-split");
  dlg.classList.add("bp-wide");
  body.prepend(pane);
  if (readout) pane.appendChild(readout);
  const q = (s) => pane.querySelector(s), view = q(".bp-view"), badge = q(".bp-badge"), hintEl = q(".bp-hint"), upd = q(".bp-update");
  const sw = q(".bp-auto input"), svg = q(".bp-svg"), rep = q(".bp-report");
  const gl = glElement();
  view.prepend(gl);
  const M = window.MACE;
  // userTurn: the orientation the user turned the preview to (kept until Reset view); fitTurn: the one the last draw left
  let v = null, glOk = true, userTurn = null, fitTurn = null;
  const live = {
    el: pane, seed: null, last: null, lastMs: null, runs: 0, shownKey: null, failKey: null, auto: auto0,
    timer: 0, running: null, queued: null, ctl: null, inflight: false, closed: false, base: kind.pool ? 400 : 150,
    delay() { return Math.min(MAX_DELAY, Math.max(this.base, this.lastMs === null ? this.base : this.lastMs)); },
    /** A change of the form (now: at once, whatever Auto-update says: Update preview, a new seed). */
    change(now = false) {
      if (this.closed) return;
      clearTimeout(this.timer);
      this.timer = 0;
      const hint = o.blocked();
      hintEl.textContent = hint || "";
      hintEl.hidden = !hint;
      if (hint) {
        if (this.queued) { this.queued.res(null); this.queued = null; }
        if (this.ctl && !this.running && !(kind.pool && this.inflight)) this.ctl.abort();
        this.state();
        return;
      }
      const key = o.key();
      if (now || (this.auto && key !== this.shownKey && key !== this.failKey)) this.timer = setTimeout(() => this.fire(), now ? 0 : this.delay());
      this.state();
    },
    async fire() {
      this.timer = 0;
      const key = o.key();
      let r;
      try {
        r = await this.run(await o.body());
      } catch (e) {
        if (e.name === "AbortError" || this.closed) return;
        this.failKey = key;
        o.onError(e);
        this.state();
        return;
      }
      if (!r || this.closed) return;
      this.failKey = null;
      if (kind.seeded && r.seed !== undefined && r.seed !== null) this.seed = r.seed;
      const big = r.estimate && r.estimate.refusal;
      if (big) {
        this.failKey = key;
        o.onError({ data: { refusals: [{ reason: big, axis: SIZE_KEY[kind.id] || "" }] } });
      }
      this.last = r;
      if (!big) this.shownKey = key;
      await this.draw(r);
      if (!big) o.onAnswer(r);
      this.state();
    },
    /** One preview request: an inline answer, or a pool task (one at a time from the moment its request is
     * sent: an aborted POST does not stop the task the server already queued, so a pool kind's newest values
     * wait as the one queued request while a request is in flight or its task runs). */
    async run(req) {
      if (this.running || (kind.pool && this.inflight)) {
        if (this.queued) this.queued.res(null);
        return new Promise((res, rej) => { this.queued = { req, res, rej }; this.state(); });
      }
      if (this.ctl) this.ctl.abort();
      const c = this.ctl = new AbortController(), t0 = performance.now();
      this.runs += 1;
      this.sentAt = performance.now();
      this.inflight = true;
      this.state();
      // the queued request goes out once this one ends; this one's answer is then dropped
      const next = () => {
        if (this.closed || !this.queued) return false;
        const n = this.queued;
        this.queued = null;
        this.run(n.req).then(n.res, n.rej);
        return true;
      };
      let r;
      try {
        r = await H.api(o.route, { body: req, signal: c.signal, withStatus: true });
      } catch (e) {
        if (this.ctl === c) this.inflight = false;
        if (next()) return null;
        throw e;
      }
      if (this.ctl === c) this.inflight = false;
      if (this.closed) {
        // closed while the request was in flight: its task is canceled as soon as it is known
        if (r.status === 202 && r.data && r.data.task) S.cancelTask(r.data.task.id);
        return null;
      }
      // aborted after its headers came, while its body was read: the page's api then answers a 200 with
      // {error: "OK"} (no preview, no cell), which draw() cannot draw (F456-65); dropped as an aborted request is
      if (c.signal.aborted) {
        if (r.status === 202 && r.data && r.data.task) S.cancelTask(r.data.task.id);
        if (next()) return null;
        throw new DOMException("a newer request replaced this one", "AbortError");
      }
      if (!(r.status === 202 && r.data && r.data.task)) {
        this.lastMs = performance.now() - t0;
        return next() ? null : r.data;
      }
      this.running = r.data.task;
      let out = null, err = null;
      try { out = await S.awaitTask(r.data.task); } catch (e) { err = e; }
      this.running = null;
      this.lastMs = performance.now() - t0;
      if (this.closed) return null;
      if (next()) return null;
      if (err) throw err;
      return out;
    },
    /** The pane's and Create's state: dimmed with "Updating…" while a preview is scheduled, queued or running; dimmed
     * with REFUSED_HINT while the values shown are refused (Create is off until the fields in red change, U-061). */
    state() {
      if (this.closed) return;
      const hint = o.blocked(), key = o.key(), fresh = key === this.shownKey, waiting = !!(this.timer || this.running || this.queued || this.inflight);
      // refused: the answer for these values was a refusal the form shows (under a field, or in the list above it)
      const busy = !hint && waiting, refused = !hint && !waiting && key === this.failKey
        && !!(pane.closest("dialog") || pane).querySelector(".bld-field-refusal, .bld-refusals:not([hidden])");
      badge.hidden = !(busy && this.last);
      hintEl.textContent = hint || (refused ? REFUSED_HINT : "");
      hintEl.hidden = !(hint || refused);
      view.dataset.refused = String(refused);
      view.classList.toggle("bp-dim", !!this.last && (!fresh || !!hint));
      upd.hidden = !!hint || this.auto || fresh;
      view.dataset.state = hint ? "hint" : busy ? "updating" : fresh ? "fresh" : "stale";
      let g = { label: "Create", disabled: false };
      if (hint || key === this.failKey) g = { label: "Create", disabled: true };
      else if (!fresh && this.auto) g = { label: "Updating preview…", disabled: true };
      else if (!fresh) g = { label: "Create (not previewed)", disabled: false };
      o.gate(g);
    },
    async draw(r) {
      readout.innerHTML = readoutHtml(H, r, this.seedShown());
      if (r.report !== undefined) return this.report(r.report);
      const core = await import("../geom/core.js");
      const s = r.preview ? core.decodePacked(r.preview) : null;
      this.structure = s;
      const est = r.estimate || {}, d0 = (kind.produces || []).length === 1 && kind.produces[0] === 0;
      let box = null;
      if (!s) {
        // outline only: the cell, or for a 0D result the estimate's bounding box
        const C = d0 && est.bbox ? [[est.bbox[0], 0, 0], [0, est.bbox[1], 0], [0, 0, est.bbox[2]]] : r.cell;
        if (C) box = [0, 1].flatMap((i) => [0, 1].flatMap((j) => [0, 1].map((k) => [0, 1, 2].map((x) => i * C[0][x] + j * C[1][x] + k * C[2][x]))));
        this.outline = C;
      }
      const label = `Preview: ${subs((r.readout || {}).formula || "")} ${nounOf(kind)}, ${fmtN(r.n || est.n_atoms || 0)} atoms`
        + ((r.readout || {}).diameter ? `, ${r.readout.diameter}` : "");
      view.setAttribute("aria-label", label.replace("Preview:  ", "Preview: "));
      if (glOk && !v) {
        try { await M.load3Dmol(); } catch (e) { glOk = false; }
        v = glOk ? M.viewer("bld-preview-gl") : null;
        // the View commands act on the preview while it is the view pointed at last (js/view_target.js)
        if (v) v.maceView = { name: "the preview", kind: "pane", area: view, reset: () => this.reset(), redraw: () => { if (v && this.last && this.last.preview) this.draw(this.last); },
          cell: () => (this.structure && this.structure.pbc && this.structure.pbc.some(Boolean) ? this.structure.cell : null) };
        if (!v) { glOk = false; gl.querySelectorAll(".no3d").forEach((x) => x.remove()); }
      }
      if (!v) {
        svg.innerHTML = atomsSvg(H, s, box);
        gl.hidden = true;
        pane.dataset.drawn = "svg";
        this.atoms = s ? s.numbers.length : 0;
        this.drawnAt = performance.now();
        return;
      }
      const keep = v.getModel() ? v.getView() : null;
      // a turn since the last draw (q and -q are one orientation) is the user's, kept on every result after it
      const sameTurn = (q, w) => Math.abs(q.reduce((t, x, k) => t + x * w[k], 0)) >= 1 - 1e-6;
      if (keep && fitTurn && !sameTurn(keep.slice(4), fitTurn)) userTurn = keep.slice(4);
      // the orientation q about the fitted view's center, zoomed as fitView zooms: 85 % of the limiting side
      const turnFit = (q, pts) => {
        const w0 = v.getView(), el = v.getCanvas ? v.getCanvas() : null;
        v.setView([...w0.slice(0, 4), ...q]);
        const c = { x: -w0[0], y: -w0[1], z: -w0[2] }, xyz = pts.map((p) => ({ x: p[0], y: p[1], z: p[2] }));
        for (let pass = 0; pass < 3 && el && v.modelToScreen && xyz.length; pass++) {
          if (!(v.paintNow && v.paintNow())) { try { if (v.setSlabAndFog) v.setSlabAndFog(); if (v.scene && v.scene.updateMatrixWorld) v.scene.updateMatrixWorld(true); } catch (e) { /* not drawn yet */ } }
          const w = v.WIDTH || el.clientWidth, h = v.HEIGHT || el.clientHeight, o = v.modelToScreen(c);
          let hw = 0, hh = 0;
          for (const p of v.modelToScreen(xyz)) { hw = Math.max(hw, Math.abs(p.x - o.x)); hh = Math.max(hh, Math.abs(p.y - o.y)); }
          if (!(w > 0 && h > 0 && hw > 0 && hh > 0)) break;
          const f = 0.85 * Math.min(w / (2 * hw), h / (2 * hh));
          if (Math.abs(f - 1) < 0.005) break;
          v.zoom(f);
        }
      };
      v.removeAllModels(); v.removeAllShapes(); v.removeAllLabels();
      v.cellCorners = [];
      const pts = s ? s.cart : box;
      const ext = Math.max(...[0, 1, 2].map((k) => Math.max(...pts.map((p) => p[k])) - Math.min(...pts.map((p) => p[k]))), 1e-6);
      outlineOnDark(v);
      if (s) {
        const atoms = s.cart.map((p, i) => ({ i, cart: p, image: false }));
        M.addModel(v, s, atoms, M.effDraw("ballstick", true));
        if (s.pbc && s.pbc.some(Boolean)) M.drawCell(v, s, M.cssVar("--cell"), 0.03);
        // the result's own fit (its center, view and zoom), then the user's turn about that center, fitted again
        M.fitView(v, s, atoms, 1, null, { done: () => {
          if (userTurn) turnFit(userTurn, M.fitPoints(s, atoms));
          fitTurn = v.getView().slice(4);
        } });
      } else {
        // the outline's edges a few pixels wide however big the particle (0.05 Å vanished at 8,000 atoms)
        M.drawCell(v, { cell: this.outline, pbc: [true, true, true], origin: [0, 0, 0] }, M.cssVar("--text-2"), Math.max(0.05, ext / 250));
        const m = v.addModel();
        m.addAtoms(box.map((p, k) => ({ elem: "H", x: p[0], y: p[1], z: p[2], index: k, bonds: [] })));
        m.setStyle({}, {});
        v.zoomTo({ model: m });
        v.removeModel(m);
        fitTurn = v.getView().slice(4);
      }
      this.atoms = s ? s.numbers.length : 0;
      pane.dataset.drawn = s ? "atoms" : "outline";
      this.drawnAt = performance.now();
      v.resize();
      v.render();
    },
    reset() {
      if (v && this.last && this.last.preview) { userTurn = null; fitTurn = null; this.draw(this.last); }
    },
    seedShown() {
      const row = dlg.querySelector('.sf-field[data-key="seed"]');
      return !!(row && !row.hidden && row.offsetParent !== null);
    },
    /** A report kind's output, live in the pane (an SVG as an image, other text in a <pre>). */
    report(rr) {
      const text = rr && typeof rr.text === "string" ? rr.text : JSON.stringify(rr, null, 2);
      gl.hidden = true;
      rep.innerHTML = "";
      if (rr && rr.format === "svg") {
        const img = document.createElement("img");
        img.alt = "The drawing";
        img.className = "bp-depict";
        img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(themedSvg(text));
        rep.appendChild(img);
      } else {
        const pre = document.createElement("pre");
        pre.textContent = text;
        rep.appendChild(pre);
      }
      rep.hidden = false;
      this.text = text;
      this.format = rr && rr.format;
      const copy = dlg.querySelector('.bld-foot [data-act="copy"]');
      if (copy) copy.dataset.copy = text;
      pane.dataset.drawn = "report";
    },
    /** Report kinds: the file name Save as… gives (<formula>_depiction.svg, <formula>.smi, <formula>.mol). */
    saveName() {
      const f = o.formula();
      return this.format === "svg" ? `${f}_depiction.svg` : this.format === "smiles" ? `${f}.smi` : this.format === "molfile" ? `${f}.mol` : `${f}.txt`;
    },
    save() { if (this.text !== undefined) download(this.text, this.saveName(), this.format === "svg" ? "image/svg+xml" : "text/plain"); },
    close() {
      if (this.closed) return;
      this.closed = true;
      clearTimeout(this.timer);
      if (this.queued) { this.queued.res(null); this.queued = null; }
      if (this.ctl && !(kind.pool && this.inflight)) this.ctl.abort();
      if (this.running) S.cancelTask(this.running.id);
      if (v) { v.removeAllModels(); v.removeAllShapes(); v.removeAllLabels(); }
      gl.hidden = false;
      if (holder) holder.appendChild(gl);
    },
  };
  sw.addEventListener("change", () => {
    live.auto = sw.checked;
    sw.setAttribute("aria-checked", String(sw.checked));
    profile.setUi(autoKey, sw.checked);
    live.change();
  });
  upd.addEventListener("click", () => live.change(true));
  q(".bp-reset").addEventListener("click", () => live.reset());
  dlg.__bp = live;
  return live;
}

/** A report kind's footer: Copy, Save as…, Close (no Result, Name or Create). */
export function reportFoot(H, dlg, live, close) {
  const foot = dlg.querySelector(".bld-foot");
  foot.innerHTML = `<span class="bld-spacer"></span><button type="button" class="tb-btn-text" data-act="copy">Copy</button>
    <button type="button" class="tb-btn-text" data-act="save">Save as…</button><button type="button" class="tb-btn-text primary" data-act="close">Close</button>`;
  const copy = foot.querySelector('[data-act="copy"]');
  copy.addEventListener("click", () => { if (live.text !== undefined) H.copyText(live.text, "Copied"); });
  foot.querySelector('[data-act="save"]').addEventListener("click", () => live.save());
  foot.querySelector('[data-act="close"]').addEventListener("click", close);
  const out = dlg.querySelector(".bld-out");
  if (out) out.hidden = true;
  return copy;
}

export const nameOk = (s) => NAME_RE.test(s);

/** F456-184, one rule for the Builder panels: while Create (`go`) is grayed, a reason for it is in view. When no
 * shown refusal (under its field, or in the panel's list) is inside the panel's scrolled body and the window, the
 * first one is scrolled to the nearest edge (a reason already in view never moves the form). */
export function reasonInView(dlg, go) {
  if (!dlg || !go || !go.disabled || !dlg.open) return;
  const shown = [...dlg.querySelectorAll(".bld-field-refusal, .bld-refusals:not([hidden])")].filter((x) => x.getClientRects().length);
  if (!shown.length) return;
  const b = (dlg.querySelector(".dlg-body") || dlg).getBoundingClientRect(), top = Math.max(b.top, 0), bottom = Math.min(b.bottom, innerHeight);
  const seen = (x) => { const r = x.getBoundingClientRect(); return r.height > 0 && r.bottom > top && r.top < bottom; };
  if (!shown.some(seen)) shown[0].scrollIntoView({ block: "nearest" });
}
