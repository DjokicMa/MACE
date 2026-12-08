/* Inspector › Biomolecule (1.1.7, BUILDER §15.9; BUILDER_UX_AUDIT.md §3.8): a document with chain and residue names
 * (the payload's residues, BK110: a protein's PDB or mmCIF, a fetched or built protein), at any size (a view-only
 * protein over 5,000 atoms too). Loaded with the first such document (shell.js appendBio), never at boot.
 *  - Color: Chain · Residue · Element, the document's Atom colors (atomColor; Element is the color scheme), and the
 *    legend of what is drawn;
 *  - Show: Water and Ions (a residue of one atom that is not water), hidden from the drawing only: the document, its
 *    selection and a Builder source keep them (shell.js hiddenFilter);
 *  - Sequence: one strip per chain in one-letter codes (X for a residue outside the 20 amino acids and the
 *    nucleotides; every residue's name on hover), numbered every 10 residues; a click selects the residue's atoms,
 *    Shift-click extends from the last one, and the strip marks the residues of the selection. Waters are not
 *    sequence: Show counts them.
 *  - Cartoon (1.1.7, viewport/cartoon.js): the document drawn as a protein cartoon (the Style Cartoon (proteins), or
 *    Atom drawing Cartoon): its shape, helix width, coil radius, strand arrows, opacity and smoothness, each a
 *    display value of this document (the dot) with its Settings default (Save as Default); the secondary structure
 *    comes from the bio.secondary kind (builder/run, once per set of names), and the polymer atoms are left out of
 *    the drawing but for the selected residues; ligands, ions and waters follow their own switches;
 *  - Chains: each chain shown or hidden, and its color for Custom chain colors (this document, this session).
 * The colors are the --bio-* tokens (css/tokens.css), read with cssVar; app.js colorSpec draws with bioColors(), and
 * so does the cartoon. */
import { loadCss } from "./lazy_util.js";
import * as DS from "../viewport/display_state.js";
import * as docprefs from "../docprefs.js";

export const css = loadCss(import.meta.url, "../../css/builder_bio.css");
const M = () => window.MACE;
const ONE = { ALA: "A", ARG: "R", ASN: "N", ASP: "D", CYS: "C", GLN: "Q", GLU: "E", GLY: "G", HIS: "H", ILE: "I", LEU: "L",
  LYS: "K", MET: "M", PHE: "F", PRO: "P", SER: "S", THR: "T", TRP: "W", TYR: "Y", VAL: "V",
  DA: "A", DC: "C", DG: "G", DT: "T", A: "A", C: "C", G: "G", U: "U" };
/* the residue classes by side chain (Lehninger, Principles of Biochemistry, ch. 3: negatively and positively charged,
 * polar uncharged, nonpolar; the aromatic Phe and Trp with the nonpolar, Tyr polar by its OH); the rest is Other */
export const CLASSES = [["acidic", "Acidic"], ["basic", "Basic"], ["polar", "Polar"], ["nonpolar", "Nonpolar"], ["other", "Other"]];
const CLASS_OF = { ASP: "acidic", GLU: "acidic", ARG: "basic", LYS: "basic", HIS: "basic", SER: "polar", THR: "polar", ASN: "polar",
  GLN: "polar", CYS: "polar", TYR: "polar", GLY: "nonpolar", ALA: "nonpolar", VAL: "nonpolar", LEU: "nonpolar", ILE: "nonpolar",
  MET: "nonpolar", PRO: "nonpolar", PHE: "nonpolar", TRP: "nonpolar" };
export const WATERS = ["HOH"];
export const CHAIN_COLORS = 8;
const COLOR = [["chain", "Chain"], ["residue", "Residue"], ["scheme", "Element"]];
// 1.1.7: the protein cartoon's colors (the second row of the Color control)
const COLOR2 = [["ss", "Structure"], ["position", "Position"], ["bfactor", "B-factor"], ["custom", "Custom"]];
export const SS_TOKENS = { h: "--bio-ss-helix", s: "--bio-ss-strand", c: "--bio-ss-coil" };
export const SS_NAMES = [["h", "Helix"], ["s", "Strand"], ["c", "Coil"]];
const NEEDS_B = "Needs B-factors (a PDB or mmCIF file)";
const hasB = (r) => Array.isArray(r.b) && r.b.length === r.of.length;
const fmtN = (n) => Number(n).toLocaleString("en-US");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

/** What the names hold, once per residues object: chains in order of appearance, and per group its chain, name,
 * number, class, one-letter code and atoms; waters and single-atom ions. */
const infoCache = new WeakMap();
export function info(r) {
  if (infoCache.has(r)) return infoCache.get(r);
  const chains = [], chainOf = new Map(), groups = r.groups.map((g) => {
    const [chain, res, seq] = g.split(":");
    if (!chainOf.has(chain)) { chainOf.set(chain, chains.length); chains.push(chain); }
    return { g, chain, res, seq, ci: chainOf.get(chain), cls: CLASS_OF[res] || "other", one: ONE[res] || "X", atoms: [] };
  });
  r.of.forEach((k, i) => { if (k >= 0) groups[k].atoms.push(i); });
  const water = groups.filter((x) => WATERS.includes(x.res)), ions = groups.filter((x) => x.atoms.length === 1 && !WATERS.includes(x.res));
  const seq = chains.map((c, ci) => ({ chain: c, ci, residues: groups.filter((x) => x.ci === ci && !WATERS.includes(x.res)) }));
  const byG = new Map(groups.map((x) => [x.g, x]));
  const out = { chains, groups, byG, water, ions, seq, atomsOf: (list) => list.flatMap((x) => x.atoms) };
  infoCache.set(r, out);
  return out;
}

/** Each atom's color (hex) by its chain ("chain"), its residue class ("residue"), its residue's secondary structure
 * ("ss"), its residue's place from the N to the C terminus of its chain ("position"), its B-factor ("bfactor") or its
 * chain's own color ("custom"); null for an atom the scheme does not color (it keeps its element color). */
let colorCache = { r: null, how: "", key: "", hex: null };
let Hs = null;                    // the shell's helpers, once the panel or the cartoon ran
const viewDoc = () => (Hs ? Hs.viewDoc() : null);
const seqStops = () => Array.from({ length: 9 }, (_, k) => M().cssVar(`--seq-${k}`));
/** The hex color at t (0 to 1) along the stops. */
export function ramp(stops, t) {
  const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0)) * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(x)), f = x - k;
  const rgb = (h) => [1, 3, 5].map((o) => parseInt(String(h).trim().slice(o, o + 2), 16) || 0);
  const a = rgb(stops[k]), b = rgb(stops[k + 1]);
  return "#" + a.map((v, i) => Math.round(v + (b[i] - v) * f).toString(16).padStart(2, "0")).join("");
}
/** The B-factor range the colors span: pLDDT (an AlphaFold model) 0 to 100, else the file's lowest to highest. */
export function bRange(r) {
  if (!hasB(r)) return null;
  if (r.b_name === "pLDDT") return { lo: 0, hi: 100, name: "pLDDT" };
  let lo = Infinity, hi = -Infinity;
  r.b.forEach((v, i) => { if (r.of[i] >= 0 && Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } });
  return Number.isFinite(lo) ? { lo, hi: hi > lo ? hi : lo + 1, name: "B-factor" } : null;
}
export function bioColors(r, how) {
  const cv = (k) => M().cssVar(k), d = viewDoc(), sec = d && d.bioSecondary && d.bioSecondary.r === r ? d.bioSecondary : null;
  const tokens = how === "chain" ? Array.from({ length: CHAIN_COLORS }, (_, k) => cv(`--bio-chain-${k + 1}`))
    : how === "residue" ? CLASSES.map(([c]) => cv(`--bio-residue-${c}`))
      : how === "ss" ? SS_NAMES.map(([s]) => cv(SS_TOKENS[s])) : how === "custom" ? Array.from({ length: CHAIN_COLORS }, (_, k) => cv(`--bio-chain-${k + 1}`)) : seqStops();
  if ((how === "ss" || how === "position") && !sec) return null;
  if (how === "bfactor" && !hasB(r)) return null;
  const own = how === "custom" && d && d.bioChains ? d.bioChains.colors : null;
  const key = [tokens.join("|"), how === "ss" || how === "position" ? sec && sec.states.size : "", own ? JSON.stringify(own) : ""].join("/");
  if (colorCache.r !== r || colorCache.how !== how || colorCache.key !== key || colorCache.sec !== sec) {
    const I = info(r), byClass = Object.fromEntries(CLASSES.map(([c], k) => [c, tokens[k]]));
    let per;
    if (how === "bfactor") {
      const R = bRange(r);
      colorCache = { r, how, key, sec, hex: r.of.map((k, i) => (k >= 0 && Number.isFinite(r.b[i]) ? ramp(tokens, (r.b[i] - R.lo) / (R.hi - R.lo)) : null)) };
      return colorCache.hex;
    }
    if (how === "ss") {
      const by = Object.fromEntries(SS_NAMES.map(([s], k) => [s, tokens[k]]));
      per = I.groups.map((x) => (sec.states.has(x.g) ? by[sec.states.get(x.g)] : null));
    } else if (how === "position") {
      const place = new Map();
      for (const c of sec.report.chains) c.residues.forEach((g, k) => place.set(g, c.residues.length > 1 ? k / (c.residues.length - 1) : 0));
      per = I.groups.map((x) => (place.has(x.g) ? ramp(tokens, place.get(x.g)) : null));
    } else if (how === "custom") {
      per = I.groups.map((x) => (own && own[x.chain]) || tokens[x.ci % CHAIN_COLORS]);
    } else per = I.groups.map((x) => (how === "chain" ? tokens[x.ci % CHAIN_COLORS] : byClass[x.cls]));
    colorCache = { r, how, key, sec, hex: r.of.map((k) => (k >= 0 ? per[k] : null)) };
  }
  return colorCache.hex;
}

/* ---------------------------------------------------------------- the panel */
let live = null;                  // the panel on screen: {el, H, d, r, anchor}
document.addEventListener("mace-selection", () => { if (live && live.el.isConnected) markSelection(); });
// an edit's answer (new names), Undo, a new document drawn: the panel follows what is drawn
document.addEventListener("mace-scene", () => { if (live && live.el.isConnected && M().docResidues() !== live.r) fill(live.el, live.H); });
docprefs.onChange((kind, doc) => { if (kind === "display" && live && live.el.isConnected && doc === live.d) { markColor(); markCartoon(); } });
// the cartoon follows the selection: the selected residues are drawn as ball and stick inside it
document.addEventListener("mace-selection", () => {
  const d = viewDoc(), r = M() && M().docResidues ? M().docResidues() : null;
  if (Hs && d && r && cartoonOn(d) && d.bioSecondary && d.bioSecondary.r === r && d.bioSecondary.states && hideForCartoon(Hs, d, r)) redraw(Hs);
});

const docOf = (H) => H.viewDoc();
const colorNow = (d) => DS.value(d, "atomColor");

/** Fill `el` (the Inspector section's body) for the active document. */
export async function fill(el, H) {
  await css;
  Hs = H;
  watchSettings(H);
  const d = docOf(H), r = M().docResidues();
  if (!d || !r) { el.innerHTML = `<p class="insp-hint">This document has no chain and residue names.</p>`; return; }
  M().bioColors = bioColors;
  const I = info(r);
  live = { el, H, d, r, anchor: null };
  d.bioHide = d.bioHide || { water: false, ions: false };
  hideAtoms(d, r);
  const seg = COLOR.map(([v, t]) => `<button type="button" role="radio" data-color="${v}" aria-checked="false">${t}</button>`).join("");
  const why2 = (v) => (v === "bfactor" && !hasB(r) ? NEEDS_B : "");
  const seg2 = COLOR2.map(([v, t]) => `<button type="button" role="radio" data-color="${v}" aria-checked="false"${why2(v) ? ` disabled title="${esc(why2(v))}"` : ""}>${t}</button>`).join("");
  const show = (k, label, n) => `<div class="ins-row"><span class="bio-lbl">${label} <span class="bio-n-count">(${fmtN(n)} ${n === 1 ? "atom" : "atoms"})</span></span>
    <span class="su-switch"><input type="checkbox" role="switch" data-show="${k}" aria-checked="false" aria-label="Show ${label.toLowerCase()}"${n ? "" : " disabled"}>` +
    `<span aria-hidden="true"></span></span></div>`;
  el.innerHTML = `<div class="bio">
    <div class="bio-sub">Color</div>
    <div class="bio-colors" role="radiogroup" aria-label="Atom colors"><span class="segment">${seg}</span><span class="segment">${seg2}</span></div>
    <ul class="bio-legend" aria-label="Color legend"></ul>
    <div class="bio-sub">Show</div>
    ${show("water", "Water", I.atomsOf(I.water).length)}${show("ions", "Ions", I.atomsOf(I.ions).length)}
    <p class="insp-hint bio-count" aria-live="polite"></p>
    ${cartoonHtml(d, I)}
    <div class="bio-sub">Sequence</div>
    ${I.seq.map(strip).join("")}
    <p class="insp-hint">Click a residue to select its atoms; Shift-click extends from the last one.</p></div>`;
  wire(el, H);
  markColor();
  markShow();
  markSelection();
  markCartoon();
  if (["chain", "residue", "custom", "bfactor"].includes(colorNow(d))) redraw(H);      // the colors arrived with this module
}

/** One chain's strip: residues in blocks of ten, each block numbered by its first residue. */
function strip(c) {
  const blocks = [];
  for (let k = 0; k < c.residues.length; k += 10) blocks.push(c.residues.slice(k, k + 10));
  const res = (x) => `<span class="bio-res" role="option" aria-selected="false" data-g="${esc(x.g)}" title="${esc(`${x.res} ${x.seq} (chain ${x.chain})`)}">${x.one}</span>`;
  return `<div class="bio-chain" data-chain="${esc(c.chain)}"><div class="bio-chain-head">Chain ${esc(c.chain || "(none)")} · ${fmtN(c.residues.length)} residues</div>
    <div class="bio-strip" role="listbox" aria-multiselectable="true" tabindex="0" aria-label="Chain ${esc(c.chain)} sequence">` +
    blocks.map((b) => `<span class="bio-blk"><span class="bio-num" aria-hidden="true">${esc(b[0].seq)}</span><span class="bio-res-row">${b.map(res).join("")}</span></span>`).join("") +
    `</div></div>`;
}

function wire(el, H) {
  el.addEventListener("click", (e) => {
    const b = e.target.closest("[data-color]");
    if (b) return setColor(b.dataset.color);
    if (cartoonClick(H, e)) return;
    const x = e.target.closest(".bio-res");
    if (x) pick(H, x, e.shiftKey);
  });
  el.addEventListener("input", (e) => cartoonInput(H, e, false));
  el.addEventListener("change", (e) => {
    if (cartoonInput(H, e, true)) return;
    const t = e.target.closest("[data-show]");
    if (!t || !live) return;
    live.d.bioHide[t.dataset.show] = !t.checked;
    hideAtoms(live.d, live.r);
    markShow();
    redraw(H);
  });
  el.addEventListener("keydown", (e) => {
    const s = e.target.closest(".bio-strip");
    if (!s) return;
    const all = [...s.querySelectorAll(".bio-res")], cur = s.querySelector(".bio-res.focus"), k = cur ? all.indexOf(cur) : -1;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const n = all[Math.max(0, Math.min(all.length - 1, k + (e.key === "ArrowRight" ? 1 : -1)))];
      if (cur) cur.classList.remove("focus");
      if (n) { n.classList.add("focus"); n.scrollIntoView({ block: "nearest", inline: "nearest" }); }
    } else if ((e.key === "Enter" || e.key === " ") && cur) { e.preventDefault(); pick(H, cur, e.shiftKey); }
  });
}

function setColor(v) {
  const d = live && live.d;
  if (!d) return;
  // as the Inspector's Atom colors: a value of the Style group, so the Style becomes Custom
  DS.set(d, DS.value(d, "stylePreset") !== "custom" ? { atomColor: v, stylePreset: "custom" } : { atomColor: v });
}

/** The atoms the Show switches hide, for these names (shell.js draws without them). */
function hideAtoms(d, r) {
  const I = info(r), out = new Set();
  if (d.bioHide.water) I.atomsOf(I.water).forEach((i) => out.add(i));
  if (d.bioHide.ions) I.atomsOf(I.ions).forEach((i) => out.add(i));
  // 1.1.7: the chains the Chains switches hide, every atom of each
  const off = d.bioChains && d.bioChains.off;
  if (off && off.size) I.groups.forEach((x) => { if (off.has(x.chain)) x.atoms.forEach((i) => out.add(i)); });
  d.bioHidden = out;
  d.bioHiddenFor = r;
}

function redraw(H) {
  const { E } = H.editor();
  if (E && E.api && E.api.redraw) E.api.redraw();
}

function pick(H, x, extend) {
  const { ed, E } = H.editor();
  if (!ed || !E || !live) return;
  const I = info(live.r), g = I.byG.get(x.dataset.g);
  if (!g) return;
  let list = [g];
  const a = live.anchor && I.byG.get(live.anchor);
  if (extend && a && a.ci === g.ci) {
    const chain = I.seq[g.ci].residues, i0 = chain.indexOf(a), i1 = chain.indexOf(g);
    if (i0 >= 0 && i1 >= 0) list = chain.slice(Math.min(i0, i1), Math.max(i0, i1) + 1);
  }
  if (!extend) live.anchor = g.g;
  E.api.select(ed, I.atomsOf(list), extend ? "add" : "replace");
}

function markColor() {
  const el = live.el, how = colorNow(live.d), I = info(live.r);
  el.querySelectorAll("[data-color]").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.color === how)));
  const leg = el.querySelector(".bio-legend");
  const item = (cls, n, text) => `<li><span class="bio-sw ${cls}" data-c="${n}" aria-hidden="true"></span>${esc(text)}</li>`;
  if (how === "chain") leg.innerHTML = I.chains.map((c, k) => item("chain", (k % CHAIN_COLORS) + 1, `Chain ${c || "(none)"}`)).join("");
  else if (how === "residue") leg.innerHTML = CLASSES.map(([c, t]) => item("res", c, t)).join("");
  else if (how === "ss") leg.innerHTML = SS_NAMES.map(([s, t]) => item("ss", s, t)).join("");
  else if (how === "custom") leg.innerHTML = I.chains.map((c) => `<li><span class="bio-sw" style="background:${esc(chainColor(live.d, I, c))}" aria-hidden="true"></span>${esc(`Chain ${c || "(none)"}`)}</li>`).join("");
  else if (how === "position" || how === "bfactor") {
    const R = how === "bfactor" ? bRange(live.r) : null, f = (x) => Number(x).toLocaleString("en-US", { maximumFractionDigits: 1 });
    leg.innerHTML = `<li class="bio-ramp"><span>${how === "position" ? "N terminus" : `${esc(R ? R.name : "B-factor")} ${R ? f(R.lo) : ""}`}</span>` +
      `<i class="seq-bar" style="background:linear-gradient(90deg, ${seqStops().join(", ")})"></i><span>${how === "position" ? "C terminus" : R ? f(R.hi) : ""}</span></li>`;
  }
  else leg.innerHTML = `<li class="insp-hint">${how === "spin" ? "Spin moments" : "Element colors"} (Rendering › Atom colors)</li>`;
}

/** A switch (a checkbox with role="switch") shows `on`: its box, its aria-checked (kept with the box on every
 * change, U-214) and its Yes / No. */
function switchState(t, on) {
  t.checked = on;
  t.setAttribute("aria-checked", String(on));
  t.nextElementSibling.textContent = on ? "Yes" : "No";
}

function markShow() {
  const el = live.el, d = live.d, n = live.r.of.length, hid = d.bioHidden.size;
  el.querySelectorAll("[data-show]").forEach((t) => {
    switchState(t, !d.bioHide[t.dataset.show]);
  });
  const parts = [d.bioHide.water && info(live.r).water.length ? "water" : "", d.bioHide.ions && info(live.r).ions.length ? "ions" : "",
    d.bioChains && d.bioChains.off.size ? (d.bioChains.off.size === 1 ? "1 chain" : `${d.bioChains.off.size} chains`) : ""].filter(Boolean);
  const cart = cartoonOn(d) && d.cartoonHiddenFor === live.r && d.cartoonHidden ? d.cartoonHidden : null;
  if (cart) {
    // the cartoon stands for its residues: what is left is drawn as ball and stick
    let k = 0;
    for (let i = 0; i < n; i++) if (!d.bioHidden.has(i) && !cart.has(i)) k++;
    el.querySelector(".bio-count").textContent = `Cartoon, with ${fmtN(k)} of ${fmtN(n)} atoms as ball and stick` +
      (hid ? `: ${parts.join(" and ")} hidden` : "");
  } else el.querySelector(".bio-count").textContent = hid ? `${fmtN(n - hid)} of ${fmtN(n)} atoms drawn: ${fmtN(hid)} ${parts.join(" and ")} hidden`
    : `${fmtN(n)} atoms drawn`;
}

function markSelection() {
  const { ed } = live.H.editor(), sel = ed && ed.selection;
  const I = info(live.r);
  live.el.querySelectorAll(".bio-res").forEach((x) => {
    const g = I.byG.get(x.dataset.g);
    x.setAttribute("aria-selected", String(!!(sel && sel.size && g && g.atoms.some((i) => sel.has(i)))));
  });
}

/* ---------------------------------------------------------------- the cartoon (1.1.7, viewport/cartoon.js) */
const LOOK = DS.CARTOON_KEYS;
const SHAPES = [["ribbon", "Ribbon"], ["tube", "Tube"], ["trace", "Trace"]];
const QUALITIES = [["low", "Low"], ["medium", "Medium"], ["high", "High"]];
const NUMS = { "cartoon.width": [0.2, 4, 0.1], "cartoon.coilRadius": [0.05, 2, 0.05] };
export const cartoonOn = (d) => !!(d && d.kind === "structure" && DS.value(d, "atomDraw") === "cartoon");
const lookOf = (d) => Object.fromEntries(LOOK.map((k) => [k.split(".")[1], DS.value(d, k)]));
const chainsOff = (d) => (d && d.bioChains ? d.bioChains.off : null);
function chainColor(d, I, c) {
  const own = d && d.bioChains && d.bioChains.colors[c];
  return own || M().cssVar(`--bio-chain-${(I.chains.indexOf(c) % CHAIN_COLORS) + 1}`);
}
// a color input takes #rrggbb only: an rgb() token value is converted, anything else is the first chain color
const toHex = (c) => {
  const s = String(c).trim(), m = s.match(/^rgba?\((\d+),\s*(\d+),\s*(\d+)/);
  if (/^#[0-9a-f]{6}$/i.test(s)) return s;
  return m ? "#" + m.slice(1, 4).map((x) => Number(x).toString(16).padStart(2, "0")).join("") : M().cssVar("--bio-chain-1");
};

const lookDot = (d, k) => (DS.isOverride(d, k)
  ? `<button type="button" class="ovr-dot" data-unset-cartoon="${k}" title="Changed for this document. Click to use the default." aria-label="Use the default for this value"></button>` : "");
function cartoonHtml(d, I) {
  const lab = (k, text) => `<span class="bio-lbl" data-lab="${k}" data-text="${esc(text)}">${esc(text)}${lookDot(d, k)}</span>`;
  const segm = (k, list, aria) => `<span class="segment" role="radiogroup" aria-label="${aria}">${list.map(([v, t]) =>
    `<button type="button" role="radio" data-ck="${k}" data-v="${v}" aria-checked="${DS.value(d, k) === v}">${t}</button>`).join("")}</span>`;
  const num = (k, text) => { const [lo, hi, st] = NUMS[k];
    return `<div class="ins-row">${lab(k, text)}<span class="bio-num"><input type="number" class="field" data-ck="${k}" min="${lo}" max="${hi}" step="${st}" value="${DS.value(d, k)}" aria-label="${esc(text)}"> Å</span></div>`; };
  const sw = (key, label, on, attr) => `<span class="su-switch"><input type="checkbox" role="switch" ${attr} aria-checked="${Boolean(on)}" aria-label="${esc(label)}"${on ? " checked" : ""}><span aria-hidden="true">${on ? "Yes" : "No"}</span></span>`;
  const op = Number(DS.value(d, "cartoon.opacity"));
  const chains = I.chains.map((c) => {
    const n = I.seq[I.chains.indexOf(c)].residues.length, off = chainsOff(d) && chainsOff(d).has(c);
    return `<div class="ins-row bio-chain-row" data-chain-row="${esc(c)}"><span class="bio-lbl">Chain ${esc(c || "(none)")} <span class="bio-n-count">(${fmtN(n)} residues)</span></span>
      <span class="bio-chain-ctl"><input type="color" class="bio-chain-color" data-chain-color="${esc(c)}" value="${toHex(chainColor(d, I, c))}" aria-label="Chain ${esc(c)} color" title="Chain ${esc(c)}'s color for Custom chain colors">` +
      `${sw("", `Show chain ${c}`, !off, `data-chain-show="${esc(c)}"`)}</span></div>`;
  }).join("");
  return `<div class="bio-sub">Cartoon</div>
    <div class="ins-row"><span class="bio-lbl">Draw as a Cartoon</span>${sw("", "Draw as a cartoon", cartoonOn(d), "data-cartoon")}</div>
    <div class="bio-cartoon">
      <div class="ins-row">${lab("cartoon.shape", "Shape")}${segm("cartoon.shape", SHAPES, "Cartoon shape")}</div>
      ${num("cartoon.width", "Helix width")}${num("cartoon.coilRadius", "Coil radius")}
      <div class="ins-row">${lab("cartoon.arrows", "Strand arrows")}${sw("", "Strand arrows", DS.value(d, "cartoon.arrows") !== false, 'data-ck="cartoon.arrows"')}</div>
      <div class="ins-row">${lab("cartoon.opacity", "Opacity")}<span class="dp-slide"><input type="range" data-ck="cartoon.opacity" min="0.1" max="1" step="0.05" value="${op}" aria-label="Cartoon opacity"><output>${Math.round(op * 100)}%</output></span></div>
      <div class="ins-row">${lab("cartoon.quality", "Smoothness")}${segm("cartoon.quality", QUALITIES, "Cartoon smoothness")}</div>
      <p class="insp-hint bio-cartoon-note" aria-live="polite"></p>
      <div class="ins-row end"><button type="button" class="tb-btn-text sm" data-reset-cartoon>Reset</button>
        <button type="button" class="tb-btn-text sm" data-save-cartoon>Save as Default</button></div>
    </div>
    <div class="bio-sub">Chains</div>
    ${chains}`;
}

/** The Cartoon section's state: the switch, which rows apply, and what was drawn. */
function markCartoon() {
  if (!live || !live.el.isConnected) return;
  const el = live.el, d = live.d, on = cartoonOn(d), box = el.querySelector(".bio-cartoon");
  if (!box) return;
  const t = el.querySelector("[data-cartoon]");
  switchState(t, on);
  box.hidden = !on;
  const shape = DS.value(d, "cartoon.shape");
  el.querySelectorAll("[data-ck]").forEach((x) => {
    const k = x.dataset.ck, v = DS.value(d, k);
    if (x.dataset.v !== undefined) x.setAttribute("aria-checked", String(x.dataset.v === v));
    else if (x.type === "checkbox") switchState(x, v !== false);
    else if (document.activeElement !== x) x.value = v;
    if (x.type === "range") x.nextElementSibling.textContent = `${Math.round(Number(v) * 100)}%`;
  });
  el.querySelectorAll("[data-lab]").forEach((x) => { x.innerHTML = esc(x.dataset.text) + lookDot(d, x.dataset.lab); });
  // the helix width is the Ribbon's; Tube and Trace are one radius
  const wRow = el.querySelector('[data-ck="cartoon.width"]');
  if (wRow) wRow.disabled = shape !== "ribbon";
  el.querySelectorAll("[data-chain-color]").forEach((x) => { x.hidden = colorNow(d) !== "custom"; });
  const inf = d.cartoonInfo, s = Hs && Hs.structureOf(d), notes = [];
  if (inf && inf.error) notes.push(inf.error);
  else if (on && !inf) notes.push("Assigning the secondary structure…");
  else if (inf) {
    notes.push(`${fmtN(inf.residues)} residues drawn (secondary structure from the backbone's hydrogen bonds)`);
    if (inf.simplified) notes.push(inf.simplified);
  }
  if (on && s && s.pbc && s.pbc.some(Boolean)) notes.push("A crystal's protein is drawn once, for the home cell");
  el.querySelector(".bio-cartoon-note").textContent = notes.join(". ") + (notes.length ? "." : "");
}

function setLook(d, k, v) { DS.set(d, k, v); }
function cartoonClick(H, e) {
  const d = live && live.d;
  if (!d) return false;
  const seg = e.target.closest("[data-ck][data-v]");
  if (seg) { setLook(d, seg.dataset.ck, seg.dataset.v); return true; }
  const un = e.target.closest("[data-unset-cartoon]");
  if (un) { DS.reset(d, [un.dataset.unsetCartoon]); fill(live.el, H); return true; }
  if (e.target.closest("[data-reset-cartoon]")) { DS.reset(d, "cartoon"); fill(live.el, H); return true; }
  if (e.target.closest("[data-save-cartoon]")) { DS.saveAsDefault(d, "cartoon"); H.toast("Saved as the default cartoon", "success"); fill(live.el, H); return true; }
  return false;
}
function cartoonInput(H, e, done) {
  const d = live && live.d, x = e.target;
  if (!d) return false;
  if (x.matches("[data-cartoon]")) {
    if (!done) return true;
    const want = x.checked ? "cartoon" : "default";
    DS.set(d, { stylePreset: want, ...DS.STYLE_PRESETS[want] });
    return true;
  }
  if (x.matches("[data-chain-show]")) {
    if (!done) return true;
    const st = chainState(d);
    if (x.checked) st.off.delete(x.dataset.chainShow); else st.off.add(x.dataset.chainShow);
    switchState(x, x.checked);
    hideAtoms(d, live.r);
    markShow();
    redraw(H);
    return true;
  }
  if (x.matches("[data-chain-color]")) {
    chainState(d).colors[x.dataset.chainColor] = x.value;
    if (done) { markColor(); redraw(H); }
    return true;
  }
  if (!x.matches("[data-ck]") || x.dataset.v !== undefined) return false;
  const k = x.dataset.ck;
  if (x.type === "range") { x.nextElementSibling.textContent = `${Math.round(Number(x.value) * 100)}%`; if (!done) return true; }
  else if (!done) return true;
  if (x.type === "checkbox") setLook(d, k, x.checked);
  else {
    const [lo, hi] = NUMS[k] || [0.1, 1], v = Number(x.value);
    if (!Number.isFinite(v) || v < lo || v > hi) { x.value = DS.value(d, k); return true; }
    setLook(d, k, v);
  }
  return true;
}
const chainState = (d) => (d.bioChains = d.bioChains || { off: new Set(), colors: {} });

/** The atoms the cartoon stands for (its residues' atoms) are left out of the drawing, but for the selected
 * residues'; true when that set changed (the view draws again). */
function hideForCartoon(H, d, r) {
  const sec = d.bioSecondary, I = info(r), { ed } = H.editor(), sel = ed && ed.selection;
  const keep = new Set();
  if (sel && sel.size) for (const i of sel) { const k = r.of[i]; if (k >= 0) I.groups[k].atoms.forEach((j) => keep.add(j)); }
  const out = new Set();
  for (const g of sec.states.keys()) { const x = I.byG.get(g); if (x) x.atoms.forEach((i) => { if (!keep.has(i)) out.add(i); }); }
  const was = d.cartoonHiddenFor === r ? d.cartoonHidden : null;
  const same = was && was.size === out.size && [...out].every((i) => was.has(i));
  d.cartoonHidden = out;
  d.cartoonHiddenFor = r;
  return !same;
}

/** The secondary structure of the document's names: the bio.secondary kind (the CLI's and MCP's computation) through
 * builder/run, once per set of names (an edit makes new ones), kept on the document. */
const asking = new WeakMap();
function secondaryFor(H, d, r) {
  if (d.bioSecondary && d.bioSecondary.r === r) return Promise.resolve(d.bioSecondary);
  if (asking.has(r)) return asking.get(r);
  const p = (async () => {
    const source = await H.shell().sourceOf(d);
    const res = await H.api("builder/run/bio.secondary", { body: { source, params: {} } });
    const rep = res && res.report;
    if (!rep || !Array.isArray(rep.chains)) throw new Error((res && res.summary) || "no secondary structure");
    const states = new Map();
    rep.chains.forEach((c) => c.residues.forEach((g, k) => states.set(g, c.ss[k])));
    return { r, report: rep, states, error: "" };
  })().catch((e) => ({ r, report: null, states: null, error: `Secondary structure: ${(e && e.message) || e}` }))
    .then((x) => { d.bioSecondary = x; asking.delete(r); return x; });
  asking.set(r, p);
  return p;
}

let layer = null, layerLoad = null;
function layerOf(H) {
  if (!layerLoad) layerLoad = import("../viewport/cartoon.js").then((m) => (layer = m.createCartoon({ viewer: () => H.M().state.viewers["viewer-main"] })));
  return layerLoad;
}

let watching = false;
function watchSettings(H) {
  if (watching) return;
  watching = true;
  // Settings › Viewport's cartoon defaults: the documents without their own value follow at once
  try { H.settings.onChange((k) => { if (String(k).startsWith("cartoon.") && cartoonOn(viewDoc())) cartoon(H); }); } catch (e) { /* no live settings */ }
}

/** After each structure draw (shell.js on "mace-scene"): the document's cartoon, or none. */
export async function cartoon(H) {
  Hs = H;
  watchSettings(H);
  M().bioColors = bioColors;
  M().cartoonModel = cartoonModel;
  const C = await layerOf(H);
  const d = H.viewDoc(), r = M().docResidues();
  if (!d || !r || !cartoonOn(d)) {
    C.clear(true);
    if (d) d.cartoonInfo = null;
    return null;
  }
  const sec = await secondaryFor(H, d, r);
  if (H.viewDoc() !== d || M().docResidues() !== r) return null;       // another document or names since
  if (!sec.states) { d.cartoonInfo = { error: sec.error }; markCartoon(); return null; }
  if (hideForCartoon(H, d, r)) { redraw(H); return null; }              // the view draws again without them, then this
  const how = colorNow(d), hex = bioColors(r, ["chain", "residue", "ss", "position", "bfactor", "custom"].includes(how) ? how : "ss")
    || bioColors(r, "ss"), coil = M().cssVar("--bio-ss-coil");
  const inf = C.draw({ s: H.structureOf(d), residues: r, states: sec.report, look: lookOf(d), chainsOff: chainsOff(d),
    colorOf: (a) => (hex && hex[a.properties.base]) || coil });
  d.cartoonInfo = inf;
  markCartoon();
  if (live && live.el.isConnected && live.d === d) markShow();
  return inf;
}
/** The cartoon model on screen (the e2e tests read its atoms), or null. */
export const cartoonModel = () => (layer ? layer.model() : null);
