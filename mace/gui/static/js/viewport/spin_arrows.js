/* Spin arrows on the 3D view (MAG-SPEC §4.5, §4.8): the spins a document carries, from /api/moments (a magnetic
 * CIF's moments, a CRYSTAL deck's or a pw.x input's starting pattern, a finished run's moments), turned into the spec
 * the scene's spin layer draws (scene.js setSpins) with the legend's words. Loaded with the scene, not with the
 * page. Nothing here is part of the document: its structure, History and saved files are never touched.
 *
 * One answer per file (its path, size and time), fetched once; the Display panel's "Spin arrows" switch is per
 * document (on by default). The arrows of a file's own spins are drawn while the structure on screen still has the
 * file's atoms: an edit that rebuilt them (anything but moving atoms or a symmetry setting) puts the legend's line
 * EDITED in their place. */
import { patternFor } from "./spin_pattern.js";

export const NO_SPINS ="No spins to show: set Magnetic order, or open a magnetic structure or a spin-polarized run.";
export const EDITED = "The structure was edited: the file's spins no longer apply.";
export const SIGN_ONLY = "Arrows show the sign only: MACE sets no spin direction.";
export const SIGN_SIZE = "Arrows show sign and size, not direction.";
// History rows of edits that keep every atom where the file put it, by index
const KEEPS_ATOMS = /^(Move \d|Set Coordinates|Symmetry Tolerance|Symmetry Mode)/;
// the magnetic threshold (μB) of the stored state (mace.phonopy_bridge.parent.MAGNETIC_SPIN_THRESHOLD)
const THRESHOLD = 0.1;
// the precision the Properties tab gives a moment (mace/properties/defs/magnetic_order.py: precision=3)
const PRECISION = 3;

const answers = new Map();
const off = new WeakSet();

const shellDoc = (ed) => (ed && ed.doc) || null;
const keyOf = (ed) => `${ed.path}|${JSON.stringify((ed.structure && ed.structure.file) || null)}`;
/** A number as the Properties tab writes it: PRECISION significant digits, no trailing zeros. */
export const fmt = (x) => String(+Number(x).toPrecision(PRECISION));

/** /api/moments for an editor document: the answer, or {state: "loading"} while it is on its way (onReady is called
 * once it arrives). A document without a file has none. */
export function momentsOf(M, ed, onReady) {
  if (!ed || !ed.path || !M || !M.api) return { state: "none" };
  const key = keyOf(ed);
  const got = answers.get(key);
  if (got && got.state !== "loading") return got;
  if (!got) {
    answers.set(key, { state: "loading" });
    M.api("moments?" + (M.q ? M.q({ path: ed.path }) : new URLSearchParams({ path: ed.path }))).then((r) => r, () => ({ state: "none" })).then((r) => {
      answers.set(key, r && r.state ? r : { state: "none" });
      document.dispatchEvent(new CustomEvent("mace-spin-arrows", { detail: { path: ed.path } }));
      if (onReady) onReady();
    });
  }
  return { state: "loading" };
}

/** The Display panel's switch: on unless the user turned it off for this document. */
export const arrowsOn = (ed) => !off.has(shellDoc(ed) || ed);
export function setArrowsOn(ed, on) {
  const k = shellDoc(ed) || ed;
  if (on) off.delete(k); else off.add(k);
}

/** Why the switch is grayed ("" when it is not): no spins to show and no magnetic order set in the Setup pane. */
export function switchReason(M, ed) {
  if (patternFor(ed)) return "";
  const a = momentsOf(M, ed);
  return a.state === "ok" || a.state === "unmapped" || a.state === "loading" ? "" : NO_SPINS;
}

/** Whether the structure on screen still has the file's atoms: every History row up to the present one keeps them. */
function edited(ed) {
  const rows = ed.rows || [], pos = ed.pos || 0;
  for (let k = 1; k <= pos && k < rows.length; k++) if (!KEEPS_ATOMS.test(String(rows[k].label || ""))) return true;
  return false;
}

/** The spec of a document's own spins for scene.setSpins: undefined while the answer loads, null for nothing to draw
 * (no spins, or the switch off), else {from: "file", arrows, ghost: null, legend}. */
export function specFor(M, ed, onReady) {
  if (!arrowsOn(ed)) return null;
  const a = momentsOf(M, ed, onReady);
  if (a.state === "loading") return undefined;
  if (a.state === "unmapped") return { from: "file", arrows: [], ghost: null, legend: { title: "", lines: [a.note] } };
  if (a.state !== "ok") return null;
  if (edited(ed)) return { from: "file", arrows: [], ghost: null, legend: { title: "", lines: [EDITED] } };
  const s = ed.structure, syms = (s && s.symbols) || [];
  // the answer is for the file's atoms: the same atoms, in the same order, or nothing is drawn
  if (syms.length !== a.values.length || syms.some((x, k) => String(x).toLowerCase() !== String(a.symbols[k]).toLowerCase())) return null;
  const mub = a.unit === "μB", vals = a.values.map(Number);
  const cut = a.kind === "computed" ? THRESHOLD : 0;
  const big = Math.max(0, ...vals.map(Math.abs));
  const arrows = [];
  const changed = new Set(a.changed || []);
  vals.forEach((m, i) => {
    if (!m || Math.abs(m) < cut) return;
    arrows.push({ atom: i, sign: Math.sign(m), size: mub && big ? Math.abs(m) / big : null, mark: changed.has(i + 1) ? "changed" : "" });
  });
  const lines = [];
  if (a.kind === "computed") lines.push(`Computed moments (μB), largest ${fmt(big)}. ${SIGN_SIZE}`);
  else if (mub) lines.push(`${a.source || "This file"} · starting moments (μB), largest ${fmt(big)}. ${SIGN_SIZE}`);
  else lines.push(`${a.source || "This file"} · starting pattern. ${SIGN_ONLY}`);
  if (changed.size) lines.push(`Changed from the starting pattern: ${[...changed].sort((x, y) => x - y).map((n) => `${syms[n - 1] || ""}${n}`).join(", ")}.`);
  return { from: "file", arrows, ghost: null, legend: { title: "↑ up   ↓ down", lines } };
}
