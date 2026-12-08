/* The Setup pane's magnetic order on the 3D view (MAG-SPEC §4.5, round 235 part 1): the pattern the pane sets now
 * (setup/magnetic.js currentPattern, announced by the window event "mace-magnetic-pattern") turned into the spec the
 * scene's spin layer draws (scene.js setSpins). Loaded with the scene, not with the page.
 *
 * While an order is set the pattern replaces a file's own arrows; it goes when the order is Not set or Nonmagnetic,
 * when the pane closes, and for another document (the pattern names the document it was made for). The arrows sit on
 * the document's atoms when the ordering's magnetic cell repeats onto the opened cell (every atom of the opened cell
 * is an atom of the magnetic cell plus one of its lattice vectors, and the opened cell is a supercell of it); else the
 * opened structure is dimmed and the magnetic cell is drawn as ghost atoms with its edges, the arrows on the ghosts.
 * Nothing here is part of the document. */
import * as G from "../geom/core.js";
import { SIGN_ONLY } from "./spin_arrows.js";

// how far an atom may be from its place in the magnetic cell (Å): the server writes the opened cell's own positions
const TOL = 0.01;
// above this many atom pairs the arrows are drawn on the ghosts (no search on the opened cell)
const MAX_PAIRS = 4e6;

let current = null;
window.addEventListener("mace-magnetic-pattern", (e) => { current = (e && e.detail) || null; });

/** The pattern the Setup pane sets for this document, or null (none set, or set for another document). */
export function patternFor(ed) {
  if (!current || !ed) return null;
  if (current.path && ed.path && current.path !== ed.path) return null;
  return current;
}

const zOf = (z) => (Number(z) % 100) || Number(z);

/** [[atom index, sign]] of the document's magnetic atoms when the magnetic cell repeats onto the opened cell, else
 * null. `p`: {numbers, cart, cell (rows; null on an axis without a period), arrows: [[index, sign]]}. */
export function onAtoms(p, s) {
  const syms = (s && s.symbols) || [];
  const n = syms.length;
  if (!n || !p || !Array.isArray(p.cart) || !Array.isArray(p.cell) || !p.cart.length) return null;
  const cart = s.cart || (s.frac && s.cell ? s.frac.map((f) => G.cartOf(s.cell, f)) : null);
  if (!cart || n * p.cart.length > MAX_PAIRS) return null;
  // the magnetic cell's axes: its vectors; an axis without a period has a unit vector and takes no repeat
  const unit = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const per = [0, 1, 2].map((k) => Array.isArray(p.cell[k]) && G.norm3(p.cell[k]) > 1e-6);
  const B = [0, 1, 2].map((k) => (per[k] ? p.cell[k] : unit[k]));
  if (!G.inv3(B)) return null;
  const pbc = s.pbc || [true, true, true];
  // the residual of d after taking out whole vectors of the magnetic cell's periodic axes (Å)
  const rest = (d) => {
    const f = G.fracOf(B, d);
    let r = d;
    for (let k = 0; k < 3; k++) if (per[k]) r = G.sub3(r, G.scale3(B[k], Math.round(f[k])));
    return G.norm3(r);
  };
  // the opened cell is a supercell of the magnetic cell: each of its periodic vectors is a whole sum of B's
  if (s.cell) for (let k = 0; k < 3; k++) if (pbc[k] && rest(s.cell[k]) > TOL) return null;
  const sign = new Map((p.arrows || []).map(([i, v]) => [i, v > 0 ? 1 : -1]));
  const zs = (p.numbers || []).map(zOf), own = (s.numbers || []).map(zOf);
  const out = [];
  for (let i = 0; i < n; i++) {
    let hit = -1;
    for (let j = 0; j < p.cart.length; j++) {
      if (own.length && zs.length && own[i] !== zs[j]) continue;
      if (rest(G.sub3(cart[i], p.cart[j])) <= TOL) { hit = j; break; }
    }
    if (hit < 0) return null;
    if (sign.has(hit)) out.push([i, sign.get(hit)]);
  }
  return out;
}

/** The spin layer's spec of a pattern on the structure `s` drawn now: {from: "pattern", arrows, ghost, legend}, or null
 * for nothing to draw. Custom without the server's answer yet: the signs of the moments the rows hold, by atom
 * number, site label or element (the command line's order of precedence). */
export function patternSpec(p, s) {
  if (!p || !s) return null;
  const legend = { title: "↑ up   ↓ down", lines: [`${p.id || "Custom"} · starting pattern. ${SIGN_ONLY}`] };
  if (Array.isArray(p.cart) && Array.isArray(p.numbers)) {
    const on = onAtoms(p, s);
    if (on) return { from: "pattern", arrows: on.map(([atom, sign]) => ({ atom, sign, size: null, mark: "" })), ghost: null, legend };
    const symbols = p.numbers.map((z) => G.SYMBOLS[zOf(z)] || "X");
    const arrows = (p.arrows || []).filter(([i]) => p.cart[i]).map(([i, v]) => ({ cart: p.cart[i].slice(), el: symbols[i], sign: v > 0 ? 1 : -1, size: null, mark: "" }));
    return { from: "pattern", arrows, ghost: { symbols, cart: p.cart.map((c) => c.slice()), cell: p.cell }, legend };
  }
  if (p.moments && typeof p.moments === "object") {
    const syms = s.symbols || [], labels = s.labels || [];
    const arrows = [];
    syms.forEach((el, i) => {
      const m = [String(i + 1), labels[i], el].map((k) => (k !== undefined && k !== null ? p.moments[k] : undefined)).find((x) => x !== undefined);
      if (typeof m === "number" && m) arrows.push({ atom: i, sign: Math.sign(m), size: null, mark: "" });
    });
    return arrows.length ? { from: "pattern", arrows, ghost: null, legend } : null;
  }
  return null;
}
