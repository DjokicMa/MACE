/* A trajectory's comparison in the page: the frame on the Step slider against its reference frame (the first, the
 * last, or one the user pins), built from the two frames' positions as the page holds them, by the definition of the
 * comparison route (properties/frames/compare): atoms matched by the dump's ids, positions taken as read where the
 * trajectory unwraps them and at the nearest image otherwise, each atom's move in fractions of the cell carried in
 * the shown frame's cell, a molecule with its rigid motion taken out. It is given in the field names of the
 * optimization's comparison, so app.js draws the looks, the arrows, the legend and the stats of a trajectory with the
 * optimization's own code. Loaded with ./trajectory.js. */
let A = null;          // app.js's, through ./trajectory.js: state, setting, ensureStep, drawOpt, autoScale, fmtLen, lenUnit,
// dispSet, cellChangeText, seqStops, fmt, esc, $, onCmp
export function init(app) {
  A = app;
  // arrows held back while a large trajectory played come back when it stops (js/lazy/traj_play.js)
  document.addEventListener("mace-play-stopped", () => { const t = A.state.traj; if (t && t.dump && t.cmpCapped) A.drawOpt(); });
  parts(!!(A.state.traj && A.state.traj.dump));
  return { now, parts, reference, legend, sentences: () => ({ ...SAY }), ref: (t) => ({ at: refIndex(t), mode: refMode(t) }),
    file: fileFrame, energyAt: energyOf, arrows };
}

/* The route's own sentences (mace/gui/properties_routes.py; a test holds them equal) and FREQ's for the arrows. */
const SAY = {
  notUnwrappedDump: "This dump has no image flags: each atom is compared at its nearest image, at most half the cell away, so a larger move cannot be told from a smaller one. A dump with ix iy iz, or with unwrapped coordinates (xu yu zu), removes this limit.",
  notUnwrapped: "This trajectory may hold wrapped positions: each atom is compared at its nearest image, at most half the cell away, so a larger move cannot be told from a smaller one.",
  noIds: "This dump has no id column, so an atom cannot be found again in another frame: a dump with an id column (and dump_modify sort id) can be compared.",
  otherCount: "Frame {k} has {n} atoms and the reference {m}: the comparison needs the same atoms.",
  otherAtoms: "Frame {k} holds other atoms than the reference (frame {r}): the comparison needs the same atoms.",
  arrows: "This structure has too many moving atoms for arrows during the animation: they show when paused",
};
const say = (s, o) => s.replace(/\{(\w)\}/g, (_, k) => Number(o[k]).toLocaleString("en-US"));
// the legend's and the stats' words for a trajectory (the optimization's: initial, final, selected frame)
const WORDS = { final: "last frame", selected: "shown frame", relax: "displacement relative to the cell", still: "Atoms did not move" };
const DEF_TIP = "r(shown frame) − r(reference): each atom's move in fractions of the cell, carried in the shown frame's cell";

/* ---------------------------------------------------------------- the reference frame */
/** The reference: "first" or "last" (the setting Trajectory reference), or "pinned" at the frame t.refPinned. */
function refMode(t) { return t.refMode || (A.setting("trajectory.reference", "first") === "last" ? "last" : "first"); }
function refIndex(t) {
  const n = t.frames.length, m = refMode(t);
  return m === "pinned" ? Math.max(0, Math.min(n - 1, t.refPinned)) : m === "last" ? n - 1 : 0;
}
/** The frame's number in the file, from 1 (a trajectory of kept frames: its place in the file). */
const fileFrame = (t, k) => (t.ondemand ? k : t.index && t.index[k] != null ? t.index[k] : k) + 1;
/** Compare with This Step (traj.reference) and the Reference choice: "pinned" pins the frame shown now. */
function reference(mode = "pinned") {
  const t = A.state.traj;
  if (!t || !t.dump) return;
  t.refMode = mode === "pinned" || mode === "last" ? mode : "first";
  if (mode === "pinned") t.refPinned = A.state.frame;
  refChoice(t);
  A.drawOpt();
}

/* ---------------------------------------------------------------- the Timeline's parts for a trajectory */
/** On (a trajectory) or off (a CRYSTAL run): the Reference choice beside the looks, built the first time a
 * trajectory needs it (data-trj, display none on a CRYSTAL run), and the ghost's name. */
function parts(on) {
  let w = A.$("#o-ref-wrap");
  if (!w && on) {
    w = document.createElement("label");
    w.className = "o-e-sel";
    w.id = "o-ref-wrap";
    w.dataset.trj = "";
    w.title = "The frame the shown frame is compared with";
    w.innerHTML = `Reference <select id="o-ref" aria-label="Reference frame"><option value="first">First frame</option>` +
      `<option value="pinned">This frame</option><option value="last">Last frame</option></select>`;
    const seg = A.$(".opt-head .seg");
    seg.parentNode.insertBefore(w, seg.nextSibling);
    w.querySelector("select").addEventListener("change", (e) => reference(e.target.value));
  }
  if (w) w.style.display = on ? "" : "none";
  const g = A.$("#o-ghost"), span = g && g.closest("label").querySelector("span");
  if (span) span.textContent = on ? "Reference (ghost)" : "Initial (ghost)";
  if (on && A.state.traj) refChoice(A.state.traj);
}
function refChoice(t) {
  const sel = A.$("#o-ref");
  if (!sel) return;
  sel.value = refMode(t);
  sel.querySelector('option[value="pinned"]').textContent = refMode(t) === "pinned" ? `Frame ${fileFrame(t, refIndex(t)).toLocaleString("en-US")}` : "This frame";
}

/* ---------------------------------------------------------------- the comparison of two frames */
/** The comparison of the shown frame with the reference for drawOpt (null: the frame is drawn alone, its reason in
 * the legend; the reference still being read is drawn again when it arrives); its stats written. */
function now(t) {
  const k = A.state.frame, r = refIndex(t);
  t.refAt = r;                      // never dropped from the frames read on demand (js/lazy/traj_frames.js)
  const f0 = t.frames[r], f1 = t.frames[k];
  let c = null;
  if (!f0) A.ensureStep(t, r, false).then(() => { if (A.state.traj === t && t.frames[r]) A.drawOpt(); }, () => {});
  else if (f1) {
    const key = `${r}:${k}:${!!t.unwrapped}`;
    if (t.cmpKey !== key) { t.cmpKey = key; t.cmpLast = build(t, r, k, f0, f1); }
    c = t.cmpLast;
  }
  const note = c && !c.before_cart ? c.note : "";
  if (c && !c.before_cart) c = null;
  if (c) {
    const capped = !!A.state.playing && c.before_cart.length > Number(A.setting("trajectory.playArrowsAtoms", 1000));
    if (capped) t.cmpCapped = true;
    c.noArrows = capped;
    c.words = { ...WORDS, initial: refMode(t) === "first" ? "first frame" : refMode(t) === "last" ? "last frame" : "reference" };
    c.notes = [c.note, capped ? SAY.arrows : ""].filter(Boolean).map((s) => `<span class="lg-note" role="status">${A.esc(s)}</span>`).join("");
    if (!t.cmpScaled) { t.cmpScaled = true; A.state.cmp = c; A.autoScale(); }
  } else if (note || f1) {
    const lg = A.$("#o-legend");
    lg.innerHTML = note ? `<span class="lg-note" role="status">${A.esc(note)}</span>` : "";
    lg.dataset.look = A.state.layout;
  }
  A.state.cmp = c;
  stats(t, c, k, note);
  refChoice(t);
  if (A.onCmp && (c || note)) A.onCmp(t, c, r, k, note);       // the tables and the energy card (./traj_tables.js)
  return c;
}
function build(t, r, k, f0, f1) {
  const n0 = f0.cart.length, n1 = f1.cart.length;
  if (f0.atom_ids === false || f1.atom_ids === false) return { note: SAY.noIds };
  if (n0 !== n1) return { note: say(SAY.otherCount, { k: fileFrame(t, k), n: n1, m: n0 }) };
  if ((f0.atom_ids && f0.atom_ids !== f1.atom_ids) || f0.symbols.some((s, i) => s !== f1.symbols[i])) {
    return { note: say(SAY.otherAtoms, { k: fileFrame(t, k), r: fileFrame(t, r) }) };
  }
  const p0 = (f0.pbc || []).map(Boolean), p1 = (f1.pbc || []).map(Boolean);
  const per = p0.some(Boolean) && p0.every((p, i) => p === !!p1[i]);
  const c = per ? periodic(f0, f1, p0, !!t.unwrapped) : molecule(f0, f1);
  c.ref = r;
  c.trj = true;
  c.note = per && !t.unwrapped ? (/\.lammpstrj$/i.test(t.path || "") && t.source !== "database" ? SAY.notUnwrappedDump : SAY.notUnwrapped) : "";
  c.bonds = [];
  return c;
}

/* compare()'s arithmetic (mace/gui/structures.py), for two frames of one trajectory */
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.sqrt(dot(a, a));
const unit = (a) => { const l = len(a); return a.map((x) => x / l); };
const vm = (v, M) => [0, 1, 2].map((j) => v[0] * M[0][j] + v[1] * M[1][j] + v[2] * M[2][j]);    // row vector times M
/** numpy's round: half to even */
function rint(x) {
  const f = Math.floor(x), d = x - f;
  return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1);
}
function inv3(C) {
  const [a, b, c] = C, k = cross(b, c), det = dot(a, k);
  const cols = [k, cross(c, a), cross(a, b)].map((v) => v.map((x) => x / det));
  return [0, 1, 2].map((i) => [cols[0][i], cols[1][i], cols[2][i]]);
}
/** The frame's cell as the route compares it (properties_routes._compare_cell): its periodic rows as they are, each
 * other row a unit vector at right angles to them. */
function cellOf(s, pbc) {
  const rows = [0, 1, 2].map((i) => (pbc[i] && s.cell && s.cell[i] ? s.cell[i].map(Number) : null));
  const have = rows.filter(Boolean);
  if (have.length === 2) { const n = unit(cross(have[0], have[1])); return rows.map((r) => r || n); }
  if (have.length === 1) {
    const a = unit(have[0]), ab = a.map(Math.abs), m = ab.indexOf(Math.min(...ab));
    const b = unit(cross(a, [0, 1, 2].map((i) => (i === m ? 1 : 0)))), spare = [b, cross(a, b)];
    let j = 0;
    return rows.map((r) => r || spare[j++]);
  }
  return rows;
}
function lattice(C) {
  const deg = (u, v) => (Math.acos(Math.max(-1, Math.min(1, dot(u, v) / (len(u) * len(v))))) * 180) / Math.PI;
  return { a: len(C[0]), b: len(C[1]), c: len(C[2]), alpha: deg(C[1], C[2]), beta: deg(C[0], C[2]), gamma: deg(C[0], C[1]),
    volume: Math.abs(dot(C[0], cross(C[1], C[2]))) };
}
function cellRows(c0, c1, pbc) {
  const l0 = lattice(c0), l1 = lattice(c1);
  const keys = ["a", "b", "c"].filter((_, i) => pbc[i]).concat({ 3: ["alpha", "beta", "gamma", "volume"], 2: ["gamma"] }[pbc.filter(Boolean).length] || []);
  return keys.map((k) => ({ param: k, before: l0[k], after: l1[k], delta: l1[k] - l0[k], percent: l0[k] ? ((l1[k] - l0[k]) / l0[k]) * 100 : null }));
}
function periodic(f0, f1, pbc, asRead) {
  const c0 = cellOf(f0, pbc), c1 = cellOf(f1, pbc), i0 = inv3(c0), i1 = inv3(c1), n = f0.cart.length;
  const before = new Array(n), after = new Array(n), disp = new Array(n);
  let mx = 0, ss = 0;
  for (let a = 0; a < n; a++) {
    const g0 = vm(f0.cart[a], i0), g1 = vm(f1.cart[a], i1), s = [0, 0, 0];
    for (let i = 0; i < 3; i++) {
      if (!pbc[i]) continue;
      const home = Math.floor(g0[i] + 1e-9);
      g0[i] -= home;
      s[i] = asRead ? home : rint(g1[i] - home - g0[i]) + home;
    }
    const u = [g1[0] - s[0], g1[1] - s[1], g1[2] - s[2]], v = vm([u[0] - g0[0], u[1] - g0[1], u[2] - g0[2]], c1), L = len(v);
    // drawn: the shown frame as read, each reference atom at the place the comparison measures it from (its
    // fractions carried in the shown frame's cell; the nearest image for a wrapped dump)
    before[a] = vm([s[0] + g0[0], s[1] + g0[1], s[2] + g0[2]], c1);
    after[a] = f1.cart[a].map(Number);
    disp[a] = { atom: a + 1, symbol: f0.symbols[a], vector: v, length: L };
    if (L > mx) mx = L;
    ss += L * L;
  }
  const cell = cellRows(c0, c1, pbc);
  return { before_cart: before, after_unwrapped_cart: after, displacements: disp, max_displacement: mx,
    rms_displacement: n ? Math.sqrt(ss / n) : 0, cell,
    cell_changed: cell.some((r) => Math.abs(r.delta) > (["a", "b", "c", "volume"].includes(r.param) ? 1e-6 * Math.abs(r.before) : 1e-6)) };
}

/* a molecule: its rigid translation and rotation taken out (structures.align_molecule) */
const mean = (P) => [0, 1, 2].map((i) => P.reduce((s, p) => s + p[i], 0) / P.length);
/** The rotation (rows, applied as p·R) that turns the centered points B onto A best: Horn's quaternion, the largest
 * eigenvector of his 4×4 matrix (Jacobi), the same proper rotation Kabsch's SVD gives. */
function rotation(B, A0) {
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let k = 0; k < B.length; k++) for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) S[p][q] += B[k][p] * A0[k][q];
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = S;
  const N = [[xx + yy + zz, yz - zy, zx - xz, xy - yx], [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, -xx + yy - zz, yz + zy], [xy - yx, zx + xz, yz + zy, -xx - yy + zz]];
  const V = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) off += N[p][q] * N[p][q];
    if (off < 1e-30) break;
    for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) {
      if (Math.abs(N[p][q]) < 1e-300) continue;
      const th = (N[q][q] - N[p][p]) / (2 * N[p][q]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < 4; k++) { const a = N[k][p], b = N[k][q]; N[k][p] = c * a - s * b; N[k][q] = s * a + c * b; }
      for (let k = 0; k < 4; k++) { const a = N[p][k], b = N[q][k]; N[p][k] = c * a - s * b; N[q][k] = s * a + c * b; }
      for (let k = 0; k < 4; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; }
    }
  }
  let best = 0;
  for (let i = 1; i < 4; i++) if (N[i][i] > N[best][best]) best = i;
  const [w, x, y, z] = [0, 1, 2, 3].map((i) => V[i][best]);
  // Q turns a column vector b onto a; as rows: p·Qᵀ
  const Q = [[w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z]];
  return [0, 1, 2].map((i) => [Q[0][i], Q[1][i], Q[2][i]]);
}
/** The rigid fit of X1 onto X0 (the kept atoms only, when given): Y = (X1 - m1)·R + m0. */
function kabsch(X0, X1, keep = null) {
  const K0 = keep ? X0.filter((_, i) => keep[i]) : X0, K1 = keep ? X1.filter((_, i) => keep[i]) : X1;
  const m0 = mean(K0), m1 = mean(K1), sub = (P, m) => P.map((p) => [p[0] - m[0], p[1] - m[1], p[2] - m[2]]);
  const R = K0.length >= 3 ? rotation(sub(K1, m1), sub(K0, m0)) : null;
  return { R, m0, m1, Y: sub(X1, m1).map((p) => { const q = R ? vm(p, R) : p; return [q[0] + m0[0], q[1] + m0[1], q[2] + m0[2]]; }) };
}
function molecule(f0, f1) {
  const X0 = f0.cart.map((p) => p.map(Number)), X1 = f1.cart.map((p) => p.map(Number)), n = X0.length;
  let fit = n ? kabsch(X0, X1) : null;
  if (n) {
    const d = fit.Y.map((y, i) => len([y[0] - X0[i][0], y[1] - X0[i][1], y[2] - X0[i][2]])), o = d.slice().sort((a, b) => a - b);
    const med = n % 2 ? o[(n - 1) / 2] : (o[n / 2 - 1] + o[n / 2]) / 2, cut = Math.max(0.05, 3 * med);
    const keep = d.map((x) => x <= cut), m = keep.filter(Boolean).length;
    if (m >= 3 && m < n) fit = kabsch(X0, X1, keep);
  }
  // drawn: the shown frame as read, the reference moved onto it by the inverse of the fit (Z = (X0 - m0)·Rᵀ + m1),
  // so each displacement X1 - Z is the fit's Y - X0 turned into the shown frame: the same lengths
  const RT = fit && fit.R ? [0, 1, 2].map((i) => [fit.R[0][i], fit.R[1][i], fit.R[2][i]]) : null;
  const Z = fit ? X0.map((p) => { const q = [p[0] - fit.m0[0], p[1] - fit.m0[1], p[2] - fit.m0[2]], r = RT ? vm(q, RT) : q;
    return [r[0] + fit.m1[0], r[1] + fit.m1[1], r[2] + fit.m1[2]]; }) : X0;
  let mx = 0, ss = 0;
  const disp = X1.map((x, a) => {
    const v = [x[0] - Z[a][0], x[1] - Z[a][1], x[2] - Z[a][2]], L = len(v);
    if (L > mx) mx = L;
    ss += L * L;
    return { atom: a + 1, symbol: f0.symbols[a], vector: v, length: L };
  });
  return { before_cart: Z, after_unwrapped_cart: X1, displacements: disp, max_displacement: mx,
    rms_displacement: n ? Math.sqrt(ss / n) : 0, cell: [], cell_changed: false, aligned: "molecule" };
}

/* ---------------------------------------------------------------- the arrows */
/** app.js arrows for a trajectory: every arrow of the frame in a few merged meshes instead of one 3Dmol arrow shape
 * each (10,000 shapes took seconds to build and to draw): the same arrow, a shaft of radius 0.06 to 0.75 of its length
 * and a head 2.2 times as wide, lit by its normals; v.arrowCount is the arrows drawn. */
const SEG = 10, MESH_VERTS = 60000;
function arrows(v, atomsAt, c, scale, color) {
  let V = [], N = [], F = [], count = 0;
  const flush = () => { if (F.length) v.addCustom({ vertexArr: V, normalArr: N, faceArr: F, color }); V = []; N = []; F = []; };
  const P = (x) => ({ x: x[0], y: x[1], z: x[2] });
  const at = (o, a, b, r, t) => [0, 1, 2].map((k) => o[k] + r * (Math.cos(t) * a[k] + Math.sin(t) * b[k]));
  A.dispSet(c).list.forEach((d, i) => {
    // drawn length, not the real one (app.js arrows' rule): a 1e-4 Å move at ×2000 is a 0.2 Å arrow
    if (!(d.length > 1e-9) || d.length * scale < 0.01) return;
    count++;
    const s = atomsAt[i].cart, w = d.vector.map((x) => x * scale), L = len(w), u = w.map((x) => x / L);
    const p = unit(cross(u, Math.abs(u[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0])), q = cross(u, p);
    const m = s.map((x, k) => x + 0.75 * w[k]), e = s.map((x, k) => x + w[k]), r0 = 0.06, r1 = 0.132, h = 0.25 * L;
    const b = V.length, ring = (o, r) => { for (let k = 0; k < SEG; k++) V.push(P(at(o, p, q, r, (2 * Math.PI * k) / SEG))); };
    const rad = (k, f = 1, g = 0) => { const t = (2 * Math.PI * k) / SEG, n = [0, 1, 2].map((j) => f * (Math.cos(t) * p[j] + Math.sin(t) * q[j]) + g * u[j]);
      const l = len(n); return P(n.map((x) => x / l)); };
    ring(s, r0); ring(m, r0);                                 // the shaft
    for (let j = 0; j < 2; j++) for (let k = 0; k < SEG; k++) N.push(rad(k));
    ring(m, r1); for (let k = 0; k < SEG; k++) { V.push(P(e)); }  // the head: its rim and its tip, one per side
    for (let j = 0; j < 2; j++) for (let k = 0; k < SEG; k++) N.push(rad(k, h, r1));
    ring(m, r1); V.push(P(m));                                // the head's base, facing back
    for (let k = 0; k <= SEG; k++) N.push(P(u.map((x) => -x)));
    for (let k = 0; k < SEG; k++) {
      const k1 = (k + 1) % SEG;
      F.push(b + k, b + k1, b + SEG + k1, b + k, b + SEG + k1, b + SEG + k);
      F.push(b + 2 * SEG + k, b + 2 * SEG + k1, b + 3 * SEG + k);
      F.push(b + 5 * SEG, b + 4 * SEG + k1, b + 4 * SEG + k);
    }
    if (V.length > MESH_VERTS) flush();
  });
  flush();
  v.arrowCount = count;
}

/* ---------------------------------------------------------------- the stats */
function energyOf(t, k) {
  const f = t.frames[k];
  if (f && f.energy_ev != null) return f.energy_ev;
  const i = t.ondemand ? (t.index || []).indexOf(k) : k;
  return i >= 0 ? (t.energy_ev || [])[i] ?? null : null;
}
function stats(t, c, k, note) {
  const el = A.$("#o-stats");
  if (!el) return;
  const vol = c && c.cell_changed && c.cell.find((r) => r.param === "volume");
  const e0 = c ? energyOf(t, c.ref) : null, e1 = energyOf(t, k), du = A.lenUnit(c ? c.max_displacement : 0);
  const tip = A.esc(c ? (c.aligned === "molecule" ? "r(shown frame) − r(reference) once the molecule's rigid translation and rotation are taken out" : DEF_TIP) : note);
  const v = (x) => (c ? A.fmtLen(x, du) : "—");
  el.innerHTML = `
    <div class="stat" title="${tip}"><div class="k">max |Δr|</div><div class="v">${v(c && c.max_displacement)}</div></div>
    <div class="stat" title="${tip}"><div class="k">rms |Δr|</div><div class="v">${v(c && c.rms_displacement)}</div></div>
    <div class="stat"><div class="k">${vol ? "ΔV" : "ΔE"}</div><div class="v">${vol ? (vol.percent > 0 ? "+" : "") + A.fmt(vol.percent, 2) + " %"
      : c && e0 != null && e1 != null ? A.fmt((e1 - e0) * 1000, 1) + " meV" : "—"}</div></div>`;
}

/* ---------------------------------------------------------------- the legend */
/** The legend of a trajectory's comparison: app.js renderLegend with the trajectory's words (c.words) and notes. */
function legend(c) {
  const el = A.$("#o-legend");
  const look = A.state.layout, w = c.words;
  let html;
  const D = A.dispSet(c), L = D.list.map((d) => d.length);
  const lo = L.length ? Math.min(...L) : 0, hi = L.length ? Math.max(...L) : 0;
  const scale = Number(A.$("#o-scale").value) || 1, arrowsOn = A.$("#o-arrows").checked;
  const what = D.mode === "cart" ? "displacement, cell change included" : D.mode === "molecule" ? "displacement, rigid motion removed" : w.relax;
  // the arrows' scale in words: how far an atom moved per Å drawn
  const arrowTxt = `<span class="lg-arrows" title="Arrow × ${scale}"><i class="sw arrow"></i>${what}: arrows ×${scale}, 1 Å drawn = ${A.fmtLen(1 / scale, "Å")} moved</span>`;
  const still = hi < 1e-4;
  const cellTxt = c.cell_changed ? A.cellChangeText(c) : "";
  if (still) {
    // nothing to draw: say why instead of a blank view and a 0–0 scale
    const why = w.still || (D.mode === "internal" ? "Atoms did not move relative to the cell (their positions are fixed by symmetry, or only the cell was optimized)" : "Atoms did not move");
    const pre = look === "twotone" ? `<span class="lg-twotone"><i class="sw" style="background:var(--cmp-a)"></i>${w.initial}</span><span><i class="sw" style="background:var(--cmp-b)"></i>${A.state.frame === A.state.traj.frames.length - 1 ? w.final : w.selected}</span>` : "";
    html = `${pre}<span class="lg-note" role="status">${why}${hi > 0 ? ` (max |Δr| ${A.fmtLen(hi)})` : ""}${cellTxt ? `; the cell changed: ${A.esc(cellTxt)}` : ""}.${D.mode === "internal" && c.cell_changed && c.max_displacement_cart >= 1e-4 ? " Δr: With cell change shows how far they moved in space." : ""}</span>`;
  } else if (look === "twotone") html = `<span class="lg-twotone"><i class="sw" style="background:var(--cmp-a)"></i>${w.initial}</span><span><i class="sw" style="background:var(--cmp-b)"></i>${A.state.frame === A.state.traj.frames.length - 1 ? w.final : w.selected}</span>`;
  else if (look === "dmap") {
    const u = A.lenUnit(hi), a = A.fmtLen(lo, u), b = A.fmtLen(hi, u);
    html = a === b
      ? `<span class="lg-seq"><span>|Δr|</span><span class="num">${b}</span><span>(every atom)</span></span>`
      : `<span class="lg-seq"><span>|Δr|</span><span class="num">${a}</span><i class="seq-bar" style="background:linear-gradient(90deg, ${A.seqStops().join(", ")})"></i><span class="num">${b}</span></span>`;
    if (arrowsOn) html += arrowTxt;
  } else if (look === "side") html = `<span><i class="sw" style="background:var(--muted)"></i>${w.initial} (left)</span><span><i class="sw solid"></i>${w.selected} (right)</span>${arrowsOn ? arrowTxt : ""}`;
  else html = `<span><i class="sw ghost"></i>${w.initial}</span><span><i class="sw solid"></i>${w.selected}</span>${arrowsOn ? arrowTxt : ""}`;
  if (!still && cellTxt) html += `<span class="lg-cell" title="Cell: ${A.esc(cellTxt)}">Cell: ${A.esc(cellTxt)}</span>`;
  if (c.notes) html += c.notes;
  el.innerHTML = html;
  el.dataset.look = look;
}
