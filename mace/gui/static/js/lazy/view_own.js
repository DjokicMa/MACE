/* The View commands in every view but a single structure view, loaded once (js/view_target.js) when the page first
 * makes another 3D view: a run's or a comparison's panes, the mode view, a volume view, the Slab and Builder
 * previews, the Thermo player's frame, a Brillouin zone view, or the split window's second group. A page with one
 * structure view open never loads it: its commands are the shell's own (js/actions.js, js/shell.js).
 *
 * install(S, X) changes the registered commands where these views need it (their gates, reasons, checkmarks and
 * runs), wraps the shell's View Along, Reset View, Center Rotation, Export Image, Copy Image and Export Element
 * Legend for them, and draws what a view with a display state of its own shows (app.js addModel, drawCell and
 * drawOpt call it through window.MACE.own). X is the shell's own part these need. */
import * as G from "../geom/core.js";
import * as MS from "../editor/measure.js";
import { compileWhen, registry } from "../commands.js";
import * as VT from "../view_target.js";
import { rotationPrefs, turnOrientation, turntableUp, nearestAxisView } from "../viewport/camera.js";

const M = () => window.MACE;
const k3 = (a, k) => [a[3 * k], a[3 * k + 1], a[3 * k + 2]];
const fromList = (L) => Array.from({ length: L.n }, (_, k) => ({ i: L.base[k], cart: k3(L.cart, k), image: L.image[k] === 1, shift: k3(L.shift, k) }));
const fracs = (s) => s.frac || s.cart.map((p) => G.fracOf(s.cell, p));
const isFrac = (r) => !!r && typeof r === "object" && !Array.isArray(r);
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, f) => [a[0] * f, a[1] * f, a[2] * f];

/** What a view with a display state of its own draws first: the cell, bonds, no labels, one cell, ball and stick
 * (the drawn document's style when it chooses one: app.js effDraw), no boundary atoms, no polyhedra. */
function defaults() {
  const d = M() && M().effDraw ? M().effDraw("ballstick", true) : { style: "ballstick", bonds: true };
  return { cell: true, bonds: d.bonds, labels: "off", style: d.style, range: 1, boundary: false, polyhedra: false };
}

/** The view target (js/view_target.js current()) with its display state: the view's own, or null where it draws
 * none (no redraw()); set(k, x) changes it and draws again. host() names the dialog the view belongs to. */
function target(t, v, o) {
  return { ...t, display: o.redraw ? (o.display || defaults()) : null,
    set: (k, x) => { o.display = { ...(o.display || defaults()), [k]: x }; o.redraw(); },
    pbc: () => (o.pbc ? o.pbc() : [true, true, true]),
    host: () => { const d = t.el.closest("dialog") || (o.dialog && document.querySelector(o.dialog)), h = d && d.querySelector("h2");
      return (h && h.textContent.trim()) || "the dialog"; } };
}

/* ---------------------------------------------------------------- drawing (app.js) */
/** addModel, before: a preview's or the player's own style, bonds, range (n, n1 n2 n3, or from and to in fractions)
 * and boundary atoms (geom/core.js, as the structure view lists them). */
function pre(v, s, atoms, o, A) {
  const dd = v.maceView.display, fr = isFrac(dd.range), per = s.pbc || [];
  o = { ...o, style: dd.style, bonds: dd.bonds };
  const cells = per.map((p, k) => (p && !fr ? (Array.isArray(dd.range) ? dd.range[k] : dd.range) : 1));
  if ((dd.boundary || fr) && s.cell && per.some(Boolean)) atoms = fromList(G.displayList({ ...s, frac: fracs(s) }, fr ? dd.range : cells, !!dd.boundary));
  else atoms = A.repeatCells(atoms, s, cells);
  return { atoms, o };
}
/** The labels (Off, Element, Index, Element+Index) on the atoms drawn, as the structure view writes them. */
function labels(v, s, atoms, mode, A) {
  if (mode === "off") return;
  atoms.forEach((a) => { if (!a.image) v.addLabel(mode === "element" ? s.symbols[a.i] : mode === "index" ? String(a.i + 1) : `${s.symbols[a.i]}${a.i + 1}`,
    { position: A.xyz(a.cart), fontSize: A.num("labelSize", 12), fontColor: M().cssVar("--text"), backgroundColor: M().cssVar("--surface"),
      backgroundOpacity: 0.75, borderThickness: 0, inFront: true }); });
}
/** addModel, after: the own labels and Show Polyhedra: geom/core.js polyhedra (the structure view's centers and hulls)
 * around the drawn atoms, faces in the element's color at the polyhedra's opacity, edges a shade darker. */
function post(v, s, atoms, A) {
  const dd = v.maceView.display;
  labels(v, s, atoms, dd.labels, A);
  if (!dd.polyhedra || !s.cell || !s.radii) return;
  const rule = G.bondRule(s, (k) => A.setting(k)), frac = Float64Array.from(fracs(s).flat());
  const r = G.polyhedra(s.cell, frac, G.zOfAtoms(s), Float32Array.from(s.radii), Uint8Array.from(s.symbols.map((_, i) => (s.metal && s.metal[i] ? 1 : 0))),
    rule.tol, Float64Array.from(atoms.flatMap((a) => a.cart)), Uint32Array.from(atoms.map((a) => a.i)), null, s.pbc, null, G.ruleFor(rule));
  const P = (q, k) => ({ x: q[k], y: q[k + 1], z: q[k + 2] }), opacity = Math.min(1, Math.max(0.05, A.num("polyOpacity", 0.5)));
  for (const m of r.meshes) {
    const color = M().elementColor(G.SYMBOLS[m.z] || "X"), idx = Array.from({ length: m.pos.length / 3 }, (_, k) => 3 * k);
    v.addCustom({ vertexArr: idx.map((k) => P(m.pos, k)), normalArr: idx.map((k) => P(m.nrm, k)), faceArr: idx.map((k) => k / 3), color, opacity });
    for (let k = 0; k < m.edge.length; k += 6) v.addCylinder({ start: P(m.edge, k), end: P(m.edge, k + 3), radius: 0.02, color: /^#[0-9a-f]{6}$/i.test(color) ? A.mixHex(color, M().cssVar("--viewport-black"), 0.35) : color, fromCap: 1, toCap: 1 });
  }
}
/** drawCell: the box of a preview's or the player's own range (null: its Show Unit Cell is off): n, n1 n2 n3, or
 * from and to in fractions of each periodic axis. */
function box(v, s, A, n) {
  const dd = v.maceView.display, fr = isFrac(dd.range);
  if (!dd.cell) return null;
  const b0 = A.cellBox(s, !fr ? (s.pbc || []).map((p, k) => (p ? (Array.isArray(dd.range) ? dd.range[k] : dd.range) : 1)) : n), b = { o: b0.o.slice(), C: b0.C.map((r) => r.slice()) };
  if (fr) (s.pbc || []).forEach((p, k) => { if (!p) return; b.o = add(b.o, mul(s.cell[k], dd.range.lo[k])); b.C[k] = mul(s.cell[k], dd.range.hi[k] - dd.range.lo[k]); });
  return b;
}
/** drawOpt: View › Show Labels on the frame drawn (the document's setting): addModel calls it for a model marked lab. */
const label = (v, s, atoms, A) => labels(v, s, atoms, A.setting("labels", "off"), A);
/** drawOpt: a LAMMPS dump's View › Show Boundary Atoms: the atoms on the faces of the drawn cells, as the structure
 * view lists them; null where it draws none (the caller repeats the cells). */
function at(s, cells, A) {
  if (!A.setting("showBoundary", false) || !(s && s.pbc && s.pbc.some(Boolean))) return null;
  return fromList(G.displayList({ ...s, frac: fracs(s) }, cells, true));
}

/* ---------------------------------------------------------------- the commands (js/actions.js) */
/** The registered commands as these views need them. */
export function patch(S) {
  const cmd = (id) => (S.commandOf ? S.commandOf(id) : registry.get(id));
  const set = (id, o) => {
    const c = cmd(id);
    if (!c) return;
    Object.assign(c, o);
    if ("when" in o) c.whenFn = compileWhen(c.when);
    if ("keyWhen" in o) c.keyView = Object.create(c, { when: { value: o.keyWhen }, whenFn: { value: compileWhen(o.keyWhen) } });
  };
  const view3D = "docKind == structure|trajectory|freq|volume";
  const FREQ_NO = "Not in the mode view: open its structure (Structure, top right)";
  // the views that draw atoms but are not a structure document: where to go for what a command needs
  const VOL_NO = "Not in the volume view: open its structure", TRAJ_NO = "Trajectories are view-only. Use Edit This Step";
  const notInView = (c) => (c.docKind === "trajectory" ? TRAJ_NO : c.docKind === "freq" ? FREQ_NO : c.docKind === "volume" ? VOL_NO : "Needs a structure");
  const VOL_MOLECULE = "This volume is of a molecule: it has no cell to replicate or to look along";
  const CMP_NO = "The comparison draws the run's own cell: Edit This Step opens a step with every display option";
  const OFF_GAMMA = "One cell only: this mode is not at Γ, so its periodic images would need phases the output does not give";
  const notHere = (c) => (c.docKind === "trajectory" ? CMP_NO : c.docKind === "volume" ? VOL_MOLECULE : c.freqOffGamma ? OFF_GAMMA : "Needs a structure");
  const rangeWhen = "docKind == structure|freq && !freqOffGamma || docKind == volume && !volNonPeriodic";
  const cellsWhen = "docKind == structure|trajectory|freq && !freqOffGamma || docKind == volume && !volNonPeriodic || viewTarget";
  // the camera commands also turn a preview, the player or a zone view pointed at last (js/view_target.js)
  const camView = `${view3D} || viewTarget`, camKeys = `${view3D} && viewportFocus || viewTarget && viewportFocus`;
  const labelsWhen = "docKind == structure|trajectory|freq|volume || viewTarget";
  for (const id of ["view.measurements", "view.polyhedra", "view.rangePanel", "view.renderPanel", "nav.goToAtom"]) set(id, { reason: notInView });
  for (const id of ["view.rotateInPlaneMinus", "view.rotateInPlanePlus", "view.reset", "view.cell", "view.bonds"]) set(id, { when: camView });
  for (const ax of ["A", "B", "C", "AStar", "BStar", "CStar"]) set(`view.along${ax}`, { when: `${view3D} && !volNonPeriodic || viewTarget` });
  for (const d of ["Left", "Right", "Up", "Down"]) {
    set(`view.rotate${d}`, { when: `${view3D} && !moveNudge || viewTarget && !moveNudge` });
    set(`view.rotate15${d}`, { when: camView, keyWhen: camKeys });
  }
  // a View command of the document's view goes to the focused group of a split window (shell.js run)
  for (const id of ["file.exportLegend", "view.snapNearestAxis", "view.zoomIn3D", "view.zoomOut3D", "view.pivotCell", "view.pivotSelection",
    "view.renderPanel", "view.contextMenu"]) set(id, { docView: true });
  set("view.snapNearestAxis", { when: camView });
  set("view.zoomIn3D", { when: camView, keyWhen: camKeys });
  set("view.zoomOut3D", { when: camView, keyWhen: camKeys });
  // a trajectory's views pick atoms of their own (runPicks below): its picks and its measurements (trajPicked,
  // trajMeasured: api.ctx)
  set("view.frameSelection", { when: "docKind == structure|trajectory", reason: notInView });
  set("view.pivotCell", { when: camView, reason: "Needs a structure" });
  set("view.pivotSelection", { when: "docKind == structure && hasSelection || docKind == trajectory && trajPicked >= 1",
    reason: (c) => (c.docKind === "structure" || c.docKind === "trajectory" ? "Select atoms first"
      : "Center Rotation on Selection needs picked atoms: pick them in a structure document") });
  const sel0 = cmd("select.none") && cmd("select.none").reason;
  set("select.all", { when: "docKind == structure|trajectory && !inputFocus && !explorerFocus" });
  set("select.none", { when: "docKind == structure && hasSelection || docKind == trajectory && trajPicked >= 1",
    reason: (c) => (c.docKind === "trajectory" ? "Nothing is selected" : typeof sel0 === "function" ? sel0(c) : sel0) });
  set("tool.measure", { when: "docKind == structure|trajectory" });
  set("tool.measureSelection", { when: "docKind == structure && selectionCount >= 2 || docKind == trajectory && trajPicked >= 2" });
  set("tool.clearMeasurements", { when: "docKind == structure && hasMeasurements || docKind == trajectory && trajMeasured >= 1" });
  // the views Orthographic / Perspective turns by themselves: the view in use (a preview, the player, a zone view), or in a
  // split window this group's views; none: the setting (every view of both groups)
  const projViews = () => { const t = S.viewTarget(), Gr = S.groups && S.groups(); if (t) return [t.viewer];
    return Gr && Gr.isOpen && Gr.isOpen() ? Object.values((window.MACE && window.MACE.state.viewers) || {}).filter((v) => v && v.setProjection) : []; };
  set("view.projection", { when: camView,
    // a preview, the player or a zone view in use: that view's camera only, until the setting changes again
    // two editor groups: the focused group's views only (the setting, which both groups and a new view read, stays)
    checked: () => { const v = projViews()[0]; return v ? !(v.camera && v.camera.ortho) : S.setting("projection") === "perspective"; },
    tipTitle: () => { const v = projViews()[0]; return `Projection: ${(v ? v.camera && v.camera.ortho : S.setting("projection") === "orthographic") ? "orthographic" : "perspective"}`; },
    run: () => { const vs = projViews(); if (!vs.length) { S.toggleProjection(); return; }
      const to = vs[0].camera && vs[0].camera.ortho ? "perspective" : "orthographic"; vs.forEach((v) => { v.setProjection(to); v.render(); });
      // a split group's turn lasts while its document is shown: the next document draws with the setting again
      if (!S.viewTarget()) document.addEventListener("mace-doc-switch", () => projViews().concat(vs).forEach((v) => { v.setProjection(S.setting("projection")); v.render(); }), { once: true }); } });
  // a preview's or the player's own display state while it is the view in use (js/view_target.js); else the document's
  const own = () => { const t = S.viewTarget(); return t && t.display ? t : null; };
  const ownOr = (k, x, doc) => { const t = own(); if (!t) return doc(); t.set(k, typeof x === "function" ? x(t.display[k]) : x); return undefined; };
  const shows = (k, doc) => { const t = own(); return t ? t.display[k] : doc(); };
  set("view.cell", { run: () => ownOr("cell", (x) => !x, () => S.toggleSetting("showCell")), checked: () => shows("cell", () => S.setting("showCell")) });
  // a preview or the player: its own, never the document's; a LAMMPS dump draws them too (app.js drawOpt)
  set("view.boundary", { run: () => ownOr("boundary", (x) => !x, () => S.toggleDisplay("showBoundary")),
    checked: () => shows("boundary", () => S.displayValue("showBoundary")), when: `${rangeWhen} || trajDump || viewTarget` });
  set("view.bonds", { run: () => ownOr("bonds", (x) => !x, () => S.toggleOpt("opt-bonds")), checked: () => shows("bonds", () => S.optChecked("opt-bonds")) });
  // Wyckoff letters come from a structure's symmetry: the mode and volume views have none to show (the cycle skips it)
  const WYCKOFF_NO = "Wyckoff letters are shown in a structure: open its structure";
  for (const m of ["off", "element", "index", "both", "wyckoff"]) {
    set(`view.labels.${m}`, m === "wyckoff" ? { when: "docKind == structure", reason: (c) => (c.docKind === "freq" || c.docKind === "volume" ? WYCKOFF_NO : notHere(c)) }
      : { when: labelsWhen });
    set(`view.labels.${m}`, { checked: () => shows("labels", () => S.labelMode()) === m, run: () => ownOr("labels", m, () => S.setLabels(m)) });
  }
  set("view.labelsCycle", { when: labelsWhen, checked: () => shows("labels", () => S.labelMode()) !== "off",
    run: (c) => { const ORDER = ["off", "element", "index", "both"];
      if (own()) { ownOr("labels", (x) => ORDER[(ORDER.indexOf(x) + 1) % ORDER.length]); return; }
      S.cycleLabels(); if (c && c.docKind !== "structure" && S.labelMode() === "wyckoff") S.cycleLabels(); } });
  set("view.polyhedra", { run: () => ownOr("polyhedra", (x) => !x, () => S.toggleDisplay("showPolyhedra")),
    checked: () => shows("polyhedra", () => S.displayValue("showPolyhedra")), when: "docKind == structure || viewTarget" });
  for (const n of [1, 2, 3]) set(`view.range${n}`, { when: cellsWhen, checked: () => shows("range", () => S.range()) === n, run: () => ownOr("range", n, () => S.setRange(n)) });
  set("view.rangeCells", { when: cellsWhen, checked: () => !own() && S.range() === 0 && S.rangeIsCells() });
  set("view.rangeCustom", { checked: () => !own() && S.range() === 0 && !S.rangeIsCells() });
  set("view.rangeCycle", { when: cellsWhen,
    run: () => ownOr("range", (r) => (r >= 3 ? 1 : r + 1), () => S.setRange(S.range() >= 3 || S.range() === 0 ? 1 : S.range() + 1)) });
  for (const v of ["ballstick", "spacefill", "stick", "wireframe"]) set(`view.style.${v}`, { when: camView, keyWhen: camKeys,
    checked: () => shows("style", () => S.style()) === v, run: () => ownOr("style", v, () => S.setStyle(v)) });
  // while a preview, the player or a Brillouin zone view is the view in use (js/view_target.js): the commands that pick,
  // select, measure or edit a document's atoms mean nothing in a view-only preview, and in the zone (k-space) neither
  // do those on the crystal's atoms or cell: grayed, saying why (the others act on the view, or are the document's)
  const PICK = ["view.pivotSelection", "view.frameSelection", "view.measurements", "select.all", "select.none", "viewport.addAtomHere",
    "edit.paste", "build.calculateBonds", ...["orbit", "pan", "zoom", "measure", "select", "lasso", "rotate", "move", "add", "replace", "bond"].map((t) => `tool.${t}`)];
  const ZONE = [...PICK, "view.pivotCell", "view.alongA", "view.alongB", "view.alongC", "view.alongUVW", "view.contextMenu", "view.polyhedra", "view.cell",
    "view.boundary", "view.bonds", "view.axes", "view.labelsCycle", "view.range1", "view.range2", "view.range3", "view.rangeCycle",
    "view.rangeCells", "view.rangeCustom", "view.rangePanel", "view.renderPanel", "file.exportLegend",
    ...["off", "element", "index", "both", "wyckoff"].map((m) => `view.labels.${m}`), ...["ballstick", "spacefill", "stick", "wireframe"].map((m) => `view.style.${m}`)];
  // a preview or a frame has no symmetry of its own: Wyckoff letters belong to a structure
  const offTarget = (id, c) => (c.viewTarget === "zone" ? ZONE : c.viewTarget === "player" ? [...PICK, "view.labels.wyckoff"]
    : c.viewTarget ? [...PICK, "view.labels.wyckoff"] : []).includes(id);
  const targetReason = (c, id) => (id === "view.labels.wyckoff" && c.viewTarget !== "zone" ? (c.viewTarget === "player" ? WYCKOFF_NO
    : "Wyckoff letters are shown in a structure: make this one first")
    : c.viewTarget === "zone" ? "The Brillouin zone view shows k-space: this command acts on the crystal's atoms or cell"
    : c.viewTarget === "player" ? "The player is view-only: open the run's structure to edit"
      : `The preview is view-only: close ${(S.viewTarget() || { host: () => "the dialog" }).host()} to work in the structure`);
  // Export Image, Copy Image and View Along [uvw] act on the view in use: a run's, the modes', a volume's, a preview's,
  // the player's or a zone view's drawn frame (frameCtx, viewAlong below)
  const IMAGE = ["file.exportImage", "file.copyImage", "view.alongUVW"];
  for (const id of IMAGE) { const c = cmd(id); if (c) { c.when = "docKind == structure|volume|trajectory|freq || viewTarget"; c.whenFn = null; } }
  // a dialog about the document, opened while a preview, the player or a zone view is in use, names its subject in
  // its first line (those views have none of their own; Element Colors is everyone's)
  const HOST_DLG = ["view.rangeCells", "view.rangeCustom", "view.rangePanel", "view.renderPanel", "view.elementColors",
    "file.exportAnimation", "file.exportLegend"];
  const subject = (id, d, t) => {
    const dl = [...document.querySelectorAll("dialog[open]")].pop();
    const bx = dl || document.querySelector("#inspector .insp-section:not(.collapsed)");
    const h = bx && bx.querySelector("h2, .insp-head");
    if (!h || bx.querySelector(":scope .dlg-subject")) return;
    const p = document.createElement("p");
    p.className = "note dlg-subject";
    p.textContent = id === "view.elementColors" ? `For every document and view, ${t.name} too` : `For ${d.title}, not ${t.name}`;
    h.after(p);
  };
  // the Thermo player in use (its host, a log, has no structure): Display Range N x M x L and Custom set the player's own
  // range (Range and Boundary opens the latter), Rendering opens Settings > Viewport (the lighting of every view without
  // its own rendering, the player too: app.js setting), Export Element Legend the elements it draws
  const player = () => { const t = S.viewTarget(); return t && t.kind === "player" && t.display ? t : null; };
  const cellsOf = (t) => { const r = t.display.range; return Array.isArray(r) ? r.slice() : typeof r === "number" ? [r, r, r] : [1, 1, 1]; };
  const loHi = (t) => { const r = t.display.range; return isFrac(r) ? r : { lo: [0, 0, 0], hi: cellsOf(t) }; };
  const ownRange = (t) => S.lazyDialog("cell_dialog", "openRangeCustom", { rangeOf: () => loHi(t), range: () => cellsOf(t),
    setRangeLoHi: (lo, hi) => t.set("range", { lo, hi }), setRange: (c) => t.set("range", c) });
  const PLAYER_RUN = {
    "view.rangeCells": (t) => S.cellsDialog({ cells: () => cellsOf(t), pbc: () => t.pbc(), repeatNonPeriodic: () => false,
      setCells: (c) => t.set("range", c), build: null }),
    "view.rangeCustom": ownRange, "view.rangePanel": ownRange,
    "view.renderPanel": () => S.settingsDialog("viewport"), "file.exportLegend": () => S.legendActive(),
  };
  const playerSubject = (id, d, t) => {
    const dl = [...document.querySelectorAll("dialog[open]")].pop(), h = dl && dl.querySelector("h2");
    if (!h || dl.querySelector(".dlg-subject")) return;
    const p = document.createElement("p");
    p.className = "note dlg-subject";
    p.textContent = id === "view.renderPanel" ? `For every view without its own rendering, ${t.name} too` : `For ${t.name} of ${d.title}`;
    h.after(p);
  };
  for (const id of Object.keys(PLAYER_RUN)) {
    const c = cmd(id);
    if (!c) continue;
    const w0 = c.whenFn;
    c.whenFn = (x) => x.viewTarget === "player" || !w0 || w0(x);
  }
  for (const id of HOST_DLG) {
    const c = cmd(id);
    if (!c) continue;
    const run0 = c.run;
    c.run = (x, a) => {
      const t = S.viewTarget(), d = S.activeDoc(), pl = player() && PLAYER_RUN[id] ? player() : null, out = pl ? PLAYER_RUN[id](pl) : run0(x, a);
      if (t && d) Promise.resolve(out).then(() => requestAnimationFrame(() => (pl ? playerSubject : subject)(id, d, t)), () => {});
      return out;
    };
  }
  // a run's polyhedra are not written yet (drawOpt draws none)
  const PICK_RUN = ["view.polyhedra"], pickLater = (id, c) => PICK_RUN.includes(id) && c.docKind === "trajectory";
  // where a view draws atoms, "Needs a structure" says where to go instead (notInView)
  const OLD = ["Needs a structure", "Needs a structure or a volume"];
  for (const id of new Set([...ZONE, ...IMAGE, "view.rangePanel", "view.renderPanel", "file.exportLegend"])) {
    const c = cmd(id);
    if (!c) continue;
    const en = c.enabled, rs = c.reason, ownR = (x) => (typeof rs === "function" ? rs(x) : rs);
    c.enabled = (x) => (x.viewTarget === "player" && id in PLAYER_RUN) || (!offTarget(id, x) && !pickLater(id, x) && (!en || en(x)));
    c.reason = (x) => (offTarget(id, x) ? targetReason(x, id)
      : pickLater(id, x) ? "Not available in trajectory views yet"
      : OLD.includes(ownR(x)) && /^(trajectory|freq|volume)$/.test(x.docKind) ? notInView(x) : ownR(x));
  }
}

/* ---------------------------------------------------------------- the shell's view helpers (js/shell.js) */
/** The trajectory grid's, the mode view's and the Thermo player's own triads (ids of their own; the structure and
 * volume views keep theirs), fed from the drawn cell: attached when their view is first drawn with Show Axes. */
function triadsOf(X) {
  const act = X.active, s0 = () => M() && M().state.structure;
  const defs = [
    // in the viewers' box, not the grid's .viewer-wrap: its lower left is the 3D view's, never the toolbar's Step row
    { id: "axis-triad-opt", viewer: "viewer-before", wrap: ".viewers", shown: () => !!(act() && act().kind === "trajectory"),
      cell: () => { const s = s0(); return s && s.cell && s.pbc && s.pbc.some(Boolean) ? s.cell : null; } },
    { id: "axis-triad-freq", viewer: "viewer-freq", wrap: ".fv-view", shown: () => X.freqActive(),
      cell: () => { const d = X.freqView() && X.freqView().doc(), s = d && d.structure; return s && s.cell ? s.cell : null; } },
    // the Thermo player's frame (results/thermo.js): its cell, while it is shown
    { id: "axis-triad-thm", viewer: "thm-view-gl", wrap: "#thm-view-gl", shown: () => { const e = document.getElementById("thm-view-gl"); return !!(e && e.getClientRects().length); },
      cell: () => { const v = M() && M().state.viewers["thm-view-gl"], o = v && v.maceView; return o && o.cell ? o.cell() : null; } },
  ];
  return () => {
    for (const t of defs) {
      const v = M() && M().state.viewers[t.viewer], host = document.getElementById(t.viewer);
      let el = document.getElementById(t.id);
      if (!v || !host || (!el && !(X.settings.get("showAxes") && t.shown()))) continue;
      if (!el) {
        const wrap = host.closest(t.wrap);
        if (!wrap) continue;
        wrap.insertAdjacentHTML("beforeend", `<svg class="axis-triad" id="${t.id}" viewBox="-40 -40 80 80" aria-hidden="true"></svg>`);
        el = document.getElementById(t.id);
        const render = v.render, show = v.show;
        v.render = (...a) => { const r = render(...a); X.updateTriad(); return r; };
        v.show = (...a) => { const r = show(...a); X.updateTriad(); return r; };
      }
      const cell = t.cell();
      el.style.display = X.settings.get("showAxes") && cell && t.shown() ? "" : "none";
      if (!cell || !v.getModel()) continue;
      const view = v.getView(), css = (k) => (M().vpVar ? M().vpVar(k) : getComputedStyle(document.documentElement).getPropertyValue(k).trim());
      el.innerHTML = X.triadSvg(X.triadAxes([view[4], view[5], view[6], view[7]], cell).sort((a, b) => a.z - b.z), (k) => css(`--axis-${"abc"[k]}`));
    }
  };
}

/** The shell's View Along, Reset View, Center Rotation, Export Image, Copy Image and Export Element Legend for the
 * views here; the structure view's stay the shell's own. */
function wrap(S, X) {
  const act = X.active, traj = () => !!(act() && act().kind === "trajectory");
  // a preview, the player or a zone view (view_target.js), a volume view, the mode view or a run's panes: its own camera
  // turned to look along the direction in its drawn cell. Returns the view, turned a moment later (the [uvw]
  // dialog reads its camera before, for Cancel)
  // the turns and Snap View to Nearest Axis in a preview, the player or a zone view: its own camera (the structure
  // view's editor turns the document's)
  const rot0 = S.rotateView, snap0 = S.snapNearestAxis;
  S.rotateView = (axis, deg) => {
    const t = VT.current();
    if (!t) { rot0(axis, deg); return; }
    const v = t.viewer, p = rotationPrefs((k) => X.settings.get(k)), view = v.getView(), q = view.slice(4, 8);
    if (p.mode === "axes" && axis === "y") v.maceUp = turntableUp(q, v.maceUp);
    v.setView([...view.slice(0, 4), ...turnOrientation(q, axis, deg, { mode: p.mode, up: v.maceUp })]);
    v.render(); X.updateTriad();
  };
  S.snapNearestAxis = () => {
    const t = VT.current();
    if (!t) { snap0(); return; }
    const v = t.viewer, view = v.getView(), r = nearestAxisView(view.slice(4, 8), t.cell());
    v.setView([...view.slice(0, 4), ...r.q]);
    v.render(); X.updateTriad();
  };
  const along0 = S.viewAlong;
  S.viewAlong = (k) => {
    const which = typeof k === "number" ? "abc"[k] : k, t = VT.current();
    const fd = !t && X.freqActive() ? X.freqView().doc() : null, s = M().state.structure;
    const cell = t ? t.cell() : X.volumeActive() ? X.volumeView().cell() : X.freqActive() ? (fd && fd.structure && fd.structure.cell) || null
      : traj() && typeof k !== "number" ? (s && s.cell) || null : undefined;
    if (cell === undefined) { along0(k); return X.mainViewer(); }
    const v = t ? t.viewer : X.mainViewer();
    if (!v || !cell) return null;
    Promise.resolve().then(() => {
      const dir = G.alongDirection(cell, which);
      v.setView([...v.getView().slice(0, 4), ...G.viewQuaternion(dir, G.upVector(cell, dir))]);
      v.render();
      if (!t) X.setAlongLabel(Array.isArray(which) ? `[${which.join(" ")}]` : which);
      X.updateTriad();
    });
    return v;
  };
  const reset0 = S.resetView;
  S.resetView = () => {
    const t = VT.current();
    if (t) { t.reset(); return; }
    // a trajectory: its own panes, fitted again about the drawn step (app.js drawOpt)
    const tv = traj() && !X.freqActive() && !X.volumeActive() ? X.mainViewer() : null;
    if (tv && tv.optDraw) { M().state.refit = true; tv.optDraw(); X.updateTriad(); return; }
    reset0();
  };
  // the structure view's editor; any other view (a run, the modes, a volume, a preview, the player): its drawn cell's
  // center, or the middle of its atoms where it has no cell
  const pivot0 = S.pivotOn;
  S.pivotOn = (what) => {
    const t = VT.current();
    if (!t && act() && act().kind === "structure") return pivot0(what);
    const v = X.mainViewer();
    if (what !== "cell" || !v) return null;
    if (t) return VT.pivotAt(v, VT.middleOf(v, t.cell()));
    const fs = X.freqActive() && X.freqView().doc() ? X.freqView().doc().structure : null, ts = M().state.structure;
    const cell = X.volumeActive() ? X.volumeView().cell() : fs ? (fs.pbc && fs.pbc.every(Boolean) ? fs.cell : null)
      : ts && ts.cell && ts.pbc && ts.pbc.every(Boolean) ? ts.cell : null;
    const m = X.volumeActive() && act().meta;
    return VT.pivotAt(v, VT.middleOf(v, cell, (m && (m.cell_origin || m.origin)) || [0, 0, 0]));
  };
  // the drawn frame of the view in use when it is not the structure or a volume view: a preview, the player or a zone
  // view, a run's or the modes' view: its own canvas and triad, as the volume view's (no SVG, no scene)
  const frameCtx = () => {
    const t = VT.current();
    if (!t && !(traj() || X.freqActive())) return null;
    const v = t ? t.viewer : X.mainViewer(), el = t ? t.el : document.getElementById(v ? v.viewerId : "");
    if (!v || !el) return null;
    const tri = t ? null : document.querySelector(X.freqActive() ? "#axis-triad-freq" : "#axis-triad-opt");
    return { viewer: v, el, scene: null, bg: () => M().viewerBg(), triadEl: tri, volume: true, view: "custom", viewState: { projection: "orthographic" },
      stem: `${X.stemOf(act())}${t ? "_" + (t.kind === "zone" ? "bz" : t.kind === "player" ? "frame" : "preview") : ""}` };
  };
  // a comparison (an optimization's steps, two structures): its SVG of both panes (plan T12), the shell's; a LAMMPS
  // dump's frame, the modes' or a target's: the frame drawn
  const export0 = S.exportImage, copy0 = S.copyImage;
  S.exportImage = async () => {
    const f = VT.current() || !(traj() && M().state.cmp) ? frameCtx() : null;
    if (!f) return export0();
    (await X.lazy("export_image")).open(X.H, f);
  };
  S.copyImage = async () => {
    const f = frameCtx();
    return f ? (await X.lazy("export_image")).copy(X.H, f) : copy0();
  };
  // the Thermo player in use: the elements of the frame it draws, named after its run's log
  const legend0 = S.legendActive;
  S.legendActive = () => {
    const t = VT.current(), tm = t && t.kind === "player" && t.viewer.getModel() ? t.viewer.getModel().selectedAtoms({}) : null, d = act();
    if (!tm || !tm.length) return legend0();
    return X.lazy("legend_dialog").then((m) => m.open(X.H, { title: `Elements of the frame view of ${d ? d.title : "the run"}`, stem: d ? d.title : "frames",
      symbols: [...new Set(tm.map((a) => a.elem))] })).catch((e) => S.toast(`Export Element Legend did not load: ${e.message}`, "error"));
  };
}

/* ---------------------------------------------------------------- picking in a trajectory's views
 * The Timeline's panes (an optimization, two structures compared, a LAMMPS dump, an extended XYZ) pick atoms by a
 * click: the picks are the document's, kept by atom while its frames change, and each frame draws them; Shift (or
 * Mod) adds or takes one away. Select All, Select None, Frame Selection and Center Rotation on Selection act on them;
 * the Measure tool takes 2, 3 or 4 clicked atoms (a distance, an angle, a dihedral) and Measure Current Selection the
 * picks, each value measured in the frame shown, each atom at the image nearest the one before it. */
const RUN_VIEWS = ["viewer-before", "viewer-after"];
const RINGS = 2000;          // above this many picked atoms they are drawn in the pick color instead of ringed
let PS = null, PX = null;
const runT = () => { const d = PX && PX.active(); return d && d.kind === "trajectory" && M() ? M().state.traj : null; };
const picksOf = (t) => t.picks || (t.picks = { sel: [], measures: [], chain: null });
function redrawRun() { const vb = M().state.viewers["viewer-before"]; if (vb && vb.optDraw) vb.optDraw(); if (PS.refresh) PS.refresh(); }
/** The shown frame's cell completed with unit vectors along its non-periodic axes (a molecule: the axes). */
function fullCell(s) {
  const pbc = s.pbc || [false, false, false], rows = [0, 1, 2].map((i) => (pbc[i] && s.cell && s.cell[i] ? s.cell[i] : null));
  const cr = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const un = (a) => mul(a, 1 / Math.hypot(...a)), have = rows.filter(Boolean);
  if (!have.length) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  if (have.length === 2) return rows.map((r) => r || un(cr(have[0], have[1])));
  if (have.length === 1) {
    const a = un(have[0]), ab = a.map(Math.abs), b = un(cr(a, [0, 1, 2].map((i) => (i === ab.indexOf(Math.min(...ab)) ? 1 : 0))));
    const spare = [b, cr(a, b)];
    let j = 0;
    return rows.map((r) => r || spare[j++]);
  }
  return rows;
}
/** A measurement of the atoms ids in frame s: each atom at the image nearest the one before it (the editor's rule,
 * editor/measure.js measureSelection): {atoms: [{i, image}], value, type}. */
function measured(s, ids) {
  const cell = fullCell(s), frac = s.cart.map((p) => G.fracOf(cell, p)), atoms = [{ i: ids[0], image: [0, 0, 0] }];
  for (const j of ids.slice(1)) {
    const prev = atoms[atoms.length - 1], from = frac[prev.i].map((x, k) => x + prev.image[k]);
    atoms.push({ i: j, image: G.minImage(cell, from, frac[j], s.pbc || [false, false, false]).image });
  }
  return { cell, frac, atoms, value: G.measure(cell, frac, atoms), type: { 2: "Distance", 3: "Angle", 4: "Dihedral" }[ids.length] };
}
/** app.js addModel, after a run's own model (its labels first): the model picks, its picked atoms are ringed, and the
 * measurements are drawn in the frame shown. */
function pickable(v, s, atoms) {
  const t = runT();
  if (!t || !PS || !RUN_VIEWS.includes(v.viewerId)) return;
  const m = v.getModel(), P = picksOf(t), st = M().state;
  if (!st.playing) m.setClickable({}, true, (a, _v, ev) => clickAtom(t, a.serial - 1, ev || {}));
  const on = new Set(P.sel), color = M().cssVar("--sel");
  if (on.size > RINGS) m.addStyle({ serial: P.sel.map((i) => i + 1) }, { sphere: { color, scale: 0.3 } });
  else if (on.size) {
    const vdw = (window.$3Dmol && window.$3Dmol.GLModel && window.$3Dmol.GLModel.vdwRadii) || {}, k = M().sphereScale ? M().sphereScale(true) : 0.3;
    for (const a of atoms) if (on.has(a.i)) v.addSphere({ center: { x: a.cart[0], y: a.cart[1], z: a.cart[2] }, radius: 1.3 * k * (vdw[s.symbols[a.i]] || 1.5), color, opacity: 0.4 });
  }
  if (!PS.measurementsShown() || !P.measures.length) return;
  const f = s, home = new Map();          // each pane's own frame: the shown one, or the reference beside it
  for (const a of atoms) if (!a.image && !home.has(a.i)) home.set(a.i, a.cart);
  const text = [];
  for (const ids of P.measures) {
    if (ids.some((i) => i >= f.cart.length || !home.has(i))) continue;
    const r = measured(f, ids), pts = r.atoms.map((a) => G.cartOf(r.cell, r.frac[a.i].map((x, k) => x + a.image[k])));
    const o = home.get(ids[0]), at = pts.map((p) => [0, 1, 2].map((k) => p[k] - pts[0][k] + o[k]));
    for (let k = 1; k < at.length; k++) {
      v.addCylinder({ start: { x: at[k - 1][0], y: at[k - 1][1], z: at[k - 1][2] }, end: { x: at[k][0], y: at[k][1], z: at[k][2] },
        radius: 0.05, color: M().cssVar("--accent"), dashed: true, fromCap: 1, toCap: 1 });
    }
    const words = `${MS.atomsText(f, r)} ${MS.valueText(r)}`, mid = at[Math.floor((at.length - 1) / 2)];
    v.addLabel(words, { position: { x: mid[0], y: mid[1], z: mid[2] }, fontSize: 12, fontColor: M().cssVar("--text"),
      backgroundColor: M().cssVar("--surface"), backgroundOpacity: 0.8, borderThickness: 0, inFront: true });
    text.push(`${r.type} ${words}`);
  }
  const lg = v.viewerId === (st.layout === "side" && st.cmp ? "viewer-after" : "viewer-before") && document.getElementById("o-legend");
  if (lg && text.length) {
    lg.insertAdjacentHTML("beforeend", `<span class="lg-measure" role="status">${text.map((x) => M().esc(x)).join("; ")}. Measured in the shown ` +
      "frame, each atom at the image nearest the one before it.</span>");
  }
}
function clickAtom(t, i, ev) {
  if (runT() !== t || !(i >= 0)) return;
  const P = picksOf(t);
  if (PS.tool() === "measure") {
    if (!P.chain || P.chain.length >= 4) P.chain = [];
    if (P.chain.includes(i)) { PS.toast("That atom is already in this measurement", "info"); return; }
    P.chain.push(i);
    if (P.chain.length >= 2) {
      const at = P.chain.length > 2 ? P.measures.indexOf(P.chainMeasure) : -1, ids = P.chain.slice();
      if (at >= 0) P.measures[at] = ids; else P.measures.push(ids);
      P.chainMeasure = ids;
    }
  } else if (ev.shiftKey || ev.ctrlKey || ev.metaKey) {
    P.sel = P.sel.includes(i) ? P.sel.filter((x) => x !== i) : P.sel.concat(i);
  } else P.sel = P.sel.length === 1 && P.sel[0] === i ? [] : [i];
  redrawRun();
}
function runPicks(S, X) {
  PS = S; PX = X;
  const shown = () => { const st = M().state; return st.traj && st.traj.frames[st.frame]; };
  const ED = {
    "select.all": (t) => { const f = shown(); picksOf(t).sel = f ? f.cart.map((_, i) => i) : []; },
    "select.none": (t) => { picksOf(t).sel = []; },
    "tool.measureSelection": (t) => {
      const P = picksOf(t);
      if (P.sel.length < 2 || P.sel.length > 4) { S.toast("Select 2, 3 or 4 atoms to measure", "info"); return false; }
      P.measures.push(P.sel.slice());
    },
    "tool.clearMeasurements": (t) => { const P = picksOf(t); P.measures = []; P.chain = null; },
  };
  const ed0 = S.ed;
  S.ed = (id, a) => { const t = runT(); if (!t || !ED[id]) return ed0(id, a); if (ED[id](t) !== false) redrawRun(); return true; };
  const tog0 = S.toggleMeasurements;
  S.toggleMeasurements = () => { tog0(); if (runT()) redrawRun(); };
  const frame0 = S.frameSelection;
  S.frameSelection = () => {
    const t = runT(), v = t && X.mainViewer();
    if (!t || !v) return frame0();
    const sel = picksOf(t).sel;
    if (!sel.length) { M().state.refit = true; v.optDraw ? v.optDraw() : (v.zoomTo(), v.render()); return true; }
    v.zoomTo({ serial: sel.map((i) => i + 1) });
    v.render();
    return true;
  };
  const pivot0 = S.pivotOn;
  S.pivotOn = (what) => {
    const t = runT(), v = t && X.mainViewer();
    if (!t || !v || what !== "selection") return pivot0(what);
    const on = new Set(picksOf(t).sel), m = v.getModel(), pts = m ? m.selectedAtoms({}).filter((a) => on.has(a.serial - 1) && !(a.properties && a.properties.image)) : [];
    if (!pts.length) return null;
    return VT.pivotAt(v, [0, 1, 2].map((k) => pts.reduce((x, a) => x + [a.x, a.y, a.z][k], 0) / pts.length));
  };
}

/** Called once by js/view_target.js: returns what it asks of this module (the target's display state, the context's
 * terms, the triads). */
export function install(S, X) {
  patch(S);
  wrap(S, X);
  runPicks(S, X);
  // a dialog's views drop their display state when it closes (the next opening draws as the first did)
  document.addEventListener("close", (e) => {
    const vs = (M() && M().state.viewers) || {};
    for (const id of Object.keys(vs)) {
      const o = vs[id].maceView, el = document.getElementById(id);
      if (o && o.display && ((el && e.target.contains(el)) || (o.dialog && e.target.matches(o.dialog.replace("[open]", ""))))) o.display = null;
    }
  }, true);
  const api = { target, pre, post, box, label: (v, s, atoms, A) => { label(v, s, atoms, A); pickable(v, s, atoms); }, at, triads: triadsOf(X),
    // a LAMMPS dump's frames (Show Boundary Atoms, app.js drawOpt); a trajectory's picks and measurements
    ctx: (o, d) => {
      const t = d && d.kind === "trajectory" && M() ? M().state.traj : null, P = t && t.picks;
      return { ...o, trajDump: !!(t && t.dump), trajPicked: P ? P.sel.length : 0, trajMeasured: P ? P.measures.length : 0 };
    } };
  M().own = api;
  // a trajectory drawn before this module had loaded, with labels or boundary atoms on: drawn again with them
  const vb = M().state.viewers["viewer-before"];
  const g = (k) => M().setting(k);
  if (vb && vb.optDraw && ((g("labels") || "off") !== "off" || g("showBoundary"))) vb.optDraw();
  return api;
}
