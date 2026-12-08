/* The selection kinds' panel (BUILDER BK109, the DEFAULT_PANELS row "when:selection"; BUILDER_UX_AUDIT.md §4.3):
 * Replace Fragment…, Attach Group… and Remove and Cap… open the generic dialog (builder_dialog.js) on the open
 * structure, with:
 *  - the preview pane's new atoms highlighted (the fragment kinds keep the host's atoms in order and append the new
 *    ones) and a readout line "Replaces n atoms · adds m atoms · k cut bonds";
 *  - the viewport's halo on the selected atoms, and each bond the selection cuts (the bonds the viewport draws) as
 *    a band in the halo's color on the bond, on the side of the atom that stays;
 *  - the cut-bond refusal (the selection cuts n bonds but the group has m attachment points) under the group field;
 *  - Result: This structure (the default, as the other edit dialogs: one undo step named after the dialog) or
 *    New tab, remembered per builder (builder_util.js). This structure takes the preview's atoms, so it needs a
 *    preview that shows them (not the outline above 2,000 atoms) and is up to date. */
import { open as openDialog, dialogTitle } from "./builder_dialog.js";
import { fmtN } from "./builder_util.js";

// what a kind takes away from the open structure: every selected atom, or (attach) the selected atom if it is an H
const REMOVES = { swap: "all", remove: "all", attach: "hydrogen" };
const VERB = { swap: "Replaces", attach: "Replaces", remove: "Removes" };
// R-frag-1 (mace.builder.fragments): it depends on the chosen group, so it is shown under the group's field
const CUT_REFUSAL = /^The selection cuts \d+ bonds? but the new fragment has/;
const plural = (n, w) => `${fmtN(n)} ${w}${n === 1 ? "" : "s"}`;

/** Open `kind` (a manifest entry with when = "selection") in this panel. */
export async function open(H, kind) {
  const what = kind.id.split(".").pop(), rule = REMOVES[what];
  const st = { sel: [], result: null, cut: null, added: [], removed: 0, r: null, live: null, shapes: [], cutShapes: [], cutLabels: [], dlg: null };
  const title = dialogTitle(kind);
  const opts = {
    results: ["new", "inplace"],
    // This structure is the default for a selection edit, as in Symmetrize and Transform Cell
    // (Marcus, 2026-11-14: "be consistent with current other dialog boxes and setup"); the choice is remembered
    defaultResult: "inplace",
    drawPreview(p, r, api, core) {
      st.sel = p.halo || [];
      st.cut = cutBonds(api, st.sel);
      const n = drawCuts(st);
      if (st.dlg) { st.dlg.dataset.cuts = String(n); st.dlg.dataset.cutMarks = String(st.cutLabels.length); }
      st.result = r && r.preview ? core.decodePacked(r.preview) : null;
      count(api, r);
      st.r = r;
      if (st.live) mark(st.live, r, st, what);
      // the frame drew its Result row before this answer's atoms were decoded: again, with them
      const fr = api.frame;
      if (fr && !fr.closed && !fr.busy) setTimeout(() => { if (!fr.closed && !fr.busy) { fr.updateResult(fr.current()); fr.updateGo(); } }, 0);
      return p;
    },
    params(api, live) {
      const fresh = !!live && live.el.querySelector(".bp-view").dataset.state === "fresh";
      const s = fresh ? st.result : null, host = api.ed && api.ed.structure, fr = api.frame;
      // a refused preview draws nothing: its bands go too
      if (st.cutShapes.length && fr.dlg.querySelector(".bld-field-refusal, .bld-refusals:not([hidden])")) { st.cut = null; drawCuts(st); }
      if (!rule || !host) return {};
      // This structure applies the preview's atoms: until a preview shows them it waits (Apply disabled)
      if (!s) return (fr.effective || fr.result) === "inplace" ? { inPlace: { op: "set_atoms", args: null, label: title }, blocked: true }
        : { inPlace: { op: "set_atoms", args: null, label: title } };
      const gone = new Set(removedOf(host, st.sel));
      const kept = host.numbers.map((_, i) => i).filter((i) => !gone.has(i));
      return { n: s.numbers.length,
        inPlace: { op: "set_atoms", args: { numbers: s.numbers, positions: s.cart, kept }, label: title } };
    },
  };
  /** The atoms the kind takes away (0-based). */
  function removedOf(host, sel) {
    if (rule === "all") return sel;
    return sel.filter((i) => (host.symbols || [])[i] === "H");
  }
  /** The counts of the last preview: removed, added (their indices in the result) and cut bonds. */
  function count(api, r) {
    const host = api.ed && api.ed.structure, n = r && (r.n || (st.result && st.result.numbers.length));
    if (!rule || !host || !n) { st.added = []; return; }
    st.removed = removedOf(host, st.sel).length;
    const kept = host.numbers.length - st.removed;
    st.added = n > kept ? Array.from({ length: n - kept }, (_, k) => kept + k) : [];
  }
  const fr = await openDialog(H, kind, opts);
  if (!fr || !fr.dlg) return fr;
  fr.dlg.dataset.panel = "builder_swap";
  st.dlg = fr.dlg;
  // the cut-bond bands are this panel's own shapes on the viewport: gone with the dialog or its document (the next
  // document's drawing paints the viewport, so a switch takes them off without a paint of its own)
  const clear = (paint) => { drawCuts({ cutShapes: st.cutShapes, cutLabels: st.cutLabels, cut: null }, paint); };
  const switched = () => clear(false);
  fr.dlg.addEventListener("close", () => clear(true), { once: true });
  document.addEventListener("mace-doc-switch", switched);
  fr.dlg.addEventListener("close", () => document.removeEventListener("mace-doc-switch", switched), { once: true });
  // This structure: the edit draws the viewport again, so the bands go before it (and before the frame's own paint
  // as it closes), not after the new drawing, which they would otherwise be removed from
  const apply = fr.applyInPlace.bind(fr);
  fr.applyInPlace = (p) => { clear(false); return apply(p); };
  const live = st.live = fr.dlg.__bp;
  if (live) {
    // a new drawing of the pane clears its shapes; the same answer drawn again (Reset view) gets its marks back
    const draw = live.draw.bind(live);
    live.draw = async (r) => { await draw(r); st.shapes = []; if (r === st.r) mark(live, r, st, what); };
    if (live.last && live.last === st.r) mark(live, st.r, st, what);
  }
  refusalUnderGroup(fr.params, kind);
  return fr;
}

/** The selection's cut bonds as the viewport draws them: [kept atom, selected atom] positions per bond, each
 * bond once (from the selected atom's own copy, not a periodic image); null while the viewport draws no bonds. */
function cutBonds(api, sel) {
  const sc = api.E && api.E.scene && api.E.scene(), d = sc && sc.display, pr = sc && sc.pairs;
  if (!d || !pr || !sel.length) return null;
  const inSel = new Set(sel), at = (k) => [d.cart[3 * k], d.cart[3 * k + 1], d.cart[3 * k + 2]], out = [];
  for (let q = 0; q < pr.length; q += 2) {
    let a = pr[q], b = pr[q + 1];
    if (inSel.has(d.base[a]) === inSel.has(d.base[b])) continue;
    if (inSel.has(d.base[b])) [a, b] = [b, a];
    if (!d.image[a]) out.push([at(b), at(a)]);
  }
  return out;
}

/** 3Dmol 2.5.5's Scene.__removeObject takes a not-yet-painted object out of the pending list by its index in the
 * scene's object list (3Dmol-min.js line 2, column 246999): it drops another pending object and keeps this one
 * (F456-53). MACE does not edit the vendored file: the method of the Scene class of `v` is replaced once by the same
 * steps with the object's own index in each list. False when the class has no such method or lists (a 3Dmol whose
 * internals differ: nothing is replaced). */
export function fixSceneRemoval(v) {
  const p = v && v.scene && v.scene.constructor && v.scene.constructor.prototype, sc = v && v.scene;
  if (!p || typeof p.__removeObject !== "function" || !sc
      || !["__objects", "__objectsAdded", "__objectsRemoved", "__lights"].every((k) => Array.isArray(sc[k]))) return false;
  if (p.__maceRemoval) return true;
  p.__removeObject = function removeObject(e) {
    let t = this.__lights.indexOf(e);
    if (t !== -1) this.__lights.splice(t, 1);
    else if ((t = this.__objects.indexOf(e)) !== -1) {
      this.__objects.splice(t, 1);
      this.__objectsRemoved.push(e);
      const k = this.__objectsAdded.indexOf(e);
      if (k !== -1) this.__objectsAdded.splice(k, 1);
    }
    for (let i = 0; i < e.children.length; i++) this.__removeObject(e.children[i]);
  };
  p.__maceRemoval = true;
  return true;
}

/** Each cut bond on the viewport: a band on the kept atom's side of the bond (the selection halo's --warning color, wider
 * than the bond sticks), and on it a scissors mark drawn in front of everything, so the cut shows from any camera even
 * where the bond is end-on or behind the halo; returns how many bonds are marked. The viewport paints when the marks
 * changed, unless `paint` is false. */
function drawCuts(st, paint = true) {
  const M = window.MACE, v = M && M.viewer && document.getElementById("viewer-main") ? M.viewer("viewer-main") : null;
  if (!v) return 0;
  fixSceneRemoval(v);
  // only the marks the viewport still holds: a new drawing of the viewport (an edit, another document) dropped the
  // others, and 3Dmol removes a shape by its slot, which a shape of the new drawing may hold by then
  const held = st.cutShapes.splice(0).filter((x) => v.shapes && v.shapes[x.shapePosition] === x);
  const heldLabels = st.cutLabels.splice(0).filter((x) => v.labels && v.labels.includes(x));
  held.forEach((x) => v.removeShape(x));
  heldLabels.forEach((x) => v.removeLabel(x));
  if (st.cut && st.cut.length) {
    const color = M.cssVar("--warning"), at = (a, b, f) => ({ x: a[0] + f * (b[0] - a[0]), y: a[1] + f * (b[1] - a[1]), z: a[2] + f * (b[2] - a[2]) });
    for (const [a, b] of st.cut) {
      st.cutShapes.push(v.addCylinder({ start: at(a, b, 0.2), end: at(a, b, 0.62), radius: 0.3, color, opacity: 0.75, fromCap: 1, toCap: 1 }));
      st.cutLabels.push(v.addLabel("✂", { position: at(a, b, 0.41), inFront: true, fontSize: 13, bold: true, fontColor: M.cssVar("--surface"),
        backgroundColor: color, backgroundOpacity: 0.95, borderThickness: 0, alignment: "center" }));
    }
  }
  if (paint && (held.length || heldLabels.length || st.cutShapes.length)) v.render();
  return st.cutShapes.length;
}

/** After each drawing of the pane: the new atoms highlighted (data-added lists them) and the counts' line. */
function mark(live, r, st, what) {
  const pane = live.el, ro = pane.querySelector(".bld-readout");
  pane.dataset.added = st.added.join(",");
  const old = ro && ro.querySelector(".bsw-counts");
  if (old) old.remove();
  if (!r || r.report !== undefined || !REMOVES[what]) return;
  const parts = [st.removed ? `${VERB[what]} ${plural(st.removed, "atom")}` : "", st.added.length ? `adds ${plural(st.added.length, "atom")}` : "",
    st.cut ? plural(st.cut.length, "cut bond") : ""].filter(Boolean);
  if (ro && parts.length) {
    const p = document.createElement("p");
    p.className = "bsw-counts";
    p.textContent = parts.join(" · ").replace(/^a/, "A");
    ro.appendChild(p);
  }
  const s = live.structure, M = window.MACE;
  if (pane.dataset.drawn !== "atoms" || !s || !M || !M.viewer) return;
  const v = M.viewer("bld-preview-gl");
  if (!v) return;
  st.shapes.splice(0).forEach((x) => v.removeShape(x));
  const color = M.cssVar("--success");
  for (const i of st.added) {
    const c = s.cart[i];
    if (c) st.shapes.push(v.addSphere({ center: { x: c[0], y: c[1], z: c[2] }, radius: s.symbols[i] === "H" ? 0.5 : 0.75, color, opacity: 0.45 }));
  }
  pane.dataset.marked = String(st.shapes.length);
  v.render();
}

/** R-frag-1 depends on the group's attachment points: placed under the shown group (or SMILES) field. */
function refusalUnderGroup(host, kind) {
  const at = ((kind.form && kind.form.fields) || []).find((f) => f.type === "atoms");
  if (!host || !at) return;
  const prefix = at.key.split(".")[0];
  const row = (k) => host.querySelector(`.sf-field[data-key="${CSS.escape(k)}"]`);
  new MutationObserver(() => {
    const from = row(at.key);
    const to = [`${prefix}.group`, `${prefix}.smiles`].map(row).find((x) => x && !x.hidden);
    if (!from || !to) return;
    from.querySelectorAll(".bld-field-refusal").forEach((p) => { if (CUT_REFUSAL.test(p.textContent)) to.appendChild(p); });
  }).observe(host, { childList: true, subtree: true });
}
