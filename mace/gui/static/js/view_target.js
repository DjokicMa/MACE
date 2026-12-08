/* The view a View command acts on, inside one page (the split window's right group is a page of its own: its
 * commands are forwarded there, groups.js).
 *
 * The document's own view (the structure view, a run's or a comparison's panes, the mode view, a volume view) is
 * the default. Every other 3D view the page makes with viewer(id) (app.js) is a target of its own: the Slab and
 * Builder previews, the Thermo player's frame, a Brillouin zone view. Such a view becomes current when it is
 * pointed at (a press) or focused, and stays current while it is shown, so a command chosen from the View menu or
 * the palette (which hold the focus when it runs) still acts on it; a press or a focus in the document's views (the
 * structure view's free part, its toolbar) makes the document's view current again. A view that is hidden or
 * removed is dropped.
 *
 * A view says what its Reset View and its cell are through `viewer.maceView` (set where it is made):
 *   {name, kind: "pane" | "player" | "zone", reset(), cell(), dialog, area}
 * where cell() is the cell the axis commands look along (a zone view's real cell, so a*, b*, c* are its axes)
 * reset() fits the view as it was first drawn, dialog selects the dialog it belongs to when it is not inside one,
 * and area is the view's own box when it holds more than the canvas (a press on its overlays points at it too). Without them Reset View fits what is drawn.
 * A view that also gives redraw() has a display state of its own (Show Unit Cell, Show Bonds, the labels, the style,
 * the display range, boundary atoms, polyhedra): the View menu's toggles change it and its checkmarks show it while the view is current; it is
 * never the document's (the structure view keeps its own), and it is dropped when the view's dialog closes.
 *
 * What these views need of the commands, and what every view but a single structure view needs (a run's panes, the
 * mode view, a volume view, a split window's second group), is js/lazy/view_own.js: loaded once, when the page first
 * makes a view other than the structure view (attach below) or opens the split window. Until it has loaded no view
 * is a target: its commands stay the document's or grayed (the Builder and Slab dialogs are modal; the player's and a
 * zone view's documents draw no structure). */
import { PANE } from "./groups.js";

const DOC_VIEWS = new Set(["viewer-main", "viewer-before", "viewer-after", "viewer-freq", "viewer-volume"]);
let last = null;

const viewers = () => { const M = window.MACE; return (M && M.state && M.state.viewers) || {}; };

function note(e) {
  const vs = viewers();
  const own = Object.keys(vs).find((id) => vs[id].maceView && vs[id].maceView.area && vs[id].maceView.area.contains(e.target));
  // a press inside the view's area (its canvas, or a hint or button over it) points at that view
  if (own) { last = own; return; }
  for (let el = e.target; el && el.nodeType === 1; el = el.parentElement) {
    if (el.id && vs[el.id]) { last = DOC_VIEWS.has(el.id) ? null : el.id; return; }
    if (el.id === "views") { last = null; return; }
  }
}

// in the capture phase: before 3Dmol's own handlers, and before a menu or the palette takes the focus
document.addEventListener("pointerdown", note, true);
document.addEventListener("focusin", note, true);

/** js/lazy/view_own.js once it has loaded (what install returned), else null. */
export let own = null;
let shell = null, loading = null;
/** Load js/lazy/view_own.js once and install it (window.__maceOwnHold: a promise a test holds the load with). */
export function ownReady() {
  if (!loading && shell) {
    loading = Promise.resolve(window.__maceOwnHold).then(() => shell.load())
      .then((m) => { own = own || m.install(shell.S(), shell.X()); return own; }, (e) => { loading = null; throw e; });
  }
  return loading || Promise.reject(new Error("the shell has not started"));
}
const want = () => { ownReady().catch(() => { /* the next view asks again */ }); };
/** The shell's API, its own view helpers and its loader (shell.js). */
export function host(S, X, load) { shell = { S, X, load }; }
// the split window: its second group (this page's other half, or the right group's own page)
if (PANE) document.addEventListener("mace-doc-switch", want, { once: true });
else {
  const eg = document.getElementById("editor-groups");
  const mo = eg && new MutationObserver(() => { if (eg.classList.contains("is-split")) { mo.disconnect(); want(); } });
  if (mo) mo.observe(eg, { attributes: true, attributeFilter: ["class"] });
}

/* Every 3D view takes the keyboard focus on a primary press, shown by a ring (.vp-focus, app.css): 3Dmol cancels the
 * mousedown on its canvas, so a tabindex alone left the focus where it was and the view's keys did nothing after a
 * click. The structure view's own pointer (viewport/pointer.js) focuses its frame, which carries the class.
 * app.js pivotMark calls this for each view it makes. */
const VIEW_NAMES = { "viewer-before": "Run view", "viewer-after": "Selected step", "viewer-slab-preview": "Slab preview",
  "bld-preview-gl": "Builder preview", "thm-view-gl": "Frame view" };
function attach(el, ownPointer) {
  if (ownPointer) { (el.closest(".viewer-wrap") || el).classList.add("vp-focus"); return; }
  want();
  el.classList.add("vp-focus");
  if (!el.hasAttribute("tabindex")) el.tabIndex = 0;
  el.setAttribute("role", "application");
  if (!el.hasAttribute("aria-label")) el.setAttribute("aria-label", VIEW_NAMES[el.id] || "3D view");
  el.addEventListener("pointerdown", (e) => { if (e.button === 0 && document.activeElement !== el) el.focus({ preventScroll: true }); }, true);
}
if (window.MACE) Object.assign(window.MACE, { onView: attach, ownReady });

/** The current target: {id, viewer, el, kind, name, reset, cell} and its display state (js/lazy/view_own.js), or
 * null for the document's view. */
export function current() {
  if (!last || !own) return null;
  const v = viewers()[last], el = document.getElementById(last);
  if (!v || !el || !el.isConnected || !el.getClientRects().length) {
    // hidden with its dialog while another document is shown: no longer in use, its display state kept for its return
    const o = v && v.maceView, dl = o && el && (o.dialog ? document.querySelector(o.dialog) : el.closest("dialog"));
    if (o && !(dl && dl.open && dl.hidden)) o.display = null;
    last = null; return null;
  }
  const o = v.maceView || {};
  return own.target({ id: last, viewer: v, el, kind: o.kind || "pane", name: o.name || el.getAttribute("aria-label") || "the preview",
    reset: () => { if (o.reset) o.reset(); else { v.zoomTo(); v.render(); } }, cell: () => (o.cell ? o.cell() : null) }, v, o);
}
/** The context's terms (shell.js ctxHere): the target's kind; the focus in a view of its own (.vp-focus). */
export function ctx(ae, d) {
  const t = current(), o = { viewTarget: t ? t.kind : "" };
  if (ae && ae.closest && ae.closest(".vp-focus")) o.viewportFocus = true;
  return own ? own.ctx(o, d) : o;
}
/** A View key reaches a preview inside a modal dialog while that preview has the focus (shell.js onKeydown: c its
 * context, cmd the key's command). */
export function inView(c, cmd) { const t = c.dialogOpen && cmd.category === "View" && current(); return !!t && t.el.contains(document.activeElement); }
/** Open Context Menu chosen from a menu or the palette (the focus is on neither a row nor a view): the menu of the view
 * in use, at its middle, once the menu or palette that ran it has given the focus back; the view takes the focus
 * first, so Esc returns it there. */
export function viewMenu(v, open) {
  const cv = v && v.getCanvas && v.getCanvas(), r = cv && cv.getBoundingClientRect();
  if (!r || !r.width || !r.height) return false;
  setTimeout(() => { const f = cv.closest(".vp-focus") || cv; try { f.focus({ preventScroll: true }); } catch (e) { /* not focusable */ }
    open(null, r.left + r.width / 2, r.top + r.height / 2); }, 0);
  return true;
}

/** The middle a view turns about for Center Rotation on Unit Cell: the cell's center when there is one, else the
 * middle of what is drawn (a molecule's atoms). */
export function middleOf(v, cell, origin = [0, 0, 0]) {
  if (cell) return [0, 1, 2].map((k) => origin[k] + (cell[0][k] + cell[1][k] + cell[2][k]) / 2);
  let atoms = [];
  try { atoms = v.getModel() ? v.getModel().selectedAtoms({}) : []; } catch (e) { atoms = []; }
  if (!atoms.length) return null;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const a of atoms) [a.x, a.y, a.z].forEach((x, k) => { lo[k] = Math.min(lo[k], x); hi[k] = Math.max(hi[k], x); });
  return lo.map((x, k) => (x + hi[k]) / 2);
}

/** Turn a view about a point, zoom and orientation kept (3Dmol turns about the negated translation). */
export function pivotAt(v, p) {
  if (!v || !p) return false;
  const view = v.getView();
  v.setView([-p[0], -p[1], -p[2], ...view.slice(3)]);
  v.render();
  if (v.flashPivot) v.flashPivot();
  return true;
}
