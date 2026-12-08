/* Shared by the lazy modules: their stylesheet loads with them, once. */
import { bindSplitter } from "../splitter.js";

const loaded = new Map();
export function loadCss(base, rel) {
  const href = new URL(rel, base).href;
  if (!loaded.has(href)) {
    loaded.set(href, new Promise((resolve) => {
      const l = document.createElement("link");
      l.rel = "stylesheet"; l.href = href;
      l.onload = () => resolve(); l.onerror = () => resolve();
      document.head.appendChild(l);
    }));
  }
  return loaded.get(href);
}

/** A non-modal panel (spec §2.5: the viewport stays usable): a <dialog>
 * opened with show(), header, body and footer; Esc or Close closes it, and
 * focus goes back to where it was. Opening it again reuses it. A resizable
 * one has a handle on its left edge (its width is kept while the page is open). */
export function panel(H, { id, title, body, foot = "", onClose = null, wide = false, resizable = false }) {
  let d = document.getElementById(id);
  const opener = document.activeElement;
  if (d && d.open) d.close();
  // one side panel at a time (U-179): opening one closes the one that is open; its own close runs as usual,
  // except that the focus stays with the new panel; a Builder, Slab or Supercell dialog holding a preview stays (placed beside it below)
  for (const o of document.querySelectorAll("dialog.dlg-panel[open]")) if (o.id !== id && (id.startsWith("builder-") || !o.classList.contains("builder-dialog"))) { o.__replaced = true; o.close(); }
  if (!d) {
    d = document.createElement("dialog");
    d.id = id;
    document.body.appendChild(d);
  }
  d.className = "dlg dlg-panel" + (wide ? " wide" : "");
  d.setAttribute("aria-label", title);
  d.innerHTML = `<div class="dlg-head"><h2></h2><button class="icon-btn sm" data-close aria-label="Close">${H.icon("x")}</button></div>
    <div class="dlg-body"></div>${foot ? `<div class="dlg-foot">${foot}</div>` : ""}`;
  d.querySelector("h2").textContent = title;
  const b = d.querySelector(".dlg-body");
  if (typeof body === "string") b.innerHTML = body; else b.appendChild(body);
  // the "close" event comes a task later: a close by the panel's own button or
  // Esc runs onClose at once, so what the panel owns (a preview in the
  // viewport) goes in the same frame as the panel
  let shut = false;
  d.__replaced = false;
  const closed = () => {
    if (shut) return;
    shut = true;
    if (onClose) onClose();
    if (!d.__replaced && opener && opener.focus && opener.isConnected) opener.focus();
  };
  const closeNow = () => { d.close(); closed(); };
  d.querySelector("[data-close]").addEventListener("click", closeNow);
  dragByHead(d);
  if (resizable) resizeByEdge(d);
  d.onkeydown = (e) => { if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeNow(); } };
  d.addEventListener("close", closed, { once: true });
  H.overlayOpening();
  d.show();
  keepInside(d);
  // beside a preview's dialog that stays (never dragged here): its left, right, below or above, or below the preview; else
  // in the widest free strip left or right of the dialog and its previews, as wide as the strip (at least 280 px), at the
  // dialog's top; never on the dialog or its preview pane
  if (!placed.has(id)) Object.assign(d.style, { width: "", left: "", top: "", right: "" });     // placed afresh at each opening
  const beside = () => {
    const bd = !placed.has(id) && !id.startsWith("builder-") && [...document.querySelectorAll("dialog.builder-dialog[open]")].find((e) => e.getClientRects().length), pr = d.__pr = d.getBoundingClientRect(), keep = bd ? [bd, ...document.querySelectorAll(".preview-pane")].filter((e) => e.getClientRects().length).map((e) => e.getBoundingClientRect()) : [], r = keep[0];
    const at = bd && [[r.left - pr.width - 12, r.top], [r.right + 12, r.top], [r.left, r.bottom + 12], [r.left, r.top - pr.height - 12], [r.left, Math.max(...keep.map((k) => k.bottom)) + 12]].find(([x, y]) => x >= 0 && y >= 0 && x + pr.width <= innerWidth && y + pr.height <= innerHeight && keep.every((k) => x >= k.right || x + pr.width <= k.left || y >= k.bottom || y + pr.height <= k.top));
    const L = bd && Math.min(...keep.map((k) => k.left)) - 20, R = bd && innerWidth - Math.max(...keep.map((k) => k.right)) - 20, sw = Math.max(L, R);
    if (at) place(d, at[0], at[1]);
    else if (bd && sw >= 280) { d.style.width = sw / zoomOf(d) + "px"; place(d, L >= R ? 8 : innerWidth - 8 - sw, Math.min(...keep.map((k) => k.top))); }
    else if (bd) { const t = bd.querySelector("h2"), p = document.createElement("p"); p.className = "note dlg-replaced"; p.textContent = `${t ? t.textContent.trim() : "The dialog"} closed: no room beside it at this window size`;
      d.querySelector(".dlg-body").prepend(p); bd.__replaced = true; bd.close(); }     // no place free of it: the old rule (U-179)
    return !!bd && bd.open;
  };
  // and when its size differs afterwards from the size it was placed with (its own stylesheet, a result, its left edge,
  // the width of its last opening still in effect for a frame or two): placed beside again while never dragged, else
  // kept inside the window
  d.__besideN = 0; d.__beside = beside() ? beside : null; d.addEventListener("close", () => { d.__beside = null; }, { once: true });
  if (!d.__inside && typeof ResizeObserver === "function") { d.__inside = new ResizeObserver(() => { const b = d.getBoundingClientRect(), p = d.__pr;
    if (d.__beside && d.open && !placed.has(d.id)) { if (p && Math.abs(b.width - p.width) + Math.abs(b.height - p.height) > 1 && d.__besideN++ < 8) d.__beside(); } else keepInside(d); }); d.__inside.observe(d); }
  const first = d.querySelector(".dlg-body :is(input, select, textarea)");
  if (first) { first.focus(); if (first.select) first.select(); }
  return d;
}

/** Drag a floating panel by its header (it stays inside the window); the
 * place is kept while the page is open, so reopening finds it there. The
 * pointer and the place are window px; a panel's own left, top and width are
 * its zoomed px (the UI scale, window.maceZoom): divided by its zoom. */
const placed = new Map();
const zoomOf = (d) => (window.maceZoom ? window.maceZoom.of(d) : 1);
function place(d, x, y) {
  const z = zoomOf(d);
  Object.assign(d.style, { left: x / z + "px", top: y / z + "px", right: "auto" });
}
function dragByHead(d) {
  const head = d.querySelector(".dlg-head");
  const at = placed.get(d.id);
  if (at) place(d, Math.max(0, Math.min(at[0], innerWidth - 240)), Math.max(0, Math.min(at[1], innerHeight - 120)));
  head.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || e.target.closest("button")) return;
    const r = d.getBoundingClientRect(), dx = e.clientX - r.left, dy = e.clientY - r.top;
    head.setPointerCapture(e.pointerId);
    const move = (ev) => {
      const x = Math.min(Math.max(0, ev.clientX - dx), innerWidth - r.width), y = Math.min(Math.max(0, ev.clientY - dy), innerHeight - 40);
      place(d, x, y);
      placed.set(d.id, [x, y]);
    };
    const up = () => { head.removeEventListener("pointermove", move); head.removeEventListener("pointerup", up); head.removeEventListener("pointercancel", up); };
    head.addEventListener("pointermove", move);
    head.addEventListener("pointerup", up);
    head.addEventListener("pointercancel", up);
    e.preventDefault();
  });
}

/** A panel dragged somewhere stays whole inside the window: when it opens
 * (the window may be narrower, or the panel wider, than when it was placed)
 * and when the window is resized. One anchored to the right edge (never
 * dragged) is inside by its CSS. */
function keepInside(d) {
  if (!d.open || !d.style.left) return;
  const r = d.getBoundingClientRect();
  const x = Math.max(0, Math.min(r.left, innerWidth - r.width)), y = Math.max(0, Math.min(r.top, innerHeight - 40));
  if (Math.abs(x - r.left) < 0.5 && Math.abs(y - r.top) < 0.5) return;
  place(d, x, y);
  if (placed.has(d.id)) placed.set(d.id, [x, y]);      // a dragged panel's place; one never dragged is placed at each opening
}
if (typeof window !== "undefined") window.addEventListener("resize", () => document.querySelectorAll("dialog.dlg-panel[open]").forEach(keepInside));

/** The width of a wide panel, from a handle on its left edge (the splitters'
 * pointer, double-click and arrow keys): it grows to the left, over the
 * Inspector and then the view, and stays inside the window. Double-click
 * goes back to the panel's own width. */
const sized = new Map();
function resizeByEdge(d) {
  const edge = document.createElement("div");
  edge.className = "dlg-edge";
  edge.tabIndex = 0;
  edge.setAttribute("role", "separator");
  edge.setAttribute("aria-orientation", "vertical");
  edge.setAttribute("aria-label", "Panel width");
  edge.title = "Drag to resize the panel; double-click for its own width";
  d.appendChild(edge);
  // the panel's own px (its zoomed px, as its CSS width): the window's px divided by its zoom
  const max = () => Math.max(320, (innerWidth - 32) / zoomOf(d));
  const apply = (w) => {
    const r = d.getBoundingClientRect();
    if (w === null) d.style.width = ""; else d.style.width = w + "px";
    // a dragged panel keeps its right edge where it was (the handle is on the left)
    if (d.style.left) Object.assign(d.style, { left: Math.max(0, r.right - d.getBoundingClientRect().width) / zoomOf(d) + "px" });
  };
  if (sized.has(d.id)) apply(Math.min(sized.get(d.id), max()));
  bindSplitter(edge, { axis: "x", sign: -1, min: () => 320, max, value: () => d.getBoundingClientRect().width / zoomOf(d), zoom: () => zoomOf(d),
    set: (w) => { apply(w); sized.set(d.id, w); }, commit: () => keepInside(d),
    reset: () => { apply(null); sized.delete(d.id); keepInside(d); } });
}
