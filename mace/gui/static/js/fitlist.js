/* A menu's list inside the window (round 403). A browser draws a <select>'s open list as wide as its longest entry,
 * from the menu's left edge, and leaves it to the desktop to keep that list on the monitor; where the browser does
 * not know where its window is (a Wayland desktop), a menu at the window's right edge (Setup's Optimization type,
 * "6 - INTREDUN (cell and atoms, in redundant internal coordinates)") opens past the window and the monitor.
 *
 * The rule, for every single-choice menu of the page: when its list, drawn from the menu's left edge, would not fit
 * inside the window, the menu opens this list instead: drawn in the page under (or above) the menu, never wider than
 * the space from the pane's left edge to the menu's right edge (and the window), its long entries wrapped, the chosen
 * one marked, a disabled one grayed with its reason as its title, a group's name as a caption. Choosing an entry sets
 * the menu and fires its input and change events, as the browser's list does. Arrow keys, Home, End, Enter, Space,
 * Escape and Tab work as in the browser's list; a click outside, a scroll, a resize or the menu's own change closes
 * it. A closed menu whose choice is longer than the menu ends it with an ellipsis (its full text: the open list). A menu whose list fits keeps the browser's list. Only a person's own click or key opens it (isTrusted): a
 * script's or a WebDriver's option pick sets the menu as before.
 *
 * The pane may draw its form again while the list is open (a run's answer): a menu taken out of the page closes its
 * list, as the browser's list closes.
 *
 *   window.__maceFitList: { open: the open list's element or null, sel: its menu, needs(select): true when the menu
 *   opens this list }
 */
import { esc, place, overlayHost } from "./ui.js";

const MARGIN = 4;          // px kept free at the window's edge
const ARROW = 28;          // the browser's arrow and its list's own padding, px
const STYLE = `
select { text-overflow: ellipsis; }
.menu.fit-list { min-width: 0; max-width: none; overflow-x: hidden; }
.fit-list .fit-opt { display: grid; grid-template-columns: 14px minmax(0, 1fr); align-items: start; gap: var(--s-2);
  width: 100%; padding: 3px var(--s-2); border: 0; border-radius: var(--r-md); background: none; color: inherit; font: inherit;
  font-size: var(--fs-sm); line-height: 1.35; text-align: left; white-space: normal; overflow-wrap: anywhere; cursor: default; }
.fit-list .fit-opt:is(:hover, .active):not([aria-disabled="true"]) { background: var(--accent-soft); outline: none; }
.fit-list .fit-opt:focus-visible { outline: 2px solid var(--focus); outline-offset: -2px; }
.fit-list .fit-opt[aria-disabled="true"] { color: var(--text-3); }
.fit-list .fit-opt .fit-tick { visibility: hidden; color: var(--accent); }
.fit-list .fit-opt[aria-selected="true"] .fit-tick { visibility: visible; }
.fit-list .fit-group { padding: 4px var(--s-2) 2px; font-size: var(--fs-xs); font-weight: 600; color: var(--text-2); }
`;

let cur = null;            // { sel, box }
let watch = null;          // while a list is open: closes it when its menu leaves the page
let canvas = null;

const zoomOf = (el) => (window.maceZoom ? window.maceZoom.of(el) : 1);
const scope = (sel) => sel instanceof HTMLSelectElement && !sel.multiple && !(sel.size > 1) && !sel.disabled && !sel.closest(".fit-list");

/** The width, in screen px, of the list the browser would draw for sel: its longest entry (a group's name too) */
function listWidth(sel) {
  canvas = canvas || document.createElement("canvas");
  const g = canvas.getContext("2d"), cs = getComputedStyle(sel);
  g.font = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
  let w = 0;
  for (const o of sel.querySelectorAll("option, optgroup")) {
    const t = o.tagName === "OPTGROUP" ? o.label : o.textContent;
    w = Math.max(w, g.measureText(t || "").width + (o.tagName === "OPTION" && o.parentElement.tagName === "OPTGROUP" ? 16 : 0));
  }
  return (w + (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0) + ARROW) * zoomOf(sel);
}

/** True when sel's list, drawn from its left edge, would run past the window */
export function needs(sel) {
  if (!scope(sel)) return false;
  const r = sel.getBoundingClientRect();
  return r.left + Math.max(r.width, listWidth(sel)) > document.documentElement.clientWidth - MARGIN;
}

/** The left edge, in screen px, of the pane the menu sits in (its nearest box that clips or scrolls sideways) */
function paneLeft(sel) {
  for (let e = sel.parentElement; e && e !== document.body; e = e.parentElement) {
    if (e.tagName === "DIALOG" || /(auto|scroll|hidden|clip)/.test(getComputedStyle(e).overflowX)) {
      const r = e.getBoundingClientRect();
      return r.left + (e.clientLeft || 0) * zoomOf(e);
    }
  }
  return 0;
}

function rows(box) { return [...box.querySelectorAll(".fit-opt")]; }
const usable = (b) => b.getAttribute("aria-disabled") !== "true";

function activate(box, b) {
  rows(box).forEach((x) => x.classList.toggle("active", x === b));
  if (b) { b.focus({ preventScroll: true }); b.scrollIntoView({ block: "nearest" }); }
}

export function close(refocus) {
  if (!cur) return;
  const { sel, box } = cur;
  cur = null;
  if (watch) { watch.disconnect(); watch = null; }
  box.remove();
  sel.removeAttribute("aria-expanded");
  if (refocus && sel.isConnected) sel.focus({ preventScroll: true });
}

function choose(i) {
  if (!cur) return;
  const { sel } = cur;
  const changed = sel.selectedIndex !== i;
  close(true);
  if (!changed) return;
  sel.selectedIndex = i;
  sel.dispatchEvent(new Event("input", { bubbles: true }));
  sel.dispatchEvent(new Event("change", { bubbles: true }));
}

function open(sel) {
  close(false);
  const host = overlayHost(), box = document.createElement("div");
  box.className = "menu fit-list";
  box.setAttribute("role", "listbox");
  box.setAttribute("aria-label", sel.getAttribute("aria-label") || (sel.labels && sel.labels[0] && sel.labels[0].textContent.trim()) || "Choices");
  let html = "", i = 0;
  const entry = (o) => {
    const k = i++;
    const off = o.disabled, on = o.selected;
    return `<button type="button" class="fit-opt" role="option" tabindex="-1" data-i="${k}" aria-selected="${on}"`
      + `${off ? ' aria-disabled="true"' : ""}${o.title ? ` title="${esc(o.title)}"` : ""}><span class="fit-tick" aria-hidden="true">✓</span>`
      + `<span class="fit-lbl">${esc(o.textContent)}</span></button>`;
  };
  for (const c of sel.children) {
    if (c.tagName === "OPTGROUP") {
      html += `<div class="fit-group" role="presentation">${esc(c.label)}</div>`;
      for (const o of c.children) if (o.tagName === "OPTION") html += entry(o);
    } else if (c.tagName === "OPTION") html += entry(c);
  }
  // the option indexes in document order are the select's own (options: options of optgroups included)
  box.innerHTML = html;
  host.appendChild(box);
  // as wide as the menu, the longest entry wants, the pane from its left edge to the menu's right edge allows
  const r = sel.getBoundingClientRect(), z = zoomOf(box) || 1, W = document.documentElement.clientWidth;
  const room = Math.max(r.width, Math.min(r.right, W - MARGIN) - Math.max(paneLeft(sel), MARGIN));
  const w = Math.min(Math.max(r.width, listWidth(sel)), room);
  box.style.width = `${w / z}px`;
  box.style.maxHeight = `${Math.max(120, innerHeight - 2 * MARGIN) / z}px`;
  place(box, { left: Math.min(r.right, W - MARGIN) - w, right: r.right, top: r.top, bottom: r.bottom }, "bottom", 2);
  cur = { sel, box };
  sel.setAttribute("aria-expanded", "true");
  watch = new MutationObserver(() => { if (cur && !cur.sel.isConnected) close(false); });
  watch.observe(document.body, { childList: true, subtree: true });
  box.addEventListener("pointerdown", (e) => e.preventDefault());       // the menu keeps the focus until a pick
  box.addEventListener("click", (e) => {
    const b = e.target.closest(".fit-opt");
    if (b && usable(b)) choose(Number(b.dataset.i));
  });
  const at = rows(box).find((b) => b.getAttribute("aria-selected") === "true") || rows(box).find(usable);
  activate(box, at);
}

function key(e) {
  if (!cur) return;
  const all = rows(cur.box), ok = all.filter(usable);
  const now = all.find((b) => b.classList.contains("active"));
  const k = ok.indexOf(now);
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    const n = e.key === "ArrowDown" ? Math.min(ok.length - 1, k + 1) : Math.max(0, k < 0 ? 0 : k - 1);
    activate(cur.box, ok[n]);
  } else if (e.key === "Home" || e.key === "End") {
    activate(cur.box, e.key === "Home" ? ok[0] : ok[ok.length - 1]);
  } else if (e.key === "Enter" || e.key === " ") {
    if (now && usable(now)) choose(Number(now.dataset.i)); else close(true);
  } else if (e.key === "Escape") {
    close(true);
  } else if (e.key === "Tab") {
    close(true);
    return;
  } else return;
  e.preventDefault();
  e.stopPropagation();
}

const OPENERS = new Set(["F4", " ", "Enter"]);

function install() {
  if (window.__maceFitList) return;
  window.__maceFitList = { get open() { return cur ? cur.box : null; }, get sel() { return cur ? cur.sel : null; }, needs };
  const st = document.createElement("style");
  st.id = "fit-list-style";
  st.textContent = STYLE;
  document.head.appendChild(st);
  document.addEventListener("mousedown", (e) => {
    const sel = e.target;
    if (cur && !cur.box.contains(sel)) {
      const same = cur.sel === sel;
      close(false);
      if (same && e.isTrusted && e.button === 0) { e.preventDefault(); return; }     // a second click shuts it
    }
    if (!e.isTrusted || e.button !== 0 || !scope(sel) || !needs(sel)) return;
    e.preventDefault();
    sel.focus({ preventScroll: true });
    open(sel);
  }, true);
  document.addEventListener("keydown", (e) => {
    if (cur && e.target.nodeType === 1 && cur.box.contains(e.target)) { key(e); return; }
    const sel = e.target;
    if (!e.isTrusted || !scope(sel) || cur) return;
    const opener = OPENERS.has(e.key) || ((e.key === "ArrowDown" || e.key === "ArrowUp") && e.altKey);
    if (!opener || !needs(sel)) return;
    e.preventDefault();
    open(sel);
  }, true);
  const shut = (e) => { if (cur && !(e && e.target && e.target.nodeType === 1 && cur.box.contains(e.target))) close(false); };
  document.addEventListener("scroll", shut, true);
  window.addEventListener("resize", () => shut(), true);
  window.addEventListener("blur", () => shut());
  document.addEventListener("change", (e) => { if (cur && e.target === cur.sel) close(false); }, true);
  document.addEventListener("focusin", (e) => { if (cur && e.target !== cur.sel && !cur.box.contains(e.target)) close(false); }, true);
}

install();
