/* Small UI pieces shared by the shell: icons, toasts, tooltips, placement,
 * dialogs. Vanilla DOM, light DOM, tokens cascade. */
import { registry, shortcutOf, laterReason } from "./commands.js";
import * as notifications from "./notifications.js";

export const $ = (s, el = document) => el.querySelector(s);
export const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

const V = document.querySelector('script[src*="/js/shell.js"]').getAttribute("src").split("/")[1];
export const asset = (name) => `static/${V}/${name}`;
const MACE_ICONS = new Set(["unit-cell", "supercell", "slab", "view-a", "view-b", "view-c", "symmetry", "wyckoff",
  "polyhedron", "add-atom", "replace-atom", "bonds", "boundary", "axes", "projection", "labels"]);
export function icon(name, cls = "i") {
  if (!name) return `<svg class="${cls}" aria-hidden="true"></svg>`;
  const sheet = MACE_ICONS.has(name) ? "mace-icons.svg" : "lucide.svg";
  return `<svg class="${cls}" aria-hidden="true"><use href="${asset("icons/" + sheet)}#${name}"/></svg>`;
}

/* ---------------------------------------------------------------- toasts */
/* Plan E13: info and success close after Settings › notifications.infoSeconds
 * (6 s, or the action's own ms; paused while hovered or focused); errors and
 * warnings stay until the user closes them or uses their action (1.1.6's rule;
 * WCAG 2.2.1: no time limit on an error's way to its action). An action without a label is only
 * timing: it gets no button. The same text and kind while shown counts up ("×3") instead of
 * stacking; more than three shown fold the oldest into "+N more", which opens
 * the history. Every toast is recorded (notifications.js), so closing one
 * loses nothing: Problems › All Notifications lists them. */
const TOAST_ICON = { info: "info", success: "circle-check", warning: "triangle-alert", error: "circle-alert" };
const VISIBLE = 3;
let infoSeconds = () => 6;
let openHistory = () => {};
/** The shell wires the timing setting and the history view in. */
export function configureToasts(opts) {
  if (opts.infoSeconds) infoSeconds = opts.infoSeconds;
  if (opts.openHistory) openHistory = opts.openHistory;
}
function removeToast(el) {
  if (!el || !el.isConnected) return;
  clearTimeout(el._timer);
  el.remove();
  layoutToasts();
}
function layoutToasts() {
  const host = $("#toasts");
  if (!host) return;
  const shown = $$(".toast2", host);
  const hidden = shown.length - VISIBLE;
  shown.forEach((el, k) => { el.hidden = k < hidden; });
  let more = $(".toast-more", host);
  if (hidden > 0) {
    if (!more) {
      more = document.createElement("button");
      more.className = "toast-more";
      more.addEventListener("click", () => openHistory());
      host.prepend(more);
    }
    more.textContent = `+${hidden} more`;
  } else if (more) more.remove();
  let all = $(".toast-dismiss-all", host);
  if (shown.length >= 2) {
    if (!all) {
      all = document.createElement("button");
      all.className = "toast-dismiss-all";
      all.textContent = "Dismiss All";
      all.addEventListener("click", () => { $$(".toast2", host).forEach((t) => { clearTimeout(t._timer); t.remove(); }); layoutToasts(); });
      host.appendChild(all);
    } else host.appendChild(all);           // stays last
  } else if (all) all.remove();
}
function armToast(el, ms) {
  let left = ms, t0 = 0;
  const arm = () => { clearTimeout(el._timer); t0 = Date.now(); el._timer = setTimeout(() => removeToast(el), left); };
  const pause = () => { clearTimeout(el._timer); left = Math.max(500, left - (Date.now() - t0)); };
  el._rearm = (fresh) => { left = fresh; if (!el.matches(":hover") && !el.contains(document.activeElement)) arm(); };
  el.addEventListener("mouseenter", pause);
  el.addEventListener("mouseleave", arm);
  el.addEventListener("focusin", pause);
  el.addEventListener("focusout", (e) => { if (!el.contains(e.relatedTarget)) arm(); });
  arm();
}
export function toast(message, kind = "info", action = null) {
  kind = TOAST_ICON[kind] ? kind : "info";
  notifications.record(message, kind, action);
  const host = $("#toasts");
  const key = `${kind}\u0000${message}`;
  const dup = $$(".toast2", host).find((t) => t._key === key);
  if (dup) {
    dup._count = (dup._count || 1) + 1;
    $(".count", dup).textContent = `×${dup._count}`;
    host.insertBefore(dup, $(".toast-dismiss-all", host));    // the newest goes to the bottom
    if (dup._rearm) dup._rearm((action && action.ms) || infoSeconds() * 1000);
    layoutToasts();
    return dup;
  }
  const el = document.createElement("div");
  el.className = `toast2 ${kind}`;
  el._key = key;
  el.tabIndex = -1;
  el.setAttribute("role", kind === "error" ? "alert" : "status");
  el.innerHTML = `${icon(TOAST_ICON[kind] || "info")}<div class="msg"></div><div class="acts"><span class="count"></span></div>`;
  $(".msg", el).textContent = message;
  for (const a of action ? [action, action.extra].filter((x) => x && x.label) : []) {
    const b = document.createElement("button");
    b.textContent = a.label;
    b.addEventListener("click", () => { a.run(); removeToast(el); });
    $(".acts", el).insertBefore(b, $(".count", el));
    el.classList.add("has-action");
  }
  const close = document.createElement("button");
  close.className = "toast-close";
  close.setAttribute("aria-label", "Dismiss");
  close.innerHTML = icon("x");
  close.addEventListener("click", () => removeToast(el));
  $(".acts", el).appendChild(close);
  el.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.stopPropagation(); removeToast(el); } });
  host.insertBefore(el, $(".toast-dismiss-all", host));
  // only an info or success notice closes by itself (1.1.6's rule): errors and warnings wait for the user
  if (kind === "info" || kind === "success") armToast(el, (action && action.ms) || infoSeconds() * 1000);
  layoutToasts();
  return el;
}
/* ---------------------------------------------------------------- placement */
/** Where a menu or popover goes, positioned fixed with place(): the overlay
 * layer at the end of <body>, outside every panel, so no panel's overflow
 * clips it and no panel's stacking context covers it (the z-index scale in
 * tokens.css orders it; shell.css gives it the UI scale's zoom); or, while a modal dialog is open, that dialog: the
 * browser draws it above the whole page and makes the rest inert, so a menu
 * opened from it must live inside it to show and take clicks. */
export function overlayHost() {
  const modal = $$("dialog[open]").reverse().find((d) => d.matches(":modal"));
  if (modal) return modal;
  let layer = document.getElementById("overlay-layer");
  if (!layer) {
    layer = document.createElement("div");
    layer.id = "overlay-layer";
    document.body.appendChild(layer);
  }
  return layer;
}

/** Put a floating element next to an anchor rect (screen px, a getBoundingClientRect()),
 * flipping and shifting to stay on screen. The overlay layer carries the UI scale's zoom:
 * the element's left and top, its size, the gap and the margins are its own px, so the
 * rect and the window are divided by that zoom. */
export function place(el, rect, side = "bottom", gap = 4) {
  const z = window.maceZoom ? window.maceZoom.of(el) : 1;
  const w = el.offsetWidth, h = el.offsetHeight, W = innerWidth / z, H = innerHeight / z;
  rect = { left: rect.left / z, right: rect.right / z, top: rect.top / z, bottom: rect.bottom / z };
  let x, y;
  if (side === "right") { x = rect.right + gap; y = rect.top; if (x + w > W - 4) x = rect.left - w - gap; }
  else if (side === "top") { x = rect.left; y = rect.top - h - gap; if (y < 4) y = rect.bottom + gap; }
  else { x = rect.left; y = rect.bottom + gap; if (y + h > H - 4) y = Math.max(4, rect.top - h - gap); }
  x = Math.min(Math.max(4, x), W - w - 4);
  y = Math.min(Math.max(4, y), H - h - 4);
  el.style.left = x + "px"; el.style.top = y + "px";
}

/* ---------------------------------------------------------------- tooltips */
/* [data-cmd] buttons get "Title  Shortcut" from the registry; [data-tip] any text.
 * 500 ms on hover (0 once one is showing), at once on keyboard focus. */
let tipTimer = 0, tipFor = null, tipShownAt = 0;
export function tooltipText(el) {
  const id = el.dataset.cmd;
  if (id && registry.has(id)) {
    const c = registry.get(id);
    return { title: c.tipTitle ? c.tipTitle() : c.title, keys: shortcutOf(id),
      desc: c.later ? laterReason(c) : (c.desc || (el.getAttribute("aria-disabled") === "true" ? el.dataset.reason || "" : "")) };
  }
  // a split button names its commands and keys from the registry, read now (a rebinding shows at once)
  if (el.dataset.tipGroup) {
    const ids = el.dataset.tipGroup.split(",").filter((x) => registry.has(x));
    const keys = ids.map((x) => shortcutOf(x)).filter(Boolean);
    const names = ids.map((x) => { const c = registry.get(x); return typeof c.menuTitle === "string" ? c.menuTitle : c.title; });
    return { title: el.dataset.tip, keys: keys.slice(0, 3).join(" / "),
      desc: ids.map((x, k) => `${names[k]}${shortcutOf(x) ? " " + shortcutOf(x) : ""}`).join(", ") };
  }
  if (el.dataset.tipCmd) return { title: el.dataset.tip, keys: shortcutOf(el.dataset.tipCmd), desc: el.dataset.desc || "" };
  return { title: el.dataset.tip, keys: "", desc: el.dataset.desc || "" };
}
function showTip(el) {
  const tip = $("#tooltip");
  const t = tooltipText(el);
  if (!t.title) return;
  tip.innerHTML = `<span><span class="tip-title"></span>${t.desc ? '<span class="tip-desc"></span>' : ""}</span>` +
    (t.keys ? `<kbd>${esc(t.keys)}</kbd>` : "");
  $(".tip-title", tip).textContent = t.title;
  if (t.desc) $(".tip-desc", tip).textContent = t.desc;
  tip.hidden = false;
  place(tip, el.getBoundingClientRect(), el.closest(".activity") ? "right" : "bottom", 6);
  tipFor = el; tipShownAt = performance.now();
}
/** A menu, dialog or palette is about to open: tooltips and open menus go. */
export function overlayOpening() { hideTip(); document.dispatchEvent(new Event("mace-overlay")); }
export function hideTip() { clearTimeout(tipTimer); $("#tooltip").hidden = true; tipFor = null; }
export function installTooltips() {
  document.addEventListener("pointerover", (e) => {
    const el = e.target.closest("[data-cmd],[data-tip]");
    if (!el || el === tipFor) return;
    if (el.closest(".menu, dialog")) return;
    clearTimeout(tipTimer);
    const warm = !$("#tooltip").hidden || performance.now() - tipShownAt < 300;
    tipTimer = setTimeout(() => showTip(el), warm ? 0 : 500);
  });
  document.addEventListener("pointerout", (e) => {
    const el = e.target.closest("[data-cmd],[data-tip]");
    if (el && !el.contains(e.relatedTarget)) { if (!$("#tooltip").hidden) tipShownAt = performance.now(); hideTip(); }
  });
  document.addEventListener("focusin", (e) => {
    const el = e.target.closest && e.target.closest("[data-cmd],[data-tip]");
    if (el && e.target.matches(":focus-visible") && !el.closest(".menu, dialog")) showTip(el);
  });
  document.addEventListener("focusout", hideTip);
  document.addEventListener("pointerdown", hideTip, true);
  // a tooltip never outlives the layout it was placed in, or a key press
  for (const ev of ["keydown", "wheel", "resize", "blur"]) addEventListener(ev, hideTip, true);
  document.addEventListener("scroll", hideTip, true);
}

/* ---------------------------------------------------------------- dialogs */
/** A <dialog> with a 48px header, a body and a footer; focus returns to the opener. */
export function dialog({ id, title, body, foot = "", wide = false, narrow = false, onClose = null }) {
  overlayOpening();
  let d = document.getElementById(id);
  const opener = document.activeElement;
  if (!d) {
    d = document.createElement("dialog");
    d.id = id; d.className = "dlg";
    document.body.appendChild(d);
  }
  // a dialog carries the UI scale (shell.css, --dlgz): the window's width is divided back out
  d.style.width = wide ? "min(1200px, calc(94vw / var(--dlgz, 1)))" : "";
  d.classList.toggle("narrow", narrow);
  d.innerHTML = `<div class="dlg-head"><h2></h2><button class="icon-btn sm" data-close aria-label="Close">${icon("x")}</button></div>
    <div class="dlg-body"></div>${foot ? `<div class="dlg-foot">${foot}</div>` : ""}`;
  $("h2", d).textContent = title;
  // the dialog is named by its title (a screen reader says "Update MACE, dialog", not just "dialog")
  $("h2", d).id = `${id}-title`;
  d.setAttribute("aria-labelledby", `${id}-title`);
  const b = $(".dlg-body", d);
  if (typeof body === "string") b.innerHTML = body; else b.appendChild(body);
  $("[data-close]", d).addEventListener("click", () => d.close());
  d.addEventListener("close", () => { if (onClose) onClose(); if (opener && opener.focus) opener.focus(); }, { once: true });
  d.showModal();
  // start in the first field; a dialog with none takes focus itself, so the
  // close button does not open with a focus ring
  const first = $(".dlg-body :is(input, select, textarea)", d);
  if (first) first.focus(); else { d.tabIndex = -1; d.focus(); }
  return d;
}

/* ---------------------------------------------------------------- overflow */
/* The frame under pressure (a narrow window, a large UI scale: U-165, U-171, U-174). The toolbar and the menu bar
 * fold by their own width, which is in the px the UI scale draws them at (the window's width is not); toolbar
 * groups that still do not fit move, whole and from the middle, into a "⋯" menu at the bar's right end (Save stays
 * at the left, Clean… and Setup at the right); the status bar gives up its items by data-st-priority (5 first, 0
 * never); the bottom panel's tab strip gains a "⋯" beside its × while it scrolls; Open Editors shows whole rows.
 * This section starts itself and follows the shell's "mace-toolbar" and "mace-bottom-tabs" events. It cannot reach
 * the shell, and menus.js imports this file: a "⋯" entry runs a command or clicks the tab's or the tool's own
 * button, and a "⋯" menu is opened through a dynamic import of menus.js. */
const TB_LEAVE = ["view", "sym", "tool", "range", "along", "edit", "file.open"];   // the order groups leave in
const TB_STEPS = [["tb-compact-1", 1240.5], ["tb-compact-2", 1100], ["tb-compact-3", 1024]];   // below these widths
const ST_CUT = [5, 4, 3, 2, 1];
const DOTS = '<span class="more-dots" aria-hidden="true">⋯</span>';
const zoomOf = (el) => (window.maceZoom ? window.maceZoom.of(el) : 1);

function moreButton(cls, label) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = cls;
  b.hidden = true;
  b.setAttribute("aria-haspopup", "menu");
  b.setAttribute("aria-expanded", "false");
  b.setAttribute("aria-label", label);
  b.innerHTML = DOTS;
  b.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowDown" || e.altKey || e.ctrlKey || e.metaKey) return;
    e.preventDefault(); e.stopPropagation(); b.click();
  });
  return b;
}
/* A "⋯" menu under its button; Esc gives the focus back to the button. A second click on the button closes it. */
async function openMore(btn, items, label, after) {
  if (btn._wasOpen) { btn._wasOpen = false; return; }
  if (!items.length) return;
  const m = await import("./menus.js");
  btn.focus();
  const r = btn.getBoundingClientRect();
  const el = m.openAt(items, r.left, r.bottom + 2, label);
  if (after) after(el);
  btn.setAttribute("aria-expanded", "true");
  const gone = new MutationObserver(() => {
    if (!el.isConnected) { btn.setAttribute("aria-expanded", "false"); gone.disconnect(); }
  });
  gone.observe(el.parentNode, { childList: true });
}

/* the toolbar */
function fitToolbar(tb) {
  if (!tb || !tb.isConnected || !tb.clientWidth) return;        // hidden: Zen Mode, a side pane's page
  for (const [cls, below] of TB_STEPS) tb.classList.toggle(cls, tb.clientWidth < below);
  let more = tb.querySelector(":scope > .tb-more");
  if (!more) {
    more = moreButton("icon-btn tb-more", "More tools");
    more.tabIndex = -1;
    more.dataset.tb = "more";
    const spacer = tb.querySelector(":scope > .tb-spacer");
    if (spacer) spacer.after(more); else tb.appendChild(more);
    more.addEventListener("click", () => openMore(more, toolbarItems(more), "More tools"));
  }
  $$(".tb-out", tb).forEach((e) => e.classList.remove("tb-out"));
  const over = () => tb.scrollWidth > tb.clientWidth + 0.5;
  const out = [];
  more.hidden = !over();
  for (const k of more.hidden ? [] : TB_LEAVE) {
    if (!over()) break;
    const g = tb.querySelector(k.includes(".") ? `button[data-tb="${k}"]` : `:scope > [data-tb="${k}"]`);
    if (!g) continue;
    g.classList.add("tb-out");
    const sep = g.previousElementSibling;
    if (sep && sep.classList.contains("tb-sep")) sep.classList.add("tb-out");
    out.push(g);
  }
  if (!out.length) more.hidden = true;
  more._out = out;
  // its tooltip only while it is shown (a hidden button has no place to show one)
  if (more.hidden) delete more.dataset.tip; else more.dataset.tip = "More tools";
  // the toolbar's one Tab stop never stays on a button that left
  const stop = tb.querySelector('button[tabindex="0"]');
  if (!stop || stop.offsetParent === null) {
    const first = $$("button", tb).find((b) => b.offsetParent !== null);
    $$("button", tb).forEach((b) => { b.tabIndex = b === first ? 0 : -1; });
  }
}
/* What left the toolbar, in its order: commands by their ids (the registry gives the icon, the name, the shortcut
 * and the reason one is grayed), View along and Display range as their own buttons' menus. */
function toolbarItems(more) {
  const out = (more._out || []).slice().sort((a, b) => (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1));
  const items = [];
  for (const g of out) {
    if (items.length) items.push("-");
    const own = g.querySelector("#tb-along, #tb-range");
    if (own) {
      const along = own.id === "tb-along";
      items.push({ label: along ? "View Along" : "Display Range", icon: along ? "eye" : "grid-3x3", run: () => ownMenu(more, own) });
    } else items.push(...(g.matches("button") ? [g] : $$("button[data-cmd]", g)).map((b) => b.dataset.cmd));
  }
  return items;
}
/* The group's own button opens the shell's menu for it, placed under "⋯" rather than under the hidden button. */
function ownMenu(more, own) {
  setTimeout(() => {
    more.focus();
    own.click();
    const m = $$(".menu").pop();
    if (m) place(m, more.getBoundingClientRect(), "bottom", 2);
  });
}

/* the menu bar: below 1024 px of its own width the wordmark and the search label give way, then the menus scroll;
 * while they do, "⋯" (More menus) after them lists the menus that are cut, and each one opens scrolled into view */
function fitMenubar() {
  const mb = $("#menubar"), strip = $("#menus");
  if (!mb || !mb.clientWidth) return;
  mb.classList.toggle("mb-compact", mb.clientWidth < 1024);
  if (!strip) return;
  let more = mb.querySelector(":scope > .mb-more");
  if (!more) {
    more = moreButton("icon-btn sm mb-more", "More menus");
    strip.after(more);
    more.addEventListener("click", () => openMore(more, menuItems(strip), "More menus"));
  }
  more.hidden = !(strip.scrollWidth > strip.clientWidth + 0.5);
  if (more.hidden) delete more.dataset.tip; else more.dataset.tip = "More menus";
}
/* the menus not wholly inside the strip's view, in their order (to within one of the strip's own px: Firefox rounds a
 * zoomed strip's scroll width, so the last menu can stay a fraction of a px past it at the end of the scroll) */
function menuItems(strip) {
  const s = strip.getBoundingClientRect(), z = zoomOf(strip);
  return $$(".menu-top", strip).filter((b) => { const r = b.getBoundingClientRect(); return r.left < s.left - z || r.right > s.right + z; })
    .map((b) => ({ label: b.textContent.trim(), run: () => setTimeout(async () => {
      revealMenu(strip, b);
      (await import("./menus.js")).openMenuIndex(Number(b.dataset.menu));
    }) }));
}
/* the menu whole inside the strip's box (the strip is in the zoomed shell: its scroll is in its own px, as revealTab) */
function revealMenu(strip, b) {
  const r = b.getBoundingClientRect(), s = strip.getBoundingClientRect(), z = zoomOf(strip);
  if (r.right > s.right) strip.scrollLeft += (r.right - s.right) / z + 1;
  else if (r.left < s.left) strip.scrollLeft -= (s.left - r.left) / z + 1;
}

/* the status bar */
function fitStatus() {
  const sb = $("#statusbar");
  if (!sb || !sb.clientWidth) return;
  const items = [...sb.children];
  items.forEach((e) => e.classList.remove("st-cut"));
  const over = () => sb.scrollWidth > sb.clientWidth + 0.5;
  for (const p of over() ? ST_CUT : []) {
    for (const e of items.filter((x) => x.dataset.stPriority === String(p)).reverse()) {
      e.classList.add("st-cut");
      if (!over()) return;
    }
  }
}

/* the bottom panel's tab strip */
function fitBottomTabs() {
  const strip = $("#bottom-tabs"), host = strip && strip.parentElement;
  if (!host || !strip.clientWidth) return;
  let more = host.querySelector(":scope > .bottom-more");
  if (!more) {
    more = moreButton("icon-btn sm bottom-more", "All tabs");
    strip.after(more);
    more.addEventListener("click", () => openMore(more, tabItems(strip), "All tabs", (el) => checkActive(el, strip)));
  }
  const was = host.classList.contains("tabs-more");
  host.classList.remove("tabs-more");
  const over = strip.scrollWidth > strip.clientWidth + 1;
  host.classList.toggle("tabs-more", over);
  more.hidden = !over;
  if (over) more.dataset.tip = "All tabs"; else delete more.dataset.tip;
  // the strip just narrowed or widened (its overflow, or its own width under a UI scale change): the shown tab stays in its view
  const w = strip.clientWidth, wasW = strip._fitW;
  strip._fitW = w;
  if (over !== was || (over && w !== wasW)) revealTab(strip);
}
/* the shown tab whole inside the strip's box (the strip is in the zoomed shell: its scroll is in its own px) */
function revealTab(strip) {
  const t = strip.querySelector(".bottom-tab.active");
  if (!t || t.hidden || !strip.clientWidth) return;
  const r = t.getBoundingClientRect(), s = strip.getBoundingClientRect(), z = zoomOf(strip);
  if (r.right > s.right) strip.scrollLeft += (r.right - s.right) / z + 1;
  else if (r.left < s.left) strip.scrollLeft -= (s.left - r.left) / z + 1;
}
const shownTabs = (strip) => $$(".bottom-tab", strip).filter((t) => !t.hidden);
function tabItems(strip) {
  return shownTabs(strip).map((t) => ({ label: t.textContent.trim(), run: () => t.click() }));
}
/* every tab is a radio item of the menu, the shown one checked */
function checkActive(el, strip) {
  const tabs = shownTabs(strip);
  $$(".menu-item", el).forEach((row, k) => {
    row.setAttribute("role", "menuitemradio");
    row.setAttribute("aria-checked", String(!!tabs[k] && tabs[k].classList.contains("active")));
    if (row.firstElementChild) row.firstElementChild.outerHTML = icon("check", "i check");
  });
}

/* Open Editors: its rows' scroller shows whole rows (at least one) of the height its section gives it, and scrolls by
 * whole rows (shell.css); a section the user sized keeps the user's height */
let editorsSeen = null;
function fitEditors(ro) {
  const sec = $("#open-editors"), rows = $("#editors-rows");
  if (!rows) return;
  if (ro && rows !== editorsSeen) { if (editorsSeen) ro.unobserve(editorsSeen); ro.observe(rows); editorsSeen = rows; }
  rows.style.maxHeight = rows.style.minHeight = "";
  if (sec) sec.classList.remove("whole-rows");
  const first = rows.querySelector(".file");
  if (!sec || sec.classList.contains("sized") || rows.hidden || !first) return;
  const z = zoomOf(rows), h = first.getBoundingClientRect().height / z, n = $$(".file", rows).length;
  if (!(h > 0)) return;
  const cs = getComputedStyle(rows);
  const pad = ["paddingTop", "paddingBottom", "borderTopWidth", "borderBottomWidth"].reduce((s, k) => s + (parseFloat(cs[k]) || 0), 0);
  const k = Math.max(1, Math.floor((rows.getBoundingClientRect().height / z - pad + 0.5) / h));
  rows.style.minHeight = `${h + pad}px`;
  // that height, kept: the section stops shrinking with the others (the sections below it give way)
  if (k < n) { rows.style.maxHeight = `${k * h + pad}px`; sec.classList.add("whole-rows"); }
  // the active document's row stays in view in the new height, at a whole row
  const cur = rows.querySelector(".file.active");
  if (cur && k < n) {
    const top = cur.offsetTop, room = k * h;
    if (top < rows.scrollTop) rows.scrollTop = top;
    else if (top + h > rows.scrollTop + room + 0.5) rows.scrollTop = top + h - room;
  }
}

function startOverflow() {
  const later = new Map();
  // the work is done in the next frame, never inside a ResizeObserver's delivery (a size it changes there is a loop)
  const soon = (fn) => { if (!later.has(fn)) later.set(fn, requestAnimationFrame(() => { later.delete(fn); fn(); })); };
  const frame = () => { fitToolbar($("#toolbar")); fitMenubar(); };
  let active = null, ro = null;
  const editors = () => fitEditors(ro);
  document.addEventListener("mace-toolbar", () => soon(frame));
  document.addEventListener("mace-bottom-tabs", (e) => {
    soon(fitBottomTabs);
    const k = e.detail && e.detail.active;
    // after the shell's own reveal (a frame it asked for first), the chosen tab whole in view
    if (k !== active) requestAnimationFrame(() => revealTab($("#bottom-tabs")));
    active = k;
  });
  // a pointer press on an open "⋯" closes its menu (menus.js closes every menu first): the click then opens nothing
  addEventListener("pointerdown", (e) => {
    for (const b of $$(".tb-more, .bottom-more, .mb-more")) b._wasOpen = b.contains(e.target) && b.getAttribute("aria-expanded") === "true";
  }, true);
  const tb = $("#toolbar");
  if (tb) new MutationObserver(() => soon(frame)).observe(tb, { childList: true, subtree: true, characterData: true });
  const sb = $("#statusbar");
  if (sb) new MutationObserver(fitStatus).observe(sb, { childList: true });
  if (typeof ResizeObserver === "function") {
    ro = new ResizeObserver((es) => {
      for (const e of es) {
        if (e.target.id === "statusbar") soon(fitStatus);
        else if (e.target.id === "bottom") soon(fitBottomTabs);
        else soon(editors);
      }
    });
    for (const id of ["statusbar", "bottom", "explorer", "open-editors"]) { const el = document.getElementById(id); if (el) ro.observe(el); }
  }
  const sec = $("#open-editors");
  // its rows drawn again, or the user's sizing (sidebar.js "sized") set or cleared; not this section's own class
  if (sec) {
    new MutationObserver((ms) => {
      if (ms.some((m) => m.type === "childList" || /\bsized\b/.test(m.oldValue || "") !== sec.classList.contains("sized"))) soon(editors);
    }).observe(sec, { childList: true, attributes: true, attributeFilter: ["class"], attributeOldValue: true });
  }
  // a late font changes every width
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { soon(frame); soon(fitStatus); soon(fitBottomTabs); soon(editors); });
}
if (typeof document !== "undefined" && document.getElementById("toolbar")) startOverflow();
