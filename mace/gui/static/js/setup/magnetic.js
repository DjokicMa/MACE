/* Magnetic order's list of orderings (MAG-SPEC §4.1 to §4.3): the `orderings` field of a form, drawn into the place
 * schema_form.js leaves for it (`.sf-mag-host`), loaded only when a form has such a field.
 *
 *   mount(formHost, {spec, values(), sources, batch})   after each draw of the form
 *   currentPattern(doc)                                  the atoms and signs the pane sets now, or null
 *   window event "mace-magnetic-pattern"                 {detail: currentPattern()} on every change of it
 *
 * The entries come from the host's endpoint for the field's `source` (Calculation Setup: "magnetic" ->
 * POST /api/setup/magnetic; `sources` may name another), asked again 300 ms after the order, the cell, the supercell,
 * a starting moment or the tolerance changed, the older request dropped. The list is one focus stop (role listbox,
 * aria-activedescendant); its entries have no tab stop and no check box: the tick is drawn in CSS. Ticking writes the
 * ids into the field's <data> part and sends it a change event, so the form posts them as it posts any value.
 * In `batch` mode (Batch Setup) the list is the choice "All" / "The first N for each structure".
 *
 * The pattern also names the document it is for (`path`, the request's) and goes back to null when the pane's form is
 * gone (closed, or drawn for another document). Ferromagnetic and Custom ask the endpoint too (no list is drawn):
 * Custom's answer gives its pattern on the cell, its sites and their links. The actions under the rows (MAG-SPEC
 * §4.4): "Flip selected" under Custom, "Edit as Custom" under the three listed orders, in the rows' `data-mag-actions`
 * container; Calculation Setup carries them out (the event "mace-magnetic-action" on the form, `flipPlan` here). */

// a route of the GUI server (MACE.api adds its api/ prefix)
const ENDPOINTS = { magnetic: "setup/magnetic" };
const DELAY = 300;
const MAX_WRITE = 24;
const T14 = "{n} orderings are selected; one Write Input writes at most 24 for one structure.";
const TICK = "Tick at least one ordering.";
const BATCH_GRAYED = "For one structure: use Calculation Setup.";
export const NO_MAGNETIC = "Select atoms that have a starting moment.";
const FLIP = "Flip selected";
const AS_CUSTOM = "Edit as Custom";
/** Why Edit as Custom is grayed: no ordering of the list is ticked (or its pattern is still on its way). */
export const NO_PATTERN = "Tick an ordering to edit it as Custom.";
const LISTED = ["ferromagnetic", "antiferromagnetic", "ferrimagnetic"];
const ASKED = ["magnetic.order", "magnetic.cell", "magnetic.supercell", "magnetic.moments", "magnetic.symprec"];
const ELEMENT_NAMES = { V: "vanadium", Cr: "chromium", Mn: "manganese", Fe: "iron", Co: "cobalt", Ni: "nickel", Cu: "copper",
  Ru: "ruthenium", Rh: "rhodium", Mo: "molybdenum", Gd: "gadolinium", Eu: "europium", Tb: "terbium", Dy: "dysprosium",
  Ho: "holmium", Er: "erbium", Nd: "neodymium", Sm: "samarium", U: "uranium", Ti: "titanium", O: "oxygen" };
const ROMAN = { I: "1", II: "2", III: "3", IV: "4", V: "5", VI: "6" };
const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ESC[c]);

// one state per form host: the answer, the ticks, the active entry, the request in flight
const STATES = new WeakMap();
let LAST = null;            // the state whose pattern was last announced (currentPattern's)
let DRAWN = null;           // the state last drawn: a new host for the same request takes its answer over
let LIVE = null;            // the state of the form mounted last (the pane's form now)
// the pattern last announced: a form drawn into a new element starts without one of its own, so a change back to
// Not set there is compared with this, not with its own (empty) state
let ANNOUNCED = "null";
let SEQ = 0;

function stateOf(host) {
  let s = STATES.get(host);
  if (!s) { s = { answer: null, key: "", timer: 0, ctrl: null, active: 0, error: "", busy: false, id: ++SEQ, pattern: "null" }; STATES.set(host, s); }
  return s;
}

const valueOf = (ctx, key) => {
  const v = ctx.values();
  if (Object.prototype.hasOwnProperty.call(v, key)) return v[key];
  const r = (ctx.spec && ctx.spec.values) || {};
  return Object.prototype.hasOwnProperty.call(r, key) ? r[key] : null;
};

/** After each draw of a form that holds an `orderings` field. */
export function mount(host, ctx) {
  const st = stateOf(host);
  st.ctx = ctx;
  st.host = host;
  if (!ctx.batch) { LIVE = st; watch(host); }
  const order = valueOf(ctx, "magnetic.order");
  const form = host.querySelector(".sf-form");
  if (form) form.classList.toggle("sf-mag-set", !!order);
  orderRow(host, order);
  if (!ctx.batch) customRows(host, st, order);           // Custom's rows from the last answer for this document
  for (const box of host.querySelectorAll(".sf-mag-host")) {
    const f = ((ctx.spec && ctx.spec.fields) || []).find((x) => x.key === box.dataset.magKey);
    if (!f) continue;
    if (ctx.batch) { drawBatch(host, box, f); continue; }
    const req = requestOf(ctx, f);
    const key = JSON.stringify(req);
    if (req.order && key !== st.key && !adopt(st, key)) ask(host, st, f, req, key);
    else draw(host, box, f, st);
  }
  if (!host.querySelector(".sf-mag-host") && (order === "ferromagnetic" || order === "custom") && !ctx.batch) {
    const f = { key: "magnetic.pick", source: "magnetic", request: requestRef(ctx) };
    const req = requestOf(ctx, f);
    const key = JSON.stringify(req);
    if (key !== st.key) ask(host, st, f, req, key);
  }
  announce(st);
  if (!ctx.batch) actions(host, st, order);
}

/** The pane's form going away (closed, or drawn for another document without these rows) clears the pattern: the
 * pane redraws its form into a new element after each change, so this is judged a task later, once the new form
 * (if any) has mounted. */
let OBS = null, WATCHED = null, GONE = 0;
function watch(host) {
  const pane = host.closest(".setup") || host.parentElement;
  const at = pane && (pane.parentElement || pane);
  if (!at || WATCHED === at || typeof MutationObserver !== "function") return;
  if (OBS) OBS.disconnect();
  WATCHED = at;
  OBS = new MutationObserver(() => { clearTimeout(GONE); GONE = setTimeout(gone, 0); });
  OBS.observe(at, { childList: true, subtree: true });
}
function gone() {
  if (!LIVE || !LIVE.host || LIVE.host.isConnected || ANNOUNCED === "null") return;
  LIVE.pattern = ANNOUNCED = "null";
  window.dispatchEvent(new CustomEvent("mace-magnetic-pattern", { detail: null }));
}

/** A new host of the same form (the Setup pane draws its form into a new element after each change): the list the
 * last host showed for the same request is taken over, with its active entry and its keyboard focus, instead of
 * being asked again (the list would be gone while the request runs, and the focus with it). */
function adopt(st, key) {
  const was = DRAWN;
  if (!was || was === st || was.key !== key || !was.answer || was.busy || was.error) return false;
  Object.assign(st, { key, answer: was.answer, active: was.active, activeSeen: was.activeSeen, pattern: was.pattern,
    busy: false, error: "", said: was.said, refocus: !!was.focused });
  return true;
}

/** The Magnetic order row's lines (§4.2): the default line T-16 only while the row is unset. */
function orderRow(host, order) {
  const row = host.querySelector('.sf-field[data-key="magnetic.order"]');
  if (!row) return;
  const line = row.querySelector(":scope > .sf-meta:not(.sf-help):not(.sf-fnote):not(.sf-why)");
  if (line) line.hidden = !!order;
}

const requestRef = (ctx) => {
  const f = ((ctx.spec && ctx.spec.fields) || []).find((x) => x.type === "orderings");
  return (f && f.request) || {};
};

function requestOf(ctx, f) {
  const out = { ...(f.request || requestRef(ctx)), code: ((ctx.spec && ctx.spec.subject) || {}).code || null };
  for (const k of ASKED) {
    const v = valueOf(ctx, k);
    if (v !== null && v !== undefined && v !== "") out[k.slice("magnetic.".length)] = v;
  }
  return out;
}

function endpoint(ctx, f) {
  const own = ctx.sources && ctx.sources[f.source];
  return own || ENDPOINTS[f.source] || null;
}

function post(path, body, signal) {
  const M = window.MACE;
  if (M && typeof M.api === "function") return M.api(path, { body, signal });
  return fetch(`api/${path}`, { method: "POST", credentials: "same-origin", signal,
    headers: { "Content-Type": "application/json", "X-Requested-With": "mace-gui" }, body: JSON.stringify(body) })
    .then(async (r) => { const j = await r.json().catch(() => ({})); if (!r.ok) throw new Error(j.error || r.statusText); return j; });
}

/** Ask the endpoint 300 ms after the last change; a newer change drops the older request. */
function ask(host, st, f, req, key) {
  st.key = key;
  if (!req.path && !req.session) return;          // no structure to ask about (a follow-up's rows: its parent's atoms)
  clearTimeout(st.timer);
  if (st.ctrl) st.ctrl.abort();
  st.busy = true;
  st.said = "";
  const box = host.querySelector(".sf-mag-host");
  if (box) draw(host, box, f, st);
  // an answer nobody waits for: a newer request, or a form drawn again into a new element, which asked for itself
  const late = () => st.key !== key || (LIVE !== st && !st.ctx.batch);
  st.timer = setTimeout(() => {
    const path = endpoint(st.ctx, f);
    if (!path) return;
    const ctrl = typeof AbortController === "function" ? new AbortController() : null;
    st.ctrl = ctrl;
    post(path, req, ctrl ? ctrl.signal : undefined).then((a) => {
      if (late()) return;
      st.answer = a; st.error = ""; st.busy = false; st.active = 0;
      if (a && a.custom) customRows(host, st, "custom");
      const b = host.querySelector(".sf-mag-host");
      const list = a.orderings || [];
      if (b) {
        // a list of exactly one entry is ticked by itself
        if (list.length === 1 && !ticked(b).length) setTicks(b, [list[0].id]);
        draw(host, b, f, st);
        say(b, `${list.length} ${req.order} ordering${list.length === 1 ? "" : "s"} found`, st);
      }
      announce(st);
      paintActions();
    }, (e) => {
      if (e && e.name === "AbortError") return;
      if (late()) return;
      st.answer = null; st.busy = false; st.error = (e && e.message) || "The orderings could not be listed";
      const b = host.querySelector(".sf-mag-host");
      if (b) draw(host, b, f, st);
      announce(st);
    });
  }, DELAY);
}

/* ---------------------------------------------------------------- the ticks (the <data> part of the field) */
const partOf = (box) => box.parentElement && box.parentElement.querySelector("data[data-part]");
function ticked(box) {
  const p = partOf(box);
  try { const v = JSON.parse((p && p.value) || "null"); return Array.isArray(v) ? v : v === "all" ? ["all"] : []; } catch (x) { return []; }
}
function setTicks(box, ids, tell = false) {
  const p = partOf(box);
  if (!p) return;
  p.value = ids.length ? JSON.stringify(ids) : "";
  if (tell) p.dispatchEvent(new Event("change", { bubbles: true }));
}

/* ---------------------------------------------------------------- Custom's rows (MAG-SPEC §4.4)
 * Under Custom the Starting moments row is drawn here from the route's `custom` answer: one row per element, or
 * ("Per site…") one per set of symmetry-equivalent atoms; a set of several atoms has "Set atoms separately…", which
 * shows T-1 (two atoms: its button sets them + and −) or T-2 in place, and its button gives one row per atom ("Ni1",
 * its fractional position as the title; hovering or focusing it sends "mace-magnetic-highlight" with the atom for the
 * 3D view); a group of rows set separately has "Make equivalent again" (one row at the first atom's value, said in a
 * toast, T-23). Under the rows: T-3, T-21 and T-31, and the empty `data-mag-actions` container (Flip). Each input
 * holds one key of the map the form posts (an element, a site label or an atom number: `data-el`), so the form reads
 * the rows as it reads any site map, and every change is one change of the form (one entry of its history). */
const MOMENTS = "magnetic.moments";
const DIGITS = /^\d+$/;
// the last answer with Custom's rows, by the document it is for: a form drawn into a new element shows them at once
let CUSTOM_LAST = null;
// per document: whether the rows are per set of equivalent atoms, which sets are shown one atom per row, the warning
// shown, and the row whose input had the focus
const VIEWS = new Map();
// the order of the Setup form drawn last (a command's context: "Custom chosen")
let ORDER_NOW = null;

/** The Magnetic order of the Setup pane's form drawn last ("custom", ..., or null while it is Not set). */
export function orderChosen() {
  return ORDER_NOW;
}

function viewOf(path) {
  const k = path || "";
  if (!VIEWS.has(k)) VIEWS.set(k, { perSite: false, split: new Set(), warn: null, focus: null });
  return VIEWS.get(k);
}
const own = (m, k) => k !== null && k !== undefined && !!m && Object.prototype.hasOwnProperty.call(m, k);
const numText = (x) => (x === undefined || x === null || x === "" ? "" : String(x));
const mub = (x) => String(Math.round(Number(x) * 100) / 100).replace("-", "−");

/** The key that sets an atom's moment now and its value: its number, then its site label, then its element (the
 * server's order, `sites._user_value`). */
function setBy(map, a) {
  for (const k of [String(a.atom), a.label, a.element]) if (own(map, k)) return { key: k, value: map[k] };
  return { key: null, value: undefined };
}

/** The rows of Custom (pure: `c` the answer's `custom`, `map` the moments now, `view` viewOf): a list of blocks,
 * each {kind: "element" | "site", key, name, atoms, value, orbit, id} or {kind: "group", orbit, id, rows: [{kind:
 * "atom", key, name, title, atom, value, atoms (a site label's row)}]}. A set of equivalent atoms is one atom per row while its values differ or
 * the view splits it; an element whose sets are all one row with one value is one element row unless "Per site…" is
 * on. A row's key is the one key that sets it (its element, its site label), or none: then its atoms' numbers. A set
 * whose atoms are all set by site labels that name atoms of this set only (a magnetic CIF's Ni1 and Ni2 on one set of
 * the parent's symmetry) is one row per label, the file's own sites, with its atoms in the title. */
export function customModel(c, map, view) {
  const atoms = new Map((c.atoms || []).map((a) => [a.atom, a]));
  const blocks = [];
  for (const e of c.elements || []) {
    const parts = (c.orbits || []).filter((o) => o.element === e.element).map((o) => {
      const set = o.atoms.map((n) => setBy(map, atoms.get(n) || { atom: n, element: e.element }));
      const id = o.atoms.join(",");
      // a set split before stays split only while its atoms are still set one by one (a new Setup session of the
      // same file, whose form holds no such value, draws the set as one row again)
      const own = set.some((x) => x.key !== null && x.key !== e.element && x.key !== o.key);
      const split = new Set(set.map((x) => numText(x.value))).size > 1 || (view.split.has(id) && own);
      return { o, set, id, split, value: set.length ? set[0].value : undefined };
    });
    const one = parts.every((p) => !p.split) && new Set(parts.map((p) => numText(p.value))).size <= 1;
    if (one && !view.perSite) {
      blocks.push({ kind: "element", key: e.key, name: e.element, atoms: [...e.atoms],
        value: parts.length ? parts[0].value : undefined, orbit: parts.length === 1 ? parts[0].o : null,
        id: parts.length === 1 ? parts[0].id : null });
      continue;
    }
    for (const p of parts) {
      if (!p.split) {
        blocks.push({ kind: "site", key: p.o.key, name: p.o.name, atoms: [...p.o.atoms], value: p.value, orbit: p.o, id: p.id });
        continue;
      }
      const labels = [...new Set(p.set.map((x) => x.key))];
      if (labels.every((k) => bySite(c, k, p.o, e.element))) {
        blocks.push({ kind: "group", orbit: p.o, id: p.id, rows: labels.map((k) => {
          const mine = p.o.atoms.filter((n, i) => p.set[i].key === k);
          const a = atoms.get(mine[0]) || {};
          return { kind: "atom", key: k, name: k, atom: mine[0], atoms: mine, value: map[k],
            title: mine.length === 1 ? (a.frac || []).map((x) => String(x)).join(", ") : `Atoms ${mine.join(", ")}` };
        }) });
        continue;
      }
      blocks.push({ kind: "group", orbit: p.o, id: p.id, rows: p.o.atoms.map((n, i) => {
        const a = atoms.get(n) || { atom: n, element: e.element, name: `${e.element}${n}` };
        // a site label that sets this atom alone keeps its key (a magnetic CIF's Ni1, Ni2), else the atom's number
        const k = p.set[i].key;
        const alone = k !== null && k !== a.element
          && (DIGITS.test(k) || (c.atoms || []).filter((x) => x.label === k).length === 1);
        const key = alone ? k : String(n);
        return { kind: "atom", key, name: DIGITS.test(key) ? a.name : key, atom: n, value: p.set[i].value,
          title: (a.frac || []).map((x) => String(x)).join(", ") };
      }) });
    }
  }
  return blocks;
}

/** Whether key `k` is a site label of the answer `c` whose atoms all lie in set `o` (not its element, its set's own
 * key or an atom number): such labels name the rows of a set whose values differ. */
function bySite(c, k, o, element) {
  if (k === null || k === element || k === o.key || DIGITS.test(k)) return false;
  const named = (c.atoms || []).filter((x) => x.label === k);
  return named.length > 0 && named.every((x) => o.atoms.includes(x.atom));
}

/** T-23's toast after "Make equivalent again" ("Ni: 4 atoms made equivalent again at 2 μB (was 2, 2, −2, −2)"). */
export function equivalentAgain(template, el, values) {
  return String(template).replace("{El}", el).replace("{n}", String(values.length)).replace("{m}", mub(values[0]))
    .replace("{list}", values.map(mub).join(", "));
}

function inputHtml(key, value, label, extra = "") {
  return `<input type="text" inputmode="decimal" data-part data-el="${esc(key)}" value="${esc(numText(value))}"`
    + ` aria-label="${esc(label)}" placeholder="Not set: 0"${extra}>`;
}

function rowHtml(b, texts, view, unit) {
  let input;
  if (b.key) input = inputHtml(b.key, b.value, `Starting moments ${b.name}`);
  else {
    // a set no single key names: one shown field, the atoms' own keys hidden beside it (each written with its value)
    input = `<input type="text" inputmode="decimal" data-mag-set="${esc(b.atoms.join(","))}" value="${esc(numText(b.value))}"`
      + ` aria-label="${esc(`Starting moments ${b.name}`)}" placeholder="Not set: 0">`
      + (b.value === undefined ? "" : b.atoms.map((n) => `<input type="hidden" data-part data-el="${n}" value="${esc(numText(b.value))}">`).join(""));
  }
  const linked = !!(b.orbit && b.atoms.length > 1 && b.orbit.split);
  const act = linked ? `<button type="button" class="sf-mag-link" data-mag-split="${esc(b.id)}">${esc(texts.split)}</button>` : "";
  let warn = "";
  if (linked && view.warn === b.id) {
    warn = `<div class="sf-mag-warn" role="group" aria-label="${esc(texts.split)}"><p class="sf-mag-state">${esc(b.orbit.split.text)}</p>`
      + `<button type="button" class="tb-btn-text sm" data-mag-apart="${esc(b.id)}">${esc(b.orbit.split.button)}</button>`
      + ` <button type="button" class="tb-btn-text sm" data-mag-keep>Cancel</button></div>`;
  }
  return `<div class="sf-mag-crow" data-mag-row="${esc(b.id || b.key || "")}"><span class="sf-mag-cname">${esc(b.name)}</span>`
    + `<span class="sf-mag-cin">${input}<span class="su-unit">${esc(unit)}</span></span>${act}</div>${warn}`;
}

function groupHtml(b, texts, unit) {
  const rows = b.rows.map((r) => {
    const at = (r.atoms || [r.atom]).join(",");
    return `<div class="sf-mag-crow sf-mag-atom" data-mag-atom="${at}" title="${esc(r.title)}">`
      + `<span class="sf-mag-cname">${esc(r.name)}</span><span class="sf-mag-cin">`
      + `${inputHtml(r.key, r.value, `Starting moments ${r.name}`, ` data-mag-atom="${at}"`)}<span class="su-unit">${esc(unit)}</span></span></div>`;
  }).join("");
  return `<div class="sf-mag-group" data-mag-group="${esc(b.id)}" role="group" aria-label="${esc(b.orbit.name)}">${rows}`
    + `<button type="button" class="sf-mag-link" data-mag-merge="${esc(b.id)}">${esc(texts.merge)}</button></div>`;
}

/** Draw Custom's rows into the Starting moments row (under Custom, once the route answered for this document). */
function customRows(host, st, order) {
  ORDER_NOW = order || null;
  const path = st.ctx ? requestRef(st.ctx).path || null : null;
  // the rows' view (Per site…, the sets split) belongs to one stay of the form on Custom: another order, or a new
  // Setup session (which opens with the order unset), starts the next one at one row per element
  if (order !== "custom" && st.ctx && !st.ctx.batch) VIEWS.delete(path || "");
  const row = host.querySelector(`.sf-field[data-key="${MOMENTS}"]`);
  if (!row || order !== "custom" || !st.ctx || st.ctx.batch) return;
  const a = st.answer && st.answer.custom ? st.answer : CUSTOM_LAST && CUSTOM_LAST.path === path ? CUSTOM_LAST.answer : null;
  if (!a || !a.custom) return;
  CUSTOM_LAST = { path, answer: a };
  const c = a.custom, view = viewOf(path), texts = c.texts || {};
  const spec = ((st.ctx.spec && st.ctx.spec.fields) || []).find((x) => x.key === MOMENTS) || {};
  const unit = spec.units || "μB";
  const map = valueOf(st.ctx, MOMENTS) || {};
  const ctl = row.querySelector(":scope > .sf-ctl");
  if (!ctl) return;
  const had = document.activeElement && ctl.contains(document.activeElement);
  const keep = ctl.querySelector("[data-mag-actions]");
  const lines = [c.symmetry, c.flipped, a.equals && a.equals.text].filter(Boolean)
    .map((t) => `<p class="sf-meta sf-mag-line">${esc(t)}</p>`).join("");
  ctl.innerHTML = `<div class="sf-mag-custom" role="group" aria-label="${esc(spec.label || "Starting moments")}">`
    + `<button type="button" class="sf-mag-link" data-mag-persite aria-pressed="${view.perSite}">${esc(texts.per_site)}</button>`
    + customModel(c, map, view).map((b) => (b.kind === "group" ? groupHtml(b, texts, unit) : rowHtml(b, texts, view, unit))).join("")
    + `<input type="hidden" data-part data-el="" value="">`
    + `<div class="sf-mag-lines" aria-live="polite">${lines}</div><div class="sf-mag-actions" data-mag-actions></div></div>`;
  if (keep) ctl.querySelector("[data-mag-actions]").replaceWith(keep);
  wireCustom(host, row, st, a, view, map);
  // the focus goes back to the same row's field when the rows were drawn again under it (or the pane's form was)
  const gone = !document.activeElement || document.activeElement === document.body || had;
  const back = gone && view.focus && ctl.querySelector(`input[data-el="${CSS.escape(view.focus)}"], input[data-mag-set="${CSS.escape(view.focus)}"]`);
  if (back) back.focus({ preventScroll: true });
}

/** Send the rows' map to the form: one change event from an input the form reads (`data-part`). */
function tellForm(row) {
  const p = row.querySelector(".sf-mag-custom input[data-part]");
  if (p) p.dispatchEvent(new Event("change", { bubbles: true }));
}

// `atoms`: a row's atom numbers ("4" or "4,5,6"), or null for none
function highlight(atoms) {
  window.dispatchEvent(new CustomEvent("mace-magnetic-highlight", { detail: { atoms: atoms ? String(atoms).split(",").map(Number) : [] } }));
}

function wireCustom(host, row, st, a, view, map) {
  const box = row.querySelector(".sf-mag-custom");
  const c = a.custom, texts = c.texts || {};
  // typing waits for the field's change (one run per value): the pane's typing route takes a text, not a map
  box.addEventListener("input", (e) => e.stopPropagation());
  box.addEventListener("change", (e) => {
    const t = e.target;
    if (!t.dataset || t.dataset.magSet === undefined) return;
    // a set no single key names: its atoms' hidden keys take the value, then the form reads the map
    e.stopPropagation();
    const v = t.value.trim();
    for (const n of t.dataset.magSet.split(",")) {
      let h = box.querySelector(`input[type=hidden][data-el="${n}"]`);
      if (!h) { h = document.createElement("input"); h.type = "hidden"; h.dataset.el = n; h.setAttribute("data-part", ""); t.after(h); }
      h.value = v;
    }
    tellForm(row);
  }, true);
  box.addEventListener("focusin", (e) => {
    const t = e.target;
    if (t.tagName === "INPUT") view.focus = t.dataset.el || t.dataset.magSet || null;
    if (t.dataset && t.dataset.magAtom) highlight(t.dataset.magAtom);
  });
  box.addEventListener("focusout", () => highlight(null));
  box.addEventListener("mouseover", (e) => {
    const r = e.target.closest && e.target.closest("[data-mag-atom]");
    if (r) highlight(r.dataset.magAtom);
  });
  box.addEventListener("mouseleave", () => highlight(null));
  box.addEventListener("click", (e) => {
    const b = e.target.closest && e.target.closest("button");
    if (!b) return;
    if (b.hasAttribute("data-mag-persite")) { view.perSite = !view.perSite; customRows(host, st, "custom"); return; }
    if (b.dataset.magSplit) { view.warn = b.dataset.magSplit; customRows(host, st, "custom"); focusWarn(row); return; }
    if (b.hasAttribute("data-mag-keep")) { view.warn = null; customRows(host, st, "custom"); return; }
    const o = (c.orbits || []).find((x) => x.atoms.join(",") === (b.dataset.magApart || b.dataset.magMerge));
    if (!o) return;
    const atomsBy = new Map((c.atoms || []).map((x) => [x.atom, x]));
    const now = o.atoms.map((n) => setBy(map, atomsBy.get(n) || { atom: n, element: o.element }));
    if (b.dataset.magApart) {
      // one row per atom, each with the set's value (T-1: + and − on the two atoms)
      const site = (a.sites || []).find((s) => (s.atoms || []).includes(o.atoms[0]));
      const v = Number(now[0].value !== undefined ? now[0].value : site ? site.moment : 1);
      const signs = o.split && o.split.signs ? o.split.signs : null;
      view.warn = null;
      view.split.add(o.atoms.join(","));
      rewrite(row, o, o.atoms.map((n, i) => [String(n), signs ? signs[i] * Math.abs(v) : v]), atomsBy);
      tellForm(row);
      return;
    }
    // Make equivalent again: one row at the first atom's value (the set's own key, else each atom's), said in a toast
    const vals = now.map((x) => Number(x.value !== undefined ? x.value : 0));
    view.split.delete(o.atoms.join(","));
    rewrite(row, o, o.key ? [[o.key, vals[0]]] : o.atoms.map((n) => [String(n), vals[0]]), atomsBy);
    tellForm(row);
    const M = window.MACE;
    if (M && typeof M.toast === "function") M.toast(equivalentAgain(texts.T23 || "", o.element, vals));
  });
}

function focusWarn(row) {
  const b = row.querySelector("[data-mag-apart]");
  if (b) b.focus({ preventScroll: true });
}

/** The inputs of set `o` replaced by `pairs` ([key, value]): its atoms' own keys, its set's key and a site label that
 * names only its atoms go; the new keys come (hidden: the form reads them, and the pane draws the rows again). */
function rewrite(row, o, pairs, atomsBy) {
  const box = row.querySelector(".sf-mag-custom");
  const all = [...atomsBy.values()];
  const labels = o.atoms.map((n) => (atomsBy.get(n) || {}).label)
    .filter((l) => l && all.filter((x) => x.label === l).every((x) => o.atoms.includes(x.atom)));
  const gone = new Set([...o.atoms.map(String), ...(o.key ? [o.key] : []), ...labels]);
  for (const i of box.querySelectorAll("input[data-part][data-el]")) if (gone.has(i.dataset.el)) i.remove();
  for (const i of box.querySelectorAll("input[data-mag-set]")) if (i.dataset.magSet === o.atoms.join(",")) i.remove();
  const at = box.querySelector("input[data-part][data-el='']");
  for (const [k, v] of pairs) {
    const h = document.createElement("input");
    h.type = "hidden";
    h.setAttribute("data-part", "");
    h.dataset.el = k;
    h.value = numText(v);
    at.before(h);
  }
}

/* ---------------------------------------------------------------- texts of an entry */
function arrows(signs) {
  const s = (signs || []).slice(0, 8).map((x) => (x > 0 ? "↑" : "↓")).join("");
  return (signs || []).length > 8 ? `${s}…` : s;
}
function magneticElement(answer) {
  const m = ((answer && answer.sites) || []).find((x) => x.magnetic);
  return m ? m.element : "";
}
function netText(o) {
  if (o.compensated === "symmetry") return "0 μB (by symmetry)";
  if (Math.abs(o.net_mub || 0) < 0.01) return "0 μB (at the start only)";
  return `${String(Math.round(o.net_mub * 100) / 100).replace("-", "−")} μB`;
}
function symText(o) {
  const s = o.symmetry || {};
  return s.number ? `${s.symbol} (${s.number})` : `${s.operations} operations`;
}
const cellText = (o) => `${o.multiple || 1}×`;
function sitesText(o, el) { return `${(o.up || 0) + (o.down || 0)} ${el}`; }

/** The accessible name of an entry (§4.3): the full sentence a screen reader says. */
export function spokenName(o, el) {
  const d = String(o.description || "")
    .replace(/\((-?\d)(-?\d)(-?\d)\)/g, "$1 $2 $3").replace(/\(type ([IV]+)\)/g, (m, r) => `type ${ROMAN[r] || r}`)
    .replace(/,\s*/g, " ").replace(/\s+type /, ", type ").replace(/\s+/g, " ").trim();
  const s = o.symmetry || {};
  const sym = s.number ? `space group ${s.symbol} number ${s.number}` : `${s.operations} symmetry operations`;
  const net = o.compensated === "symmetry" ? "net moment 0 by symmetry"
    : Math.abs(o.net_mub || 0) < 0.01 ? "net moment 0 at the start only" : `net moment ${Math.round(o.net_mub * 100) / 100} Bohr magnetons`;
  const n = (o.up || 0) + (o.down || 0), name = ELEMENT_NAMES[el] || el;
  const mult = o.multiple === 1 ? "the primitive cell" : o.multiple === 2 ? "twice the primitive cell" : `${o.multiple} times the primitive cell`;
  return `${o.id}, ${o.class}, ${d}, ${net}, ${sym}, ${n} ${name} site${n === 1 ? "" : "s"}, ${mult}.`;
}

/* ---------------------------------------------------------------- drawing */
function draw(host, box, f, st) {
  const a = st.answer, list = (a && a.orderings) || [];
  const ids = ticked(box), el = magneticElement(a);
  const lb = `sf-mag-lb-${st.id}`;
  const head = `<p class="sf-mag-head">${esc(((a && a.header) || ["Numbers are the order in this list."]).join(" "))}</p>`;
  let body = "";
  if (st.error) body = `<p class="sf-mag-state bad" role="alert">${esc(st.error)}</p>`;
  else if (a && a.blocked) body = `<p class="sf-mag-state">${esc(a.blocked.text)}</p>${actionHtml(a.blocked.action)}`;
  else if (a && !list.length && a.capped) body = `<p class="sf-mag-state">${esc(a.capped.text)}</p>`;
  if (list.length) {
    const opts = list.map((o, i) => {
      const on = ids.includes(o.id) || ids.includes("all");
      const notes = (o.notes || []).map((n) => `<span class="sf-mag-note">${esc(n)}</span>`).join("");
      return `<div role="option" id="${lb}-${i}" class="sf-mag-opt${i === st.active ? " sf-mag-active" : ""}" data-i="${i}" aria-selected="${on}"`
        + ` aria-label="${esc(spokenName(o, el))}"><span class="sf-mag-tick" aria-hidden="true"></span>`
        + `<span class="sf-mag-id">${esc(o.id)}</span><span class="sf-mag-pat"><span class="sf-mag-arrows" aria-hidden="true">${esc(arrows(o.signs))}</span>${esc(o.description)}</span>`
        + `<span class="sf-mag-meta"><span>${esc(netText(o))}</span><span>${esc(symText(o))}</span>`
        + `<span title="${esc(`${o.up || 0} ↑ ${o.down || 0} ↓`)}">${esc(sitesText(o, el))}</span>`
        + `<span title="${esc(JSON.stringify(o.cell || []))}">${esc(cellText(o))}</span></span>${notes}</div>`;
    }).join("");
    body += `<div class="sf-mag-list${st.busy ? " sf-mag-busy" : ""}" role="listbox" aria-multiselectable="true" tabindex="0" id="${lb}"`
      + ` aria-label="${esc(f.label || "Orderings")}" aria-activedescendant="${lb}-${Math.min(st.active, list.length - 1)}">${opts}</div>`;
  }
  if (st.busy) body += `<p class="sf-mag-state">Searching…</p>`;
  let foot = "";
  if (a && list.length) {
    const lines = (a.footer || []);
    const n = ids.includes("all") ? list.length : ids.length;
    const all = list.length > MAX_WRITE ? `<span>${esc(T14.replace("{n}", String(list.length)))}</span>`
      : `<button type="button" class="sf-mag-link" data-mag-all>Select all</button>`;
    foot = `<div class="sf-mag-foot"><span>${esc(lines[0] || "")}</span>${all}</div>`
      + (a.more_at_2x ? `<div class="sf-mag-foot"><span>${esc(a.more_at_2x.text)}</span>${actionHtml(a.more_at_2x.action)}</div>` : "")
      + (a.capped ? `<p class="sf-mag-foot">${esc(a.capped.text)}</p>` : "")
      + lines.slice(1).map((l) => `<p class="sf-mag-foot">${esc(l)}</p>`).join("")
      + (n ? "" : `<p class="sf-mag-foot">${esc(TICK)}</p>`);
  }
  box.innerHTML = head + body + foot + `<div class="sf-mag-live" aria-live="polite" role="status"></div>`;
  wire(host, box, f, st);
  DRAWN = st;
  // across the pane's redraws the live region keeps its last words (the count, the entry shown) and the list its
  // keyboard focus (the pane's own focus keeper cannot find the element it replaced: it falls back to the calculation)
  if (st.said) say(box, st.said);
  const back = st.refocus && box.querySelector("[role=listbox]");
  st.refocus = false;
  if (back) back.focus({ preventScroll: true });
}

const actionHtml = (act) => (act ? `<button type="button" class="sf-mag-link" data-mag-set="${esc(JSON.stringify(act.set || {}))}">${esc(act.label)}</button>` : "");

function say(box, text, st) {
  const live = box.querySelector(".sf-mag-live");
  if (live) live.textContent = text;
  if (st) st.said = text;
}

/** A button's `set` ({"magnetic.cell": "2x"}): the other row's list picks it, as a click there would. */
function setRows(host, set) {
  for (const [key, value] of Object.entries(set || {})) {
    const row = host.querySelector(`.sf-field[data-key="${CSS.escape(key)}"]`);
    const sel = row && row.querySelector("select[data-part]");
    if (!sel) continue;
    const spec = ((stateOf(host).ctx.spec || {}).fields || []).find((x) => x.key === key);
    const i = ((spec && spec.choices) || []).findIndex((c) => c.value === value);
    if (i < 0) continue;
    sel.value = String(i);
    sel.dispatchEvent(new Event("change", { bubbles: true }));
  }
}

function wire(host, box, f, st) {
  const lb = box.querySelector("[role=listbox]");
  const list = (st.answer && st.answer.orderings) || [];
  const tick = (i, only = false) => {
    const id = list[i] && list[i].id;
    if (!id) return;
    let ids = ticked(box).filter((x) => x !== "all");
    if (ticked(box).includes("all")) ids = list.map((o) => o.id);
    ids = only ? [id] : ids.includes(id) ? ids.filter((x) => x !== id) : [...ids, id];
    setTicks(box, ids.sort((a, b) => list.findIndex((o) => o.id === a) - list.findIndex((o) => o.id === b)), true);
  };
  const activate = (i) => {
    st.active = Math.max(0, Math.min(list.length - 1, i));
    st.activeSeen = true;
    if (!lb) return;
    lb.setAttribute("aria-activedescendant", `${lb.id}-${st.active}`);
    lb.querySelectorAll(".sf-mag-opt").forEach((o, k) => o.classList.toggle("sf-mag-active", k === st.active));
    const o = lb.querySelector(`#${CSS.escape(lb.id)}-${st.active}`);
    if (o && o.scrollIntoView) o.scrollIntoView({ block: "nearest" });
    say(box, `Showing ${list[st.active].id} on the 3D view`, st);
    announce(st);
  };
  if (lb) {
    // focus is tracked for the next host (adopt): a list taken out of the page keeps its "focused"; one left by Tab not
    lb.addEventListener("focus", () => { st.focused = true; });
    lb.addEventListener("blur", () => { setTimeout(() => { if (lb.isConnected) st.focused = false; }, 0); });
    lb.addEventListener("click", (e) => {
      const o = e.target.closest("[role=option]");
      if (!o) return;
      st.active = Number(o.dataset.i);
      tick(st.active);
    });
    lb.addEventListener("mouseover", (e) => {
      const o = e.target.closest("[role=option]");
      if (o && Number(o.dataset.i) !== st.active) activate(Number(o.dataset.i));
    });
    lb.addEventListener("keydown", (e) => {
      st.focused = true;          // a key reached the list: it has the focus (a focus event may not have come)
      const k = e.key;
      if (k === "ArrowDown") activate(st.active + 1);
      else if (k === "ArrowUp") activate(st.active - 1);
      else if (k === "Home") activate(0);
      else if (k === "End") activate(list.length - 1);
      else if (k === " " || k === "Spacebar") tick(st.active);
      else if ((k === "a" || k === "A") && (e.ctrlKey || e.metaKey)) setTicks(box, list.slice(0, MAX_WRITE).map((o) => o.id), true);
      else if (k === "Enter") { /* Enter never writes */ }
      else return;
      e.preventDefault();
      e.stopPropagation();
    });
  }
  box.querySelectorAll("[data-mag-all]").forEach((b) => b.addEventListener("click", () => setTicks(box, list.slice(0, MAX_WRITE).map((o) => o.id), true)));
  box.querySelectorAll("[data-mag-set]").forEach((b) => b.addEventListener("click", () => {
    let set = {};
    try { set = JSON.parse(b.dataset.magSet); } catch (x) { set = {}; }
    setRows(host, set);
  }));
}

/** Batch Setup: the rule for every file, never one structure's ids; Custom and "A supercell…" grayed. */
function drawBatch(host, box, f) {
  const cur = (() => { try { return JSON.parse((partOf(box) || {}).value || "null"); } catch (x) { return null; } })();
  const first = typeof cur === "string" && cur.startsWith("first:") ? cur.slice(6) : "";
  // the two radios name their group by one element (aria-labelledby: the group's name, then their own words), so a
  // screen reader hears them as one choice with the count's box beside the second
  const gid = "sf-mag-rule-name";
  box.innerHTML = `<div class="sf-mag-batch" role="radiogroup" aria-labelledby="${gid}"><span id="${gid}" hidden>${esc(f.label || "Orderings")}</span>`
    + `<label><input type="radio" name="sf-mag-rule" value="all" aria-labelledby="${gid} sf-mag-rule-all"${cur === "all" || !first ? " checked" : ""}> <span id="sf-mag-rule-all">All</span></label> `
    + `<label><input type="radio" name="sf-mag-rule" value="first" aria-labelledby="${gid} sf-mag-rule-first"${first ? " checked" : ""}> The first `
    + `<input type="text" inputmode="numeric" class="sf-mag-n" aria-label="How many orderings for each structure" value="${esc(first || "1")}"> for each structure`
    + `<span id="sf-mag-rule-first" hidden>The first n for each structure</span></label></div>`;
  const put = () => {
    const r = box.querySelector("input[name=sf-mag-rule]:checked");
    const n = Math.max(1, parseInt((box.querySelector(".sf-mag-n") || {}).value, 10) || 1);
    const p = partOf(box);
    if (!p) return;
    p.value = JSON.stringify(r && r.value === "first" ? `first:${n}` : "all");
    p.dispatchEvent(new Event("change", { bubbles: true }));
  };
  box.addEventListener("change", (e) => { if (e.target !== partOf(box)) { e.stopPropagation(); put(); } });
  // grayed as every entry a form does not offer (schema_form.js entry, grayedHtml): "(not available)" in its text, the
  // reason as its title and as the row's "Grayed:" line
  for (const key of ["magnetic.order", "magnetic.cell"]) {
    const row = host.querySelector(`.sf-field[data-key="${CSS.escape(key)}"]`);
    const sel = row && row.querySelector("select[data-part]");
    if (!sel) continue;
    let off = false;
    for (const o of sel.options) {
      if (!/^(Custom|A supercell)/.test(o.textContent.replace(/^\d+ - /, ""))) continue;
      o.disabled = true; o.title = BATCH_GRAYED; off = true;
      if (!o.textContent.endsWith(" (not available)")) o.textContent += " (not available)";
    }
    if (off && !row.querySelector(".sf-grayed[data-mag-batch]")) {
      const p = document.createElement("p");
      p.className = "sf-grayed";
      p.dataset.magBatch = "";
      p.textContent = `Grayed: ${BATCH_GRAYED}`;
      row.appendChild(p);
    }
  }
}

/* ---------------------------------------------------------------- what the 3D view reads */
function patternOf(st) {
  if (!st || !st.ctx) return null;
  const order = valueOf(st.ctx, "magnetic.order");
  if (!order || order === "nonmagnetic") return null;
  const path = requestRef(st.ctx).path || null;
  if (order === "custom") {
    // the server's pattern on the cell (the rows' values, the file's signs and the table's sizes, as written)
    const c = ((st.answer && st.answer.orderings) || [])[0];
    const m = valueOf(st.ctx, "magnetic.moments");
    if (c && c.id === "CUSTOM" && c.preview) {
      // the signs as set, not as the server turned them over (turnOf)
      const p = c.preview, t = turnOf(st.answer, m);
      return { order, id: c.id, path, signs: (c.signs || []).map((s) => s * t), multiple: c.multiple, cell: p.cell || null,
        numbers: p.numbers || null, cart: p.cart || null, arrows: (p.arrows || []).map(([i, v]) => [i, v * t]) };
    }
    return m ? { order, id: "CUSTOM", path, moments: { ...m } } : null;
  }
  const list = (st.answer && st.answer.orderings) || [];
  // an answer of the order before (the new one is on its way) sets no pattern
  if (!list.length || list.some((x) => x.class && x.class !== order)) return null;
  let o = list[0];
  if (order !== "ferromagnetic") {
    const host = [...document.querySelectorAll(".sf-mag-host")].find(Boolean);
    const ids = host ? ticked(host) : [];
    o = list[st.active] && st.activeSeen ? list[st.active] : list.find((x) => ids.includes(x.id)) || list[st.active] || null;
  }
  if (!o) return null;
  const p = o.preview || {};
  // the starting moment of each magnetic site of the opened structure (Edit as Custom takes them with the signs)
  const sizes = ((st.answer && st.answer.sites) || []).filter((r) => r.magnetic).map((r) => ({ atoms: [...r.atoms], moment: r.moment }));
  return { order, id: o.id, path, signs: [...(o.signs || [])], multiple: o.multiple, cell: p.cell || null,
    numbers: p.numbers || null, cart: p.cart || null, arrows: p.arrows || [], sizes };
}

function announce(st) {
  const p = patternOf(st);
  const key = JSON.stringify(p);
  st.pattern = key;
  LAST = st;
  if (key === ANNOUNCED) return;
  ANNOUNCED = key;
  window.dispatchEvent(new CustomEvent("mace-magnetic-pattern", { detail: p }));
}

/** The atoms and signs of what the Setup pane now sets (§4.5): the active entry of the list, else the first ticked
 * one; the ferromagnetic state; Custom's moments; null when the order is unset or Nonmagnetic. `doc` is the
 * document the pane is about (the pane draws one document's form at a time). */
export function currentPattern(doc) {
  void doc;
  return patternOf(LAST);
}

/* ---------------------------------------------------------------- Flip and Edit as Custom (MAG-SPEC §4.4) */
/** The 3D view's selection as atom numbers (1-based), of the structure document shown now. */
export function selected() {
  const E = window.__maceEd, ed = E && E.active ? E.active() : null;
  return ed && ed.selection ? [...ed.selection].map((i) => i + 1).sort((a, b) => a - b) : [];
}

/** Custom's answer now (its sites with their atoms and links, the pattern on the cell), or null. */
export function answerNow() {
  const st = LIVE, c = st && st.answer && (st.answer.orderings || [])[0];
  return c && c.id === "CUSTOM" ? st.answer : null;
}

/** -1 when Custom's answer shows the moments set turned over as a whole, else 1: the server turns the pattern over
 * when the first magnetic atom's starting moment is negative (its arrows and signs; the sites keep their sizes).
 * `map`: the moments set ({element, site label or atom number: μB}), an atom's own key before its site's and its
 * element's. */
function turnOf(answer, map) {
  const rows = ((answer && answer.sites) || []).filter((r) => r.magnetic && r.moment > 0);
  const first = Math.min(...rows.flatMap((r) => r.atoms));
  const row = rows.find((r) => r.atoms.includes(first));
  if (!row) return 1;
  for (const k of [String(first), row.label, row.element]) {
    if (k === undefined || k === null || !Object.prototype.hasOwnProperty.call(map || {}, k)) continue;
    const v = Number(map[k]);
    if (v) return v < 0 ? -1 : 1;
  }
  return 1;
}

/** What flipping the selected atoms does to Custom's moments (`map`: {element, site label or atom number: μB}).
 * {state: "none", reason} when no selected atom has a starting moment; {state: "split", element, n, G} when the
 * selection holds some of the atoms of a row whose atoms are symmetry-equivalent and not yet set one by one (the
 * warning first: `opts.split` true once its button was pressed); else {state: "flip", next, names}. A row whose atoms
 * are all selected changes its sign under its own key; otherwise its atoms are set one by one, the selected ones
 * flipped. `answer`: Custom's answer (answerNow). */
export function flipPlan(map, atoms, answer, opts = {}) {
  const rows = ((answer && answer.sites) || []).filter((r) => r.magnetic && r.moment > 0);
  const c = answer && (answer.orderings || [])[0];
  // each atom's sign now: the answer's arrows, turned back when the server turned the moments set over
  const turn = turnOf(answer, map);
  const signs = new Map((((c && c.preview) || {}).arrows || []).map(([i, v]) => [i + 1, v * turn > 0 ? 1 : -1]));
  const mag = new Set(rows.flatMap((r) => r.atoms));
  const sel = (atoms || []).filter((a) => mag.has(a));
  if (!sel.length) return { state: "none", reason: NO_MAGNETIC };
  const own = (a) => Object.prototype.hasOwnProperty.call(map || {}, String(a));
  const next = { ...(map || {}) }, names = [];
  for (const r of rows) {
    const hit = r.atoms.filter((a) => sel.includes(a));
    if (!hit.length) continue;
    const whole = hit.length === r.atoms.length;
    if (!whole && r.linked && r.atoms.length > 1 && !opts.split && !hit.every(own)) {
      return { state: "split", element: r.element, n: r.atoms.length, G: ((answer && answer.parent) || {}).symbol || "" };
    }
    const value = (a) => (signs.get(a) || 1) * r.moment;
    const one = new Set(r.atoms.map(value)).size === 1;
    // the key the row is set under: its site label, its element when it holds every atom of that element, else none
    const key = r.label || (rows.filter((x) => x.element === r.element).length === 1 ? r.element : null);
    if (whole && one && key) {
      for (const a of r.atoms) delete next[String(a)];
      next[key] = -value(r.atoms[0]);
    } else {
      for (const a of r.atoms) next[String(a)] = hit.includes(a) ? -value(a) : value(a);
    }
    names.push(...hit.map((a) => `${r.element}${a}`));
  }
  return { state: "flip", next, names };
}

/** The buttons under the rows: in the rows' `data-mag-actions` container (made here, under Starting moments or the
 * order's row, when the form has none). */
function actions(host, st, order) {
  const custom = order === "custom", listed = LISTED.includes(order);
  let box = host.querySelector("[data-mag-actions]");
  if (!custom && !listed) { if (box && box.dataset.magOwn) box.remove(); return; }
  if (!box) {
    const row = host.querySelector(`.sf-field[data-key="${custom ? "magnetic.moments" : "magnetic.order"}"]`);
    if (!row) return;
    box = document.createElement("div");
    box.className = "sf-mag-actions";
    box.dataset.magActions = "";
    box.dataset.magOwn = "1";
    row.appendChild(box);
  }
  const why = `sf-mag-why-${st.id}`;
  box.innerHTML = custom
    ? `<button type="button" class="tb-btn-text sm" data-mag-flip aria-describedby="${why}">${FLIP}</button><span class="sf-meta" id="${why}" hidden></span>`
    : `<button type="button" class="tb-btn-text sm" data-mag-custom aria-describedby="${why}">${AS_CUSTOM}</button><span class="sf-meta" id="${why}" hidden></span>`;
  box.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    if (b.getAttribute("aria-disabled") === "true") return;
    b.dispatchEvent(new CustomEvent("mace-magnetic-action", { bubbles: true, detail: { kind: b.hasAttribute("data-mag-flip") ? "flip" : "custom" } }));
  }));
  paintActions();
}

/** Flip is offered while a selected atom has a starting moment (its sentence otherwise); Edit as Custom while a
 * pattern is set. */
function paintActions() {
  const st = LIVE;
  if (!st || !st.host || !st.host.isConnected) return;
  const flip = st.host.querySelector("[data-mag-flip]");
  if (flip) {
    const a = answerNow(), plan = a ? flipPlan({}, selected(), a) : { state: "none", reason: NO_MAGNETIC };
    const off = plan.state === "none";
    flip.setAttribute("aria-disabled", String(off));
    flip.classList.toggle("disabled", off);
    flip.title = off ? plan.reason : "";
    const line = st.host.querySelector(`#sf-mag-why-${st.id}`);
    if (line) line.textContent = off ? plan.reason : "";
  }
  // Edit as Custom as Flip: grayed with its reason as its tooltip and its description (words rule 9)
  const ec = st.host.querySelector("[data-mag-custom]");
  if (ec) {
    const off = !patternOf(st);
    ec.setAttribute("aria-disabled", String(off));
    ec.classList.toggle("disabled", off);
    ec.title = off ? NO_PATTERN : "";
    const line = st.host.querySelector(`#sf-mag-why-${st.id}`);
    if (line) line.textContent = off ? NO_PATTERN : "";
  }
}
document.addEventListener("mace-selection", paintActions);

/** What decides "Flip selected" now (tests read it): the form mounted last and whether it is in the page, its request
 * key, whether its answer is on its way, the answer's first entry, the magnetic sites, the selection, the plan and
 * the button's aria-disabled. */
export function actionState() {
  const st = LIVE, a = answerNow(), sel = selected(), b = st && st.host ? st.host.querySelector("[data-mag-flip]") : null;
  const first = st && st.answer ? ((st.answer.orderings || [])[0] || {}).id || null : null;
  return { live: !!st, connected: !!(st && st.host && st.host.isConnected), key: st ? st.key : null, busy: st ? !!st.busy : null,
    error: st ? st.error || "" : null, answer: first, custom: !!a, selected: sel,
    sites: a ? a.sites.filter((r) => r.magnetic).map((r) => [r.element, r.atoms, r.moment, r.linked]) : null,
    plan: a ? flipPlan({}, sel, a).state : "none", button: b ? b.getAttribute("aria-disabled") : null,
    buttons: document.querySelectorAll("#inspector .setup [data-mag-flip]").length,
    copies: window.__maceMagneticCopies || 0 };
}
// the browser cases read actionState through the copy the page runs (a test's own import could load another), and how
// many copies of this module the page has evaluated (one: a second copy would hold a form the other cannot see)
window.__maceMagneticCopies = (window.__maceMagneticCopies || 0) + 1;
window.__maceMagnetic = { actionState };
