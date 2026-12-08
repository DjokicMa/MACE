/* The generic option form (CODES contract section 11): draws a mace.optionform/1 JSON into the
 * element it is given and reports the values typed there. It knows no route and makes no request:
 * the host posts the values to its own server endpoint, which validates them and answers a new
 * form (J1). Defaults and choices always come from that JSON (J3); only visible_when is evaluated
 * here, on every input, with the semantics of mace/core/options.py (tests/data/when_cases.json).
 *
 *   const form = render(host, specJSON, values, (values, {refresh}) => ..., opts);
 *   form.update(specJSON); form.values(); form.destroy();
 *
 * opts (optional; UX-4a §1.1): tiers (true: a section with an Advanced row gets its Basic / Advanced switch),
 * numbers (form.host === "setup": "<n> - <label>" list entries, as the CLI's numbered questions), unitsAfter
 * (form.host === "setup": a field's unit after it and its label without it, as CRYSTAL's rows), defaultLine
 * ("all"; "unset" for a Builder form: only "Not set:" lines), segments (false: a 2-4 entry list as a segmented
 * control), singleLine (false: a text field as one monospace line), onAxis(axis, value) (the axis rows; without it
 * none is drawn), tierKey (the code name of the switch state; "builder:<kind id>" for a Builder form), species (the
 * open structure's element symbols, one element_map row each; a site_map field's own "sites" list splits an element
 * whose sites carry several CIF labels into one row per label), files(key) (a file field's own list for Choose…,
 * or null for the served folder's files).
 */
import * as TIER from "./section_tier.js";

const NAME = "mace.optionform";
const MAJOR = 1;
const STYLE = `
.sf-form { display: flex; flex-direction: column; gap: 6px; }
.sf-refusals, .sf-subs { margin: 0; padding: 6px 8px 6px 22px; border-radius: 4px; }
.sf-refusals { border: 1px solid color-mix(in srgb, var(--danger, #c33) 50%, transparent); }
.sf-subs { border: 1px solid var(--border, #ccc); }
.sf-sec { border-top: 1px solid var(--border, #ccc); padding-top: 4px; }
.sf-sec > summary, .sf-sec > :is(h3, h4) { font-weight: 600; margin: 2px 0; cursor: default; }
.sf-field { display: grid; grid-template-columns: 132px minmax(0, 1fr); column-gap: 8px; align-items: center; padding: 3px 0; }
.sf-field[hidden] { display: none; }
.sf-field > .sf-ctl { display: flex; gap: 4px; align-items: center; min-width: 0; flex-wrap: wrap; }
.sf-field > .sf-meta, .sf-field > .sf-grayed { grid-column: 2; font-size: 0.86em; color: var(--text-3); margin: 1px 0 0; }
.sf-ctl input[type=text], .sf-ctl input[type=number], .sf-ctl select, .sf-ctl textarea { min-width: 0; flex: 1 1 6em; }
.sf-ctl .sf-part { flex: 1 1 3em; }
.sf-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 2px; flex: 1 1 auto; }
.sf-json { white-space: pre-wrap; word-break: break-all; }
`;

// a form with a layout only (a form without one draws with STYLE alone, as before)
const LAYOUT_STYLE = `
.sf-exp { border-top: 0; margin: 2px 0 0; }
.sf-exp > summary { font-weight: 500; cursor: pointer; }
.sf-kadd { display: grid; grid-template-columns: 132px minmax(0, 1fr) auto; column-gap: 8px; align-items: center; padding: 3px 0; }
.sf-kadd input { min-width: 0; }
.sf-ktype { grid-column: 2; font-size: 0.86em; color: var(--text-3); }
.sf-sec-note > .sf-sec-h > :is(h3, h4), .sf-sec-note > .sf-note { color: var(--text-3); }
.sf-sec-note > .sf-note { margin: 0 0 4px; font-size: 0.86em; }
`;

// the controls of the UX contract (UX-4a): CRYSTAL's yes/no switch, the per-section Basic / Advanced switch, the
// element table, the one-line text field; here and not in setup.css so a Builder dialog draws them the same
const UX_STYLE = `
.sf-sec-h { display: flex; align-items: center; gap: 8px; margin: 2px 0; min-height: 26px; }
.sf-sec-h > :is(h3, h4) { flex: 1 1 auto; min-width: 0; margin: 0; font-size: 1em; font-weight: 600; }
.sf-sec-h .su-tier { flex: none; margin-left: auto; }
.sf-sec-h .su-tier button { min-height: 22px; padding: 0 var(--s-2); font-size: var(--fs-xs); }
.sf-sec-h .su-tier[hidden] { display: none; }
.sf-sec[data-su-tier="basic"] [data-sf-tier="advanced"]:not(.changed) { display: none; }
.sf-sec > .tier-more { margin-top: 2px; }
.sf-field.changed > label { font-weight: 600; }
.sf-form .su-switch { display: inline-flex; align-items: center; gap: 8px; cursor: pointer; font-size: 0.93em; color: var(--text-2, inherit); }
.sf-form .su-switch input { appearance: none; width: 30px; height: 18px; border-radius: 9px; background: var(--border-strong); position: relative;
  cursor: pointer; margin: 0; flex: none; transition: background var(--dur-2, .15s) var(--ease, ease); }
.sf-form .su-switch input::after { content: ""; position: absolute; top: 2px; left: 2px; width: 14px; height: 14px; border-radius: 50%;
  background: var(--surface, #fff); box-shadow: var(--e1, none); transition: transform var(--dur-2, .15s) var(--ease, ease); }
.sf-form .su-switch input:checked { background: var(--accent); }
.sf-form .su-switch input:checked::after { transform: translateX(12px); }
.sf-form .su-switch.sf-unset input::after { transform: translateX(6px); }
.sf-form .su-switch input:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
.sf-mono { font-family: var(--font-mono, ui-monospace, monospace); }
.sf-emap { border-collapse: collapse; flex: 1 1 auto; }
.sf-emap th { text-align: left; font-weight: 500; padding: 1px 0 1px 8px; white-space: nowrap; width: 1%; }
.sf-emap td { padding: 1px 0; }
.sf-emap input { width: 100%; min-width: 4em; box-sizing: border-box; }
.sf-custom { grid-column: 1 / -1; padding-left: 12px; border-left: 2px solid var(--border, #ccc); margin: 2px 0 0; }
.sf-custom > .sf-field { grid-template-columns: 118px minmax(0, 1fr); }
.sf-units { white-space: nowrap; }
.sf-ctl > .su-unit { flex: none; min-width: 3em; color: var(--text-3); font-size: var(--fs-sm); }
.sf-ctl select { text-overflow: ellipsis; }
`;

// setup/magnetic.js, once a form with an `orderings` field has loaded it
let MAGNETIC = null;

// per code and calculation: the open folds and the added key rows of its layout form (this page only)
const KEPT = new Map();
function kept(spec) {
  const s = spec.subject || {}, k = `${s.code}|${s.calc_type}`;
  if (!KEPT.has(k)) KEPT.set(k, { opened: new Set(), added: new Set() });
  return KEPT.get(k);
}
// per code and calculation: the merged questions left on their Custom… entry (this page only)
const CUSTOM = new Map();
function customOf(spec) {
  const s = spec.subject || {}, k = `${s.code}|${s.calc_type}`;
  if (!CUSTOM.has(k)) CUSTOM.set(k, new Set());
  return CUSTOM.get(k);
}

const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ESC[c]);
const slug = (key) => String(key).replace(/[^A-Za-z0-9_-]/g, "_");

/* ---------------------------------------------------------------- visible_when */
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const isScalar = (v) => v === null || typeof v === "boolean" || typeof v === "string" || isNum(v);
/** JSON scalars only; a bool equals only a bool, numbers by value (Python's _scalar_eq). */
const scalarEq = (a, b) => isScalar(a) && isScalar(b) && a === b;

/** The value of a `When` (CODES section 8) over `mapping` ({"axis:..": v, "field:..": v, "ctx:..": v});
 * a missing key reads as null, `lt`..`ge` are false for anything but a finite number. */
export function evalWhen(when, mapping) {
  if (when === null || when === undefined) return true;
  const op = when.op, parts = when.parts || [];
  if (op === "all") return parts.every((p) => evalWhen(p, mapping));
  if (op === "any") return parts.some((p) => evalWhen(p, mapping));
  if (op === "not") return !evalWhen(parts[0], mapping);
  const m = mapping || {};
  const v = Object.prototype.hasOwnProperty.call(m, when.ref) && m[when.ref] !== undefined ? m[when.ref] : null;
  const value = when.value === undefined ? null : when.value;
  if (op === "eq") return scalarEq(v, value);
  if (op === "in") return Array.isArray(value) && value.some((item) => scalarEq(v, item));
  if (op === "set") return v !== null;
  if (op === "true") return v === true;
  if (!isNum(v)) return false;
  if (op === "lt") return v < value;
  if (op === "le") return v <= value;
  if (op === "gt") return v > value;
  if (op === "ge") return v >= value;
  return false;
}

/* ---------------------------------------------------------------- values */
const TRIPLES = { triple_i: "int", vec3f: "float" };
const NUMBERS = { int: "int", seed: "int", float: "float" };

function num(text, kind) {
  const t = String(text).trim();
  if (t === "") return undefined;
  if (kind === "int") return /^[+-]?\d+$/.test(t) ? parseInt(t, 10) : t;
  const x = Number(t);
  return Number.isFinite(x) ? x : t;
}

/** The values of a Setup form as they are posted: a number typed in a field (`typed`: its keys) is in the field's
 * display unit, so it goes with that unit ({value, unit}; the server converts it the way the code's flag does,
 * FC3 #17); a merged question's pick (the server's own canonical values), a Builder form and every other value as
 * they are. */
function posted(user, fields, host, typed) {
  const out = { ...user };
  // a grayed field (the code does not run it here: its `grayed` reason) posts nothing, whatever was typed before; nor
  // does a field another row sets (its `locked` reason: Spin polarized under Nonmagnetic)
  for (const f of fields) if (grayedOf(f) || lockedOf(f)) delete out[f.key];
  if (host !== "setup") return out;
  for (const f of fields) {
    if (typed.has(f.key) && f.units && NUMBERS[f.type] && typeof out[f.key] === "number") out[f.key] = { value: out[f.key], unit: f.units };
  }
  return out;
}

/** A posted value back as the form holds it (the number of a {value, unit} post). */
function typedOf(v) {
  return v && typeof v === "object" && !Array.isArray(v) && Object.keys(v).length === 2 && "value" in v && "unit" in v ? v.value : v;
}

function shown(v) {
  if (v === null || v === undefined) return "";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

/** The text a field shows for its resolved value when nothing is typed: the form's own display text (values_display,
 * else default.display; UX-1 §1.3), never formatted here; the raw value only for a form without those keys. */
function shownDefault(f, cx) {
  const vd = cx && cx.vd && Object.prototype.hasOwnProperty.call(cx.vd, f.key) ? cx.vd[f.key] : undefined;
  if (typeof vd === "string") return vd;
  const d = f.default || {};
  if (typeof d.display === "string" && d.value !== null && d.value !== undefined) return d.display;
  return shown(d.value);
}

/** What a field's controls hold now, as the canonical GUI JSON value (undefined: nothing typed). */
function read(row, f) {
  const parts = [...row.querySelectorAll("[data-part]")];
  const t = f.type;
  if (t === "bool") return parts[0].checked;
  if (t === "choice" || t === "dynamic_choice") {
    const i = parts[0].value;
    return i === "" ? undefined : (f.choices || [])[Number(i)].value;
  }
  if (NUMBERS[t]) return num(parts[0].value, NUMBERS[t]);
  if (TRIPLES[t] || t === "matrix3i" || t === "range") {
    const kind = TRIPLES[t] || (t === "range" ? ((f.constraints || {}).item_type === "int" ? "int" : "float") : "int");
    const xs = parts.map((p) => num(p.value, kind));
    if (xs.every((x) => x === undefined)) return undefined;
    const v = xs.map((x) => (x === undefined ? null : x));
    if (t === "matrix3i") return [v.slice(0, 3), v.slice(3, 6), v.slice(6, 9)];
    if (t === "range") return { min: v[0], max: v[1], step: v[2] };
    return v;
  }
  if (t === "elements" || t === "atoms") {
    const items = parts[0].value.split(/[\s,]+/).filter(Boolean);
    if (!items.length) return undefined;
    return t === "atoms" ? items.map((x) => num(x, "int")) : items;
  }
  if (t === "element_map" && parts.length === 1 && "free" in parts[0].dataset) return freeMapValue(parts[0].value);
  if (t === "orderings") {
    // the list's ticked ids (magnetic.js keeps them in the field's <data> part as JSON); none ticked is not set
    try { const v = JSON.parse(parts[0].value || "null"); return Array.isArray(v) && v.length ? v : typeof v === "string" && v ? v : undefined; } catch (x) { return undefined; }
  }
  if (t === "element_map" || t === "site_map") {
    // {symbol or site label: number} of the rows with a value; an empty row is not set (it posts nothing)
    const out = {};
    for (const p of parts) { const x = num(p.value, "float"); if (x !== undefined) out[p.dataset.el] = x; }
    return Object.keys(out).length ? out : undefined;
  }
  const s = parts[0].value;
  return s === "" ? undefined : s;
}

/* ---------------------------------------------------------------- widgets */
function attrs(f, id, extra = "") {
  const c = f.constraints || {};
  const lim = NUMBERS[f.type] || TRIPLES[f.type] || f.type === "range" || f.type === "matrix3i"
    ? `${c.min !== undefined ? ` min="${esc(c.min)}"` : ""}${c.max !== undefined ? ` max="${esc(c.max)}"` : ""}${c.step !== undefined ? ` step="${esc(c.step)}"` : ""}` : "";
  const unit = f.describedBy ? ` aria-describedby="${esc(f.describedBy)}"` : "";   // the unit after the field
  // a grayed field: its control disabled (fieldHtml puts the reason on the control's box as its title, and adds the
  // reason's help line; a list keeps its entry's text as its own title, as every list)
  const off = grayedOf(f) || lockedOf(f) ? ` disabled aria-disabled="true"` : "";
  return `id="${esc(id)}" data-part${lim}${unit}${off}${extra}`;
}

/** A list entry's text: "<n> - <label>" when the form's lists are numbered (README rule 10) and the entry has one;
 * an entry the code does not offer adds "(not available)" (README rule 3: a select's option has no reliable tooltip;
 * the full reason is its title and, in a Setup pane, the row's "Grayed:" line, so a narrow list cuts nothing). */
const entry = (c, numbers) => (numbers && c.num !== null && c.num !== undefined ? `${c.num} - ${c.label}` : c.label)
  + (c.offered === false ? " (not available)" : "");

/** A field the code does not run here: its `grayed` reason ("" for any other field). */
const grayedOf = (f) => (f && typeof f.grayed === "string" ? f.grayed : "");

/** A field another row sets (Spin polarized under Magnetic order Nonmagnetic, MAG-SPEC §4.1): its `locked` reason,
 * drawn read-only at the form's value with the reason as its line; "" for any other field. */
const lockedOf = (f) => (f && typeof f.locked === "string" ? f.locked : "");

/** A Setup row's note for its grayed entries: each distinct full reason once, as "Grayed: <reason>". */
const grayedHtml = (cs) => [...new Set((cs || []).filter((c) => c.offered === false).map((c) => c.reason || c.short || ""))]
  .filter(Boolean).map((r) => `<p class="sf-grayed">Grayed: ${esc(r)}</p>`).join("");

/** A choice list (UX-4a §1.2): the resolved value selected (no "Default" entry: the default line says it), numbered
 * entries in their groups, an empty group as one disabled caption line, unavailable entries disabled with their
 * caption in the text and the full reason as their title; a required list with no value starts on "Choose …"; the
 * list's title is the selected entry's text (a long one is cut short with an ellipsis). */
function choiceHtml(f, id, user, has, dflt, cx) {
  const cs = f.choices || [], o = cx.o;
  const cur = has ? user : dflt;
  const at = cs.findIndex((c) => scalarEq(c.value, cur));
  const groups = Array.isArray(f.groups) ? f.groups : [];
  if (o.segments && !groups.length && cs.length >= 2 && cs.length <= 4) {
    const bs = cs.map((c, i) => {
      const tip = c.title || (c.offered ? "" : c.reason || "");
      return `<button type="button" role="radio" data-seg-i="${i}" aria-checked="${i === at}"${c.offered ? "" : ' aria-disabled="true"'}${tip ? ` title="${esc(tip)}"` : ""}>${esc(c.label)}</button>`;
    }).join("");
    return `<span class="segment sf-seg" role="radiogroup" id="${esc(id)}" aria-label="${esc(f.label || f.key)}">${bs}</span>`;
  }
  const opt = (c, i) => `<option value="${i}"${i === at ? " selected" : ""}${c.offered ? "" : " disabled"}`
    + `${(c.offered ? c.note : c.reason) ? ` title="${esc(c.offered ? c.note : c.reason)}"` : ""}>${esc(entry(c, o.numbers))}</option>`;
  let head = "", now = at >= 0 ? entry(cs[at], o.numbers) : "";
  if (at < 0) {
    now = cur !== null && cur !== undefined ? shownDefault(f, cx) || shown(cur)
      : grayedOf(f) ? "Not applicable" : f.required ? `Choose ${String(f.label || f.key).toLowerCase()}…` : "Not set";
    head = `<option value="" selected${cur !== null && cur !== undefined || f.required ? " disabled" : ""}>${esc(now)}</option>`;
  }
  let body;
  if (!groups.length) body = cs.map(opt).join("");
  else {
    const multi = groups.length > 1, done = new Set();
    body = groups.map((g, gi) => {
      const vals = Array.isArray(g.values) ? g.values : [];
      const label = o.numbers && multi ? `${gi + 1} - ${g.label}` : g.label;
      const inner = vals.map((v) => cs.findIndex((c) => scalarEq(v, c.value))).filter((i) => i >= 0).map((i) => [cs[i], i]);   // the group's order, as the CLI lists it
      inner.forEach(([, i]) => done.add(i));
      if (!inner.length) {
        // a group the code has no entry in keeps its place and number, grayed with its caption (README rule 3)
        const cap = g.short || g.caption || "not available";
        return `<optgroup label="${esc(label)}"><option value="" disabled title="${esc(cap)}">${esc(cap)}</option></optgroup>`;
      }
      return `<optgroup label="${esc(label)}">${inner.map(([c, i]) => opt(c, i)).join("")}</optgroup>`;
    }).join("") + cs.map((c, i) => (done.has(i) ? "" : opt(c, i))).join("");
  }
  return `<select ${attrs(f, id)} title="${esc(now)}">${head}${body}</select>`;
}

/** One number input per element of the open structure (QE's starting magnetization per element; issue 39); a
 * site_map row per CIF site label where an element's sites carry several ("Ni1 (Ni)", "Ni2 (Ni)"), so the two sites
 * of an antiferromagnet take opposite values. */
function elementMapHtml(f, id, user, has, dflt, cx) {
  // a map that may add elements (SQS's fractions, F456-79), in a Builder form: a row per element given or picked,
  // each picked one with Remove, and "Add" opens the periodic-table picker (as an elements field's Add); its text
  // form ("Cu=0.5, Au=0.5", a value kept from before) is drawn as its rows
  const adds = !!(f.adds_elements && cx.o && cx.o.pickElements);
  const was = (has ? user : dflt) || {}, cur = adds && typeof was === "string" ? freeMapValue(was) || {} : was;
  if (f.type === "element_map" && !(cx.species && cx.species.length) && !adds) return freeMapHtml(f, id, cur);
  const given = Object.keys(typeof cur === "object" ? cur : {});
  const sites = f.type === "site_map" && Array.isArray(f.sites) ? f.sites : [];
  const syms = cx.species && cx.species.length ? cx.species : sites.length ? [...new Set(sites.map((s) => s.element))] : adds ? [] : given;
  if (!syms.length && !adds) {
    return `<span class="sf-meta">Open a structure to set a value per element${f.type === "site_map" ? " or site" : ""}</span>`;
  }
  // [key, the row's name, the structure's moment there]: an element with one label (or none) keeps its element row
  const keys = syms.flatMap((el) => {
    const own = sites.filter((s) => s.element === el);
    if (own.length > 1) return own.map((s) => [s.label, `${s.label} (${el})`, s.moment]);
    return [[el, el, own.length === 1 ? own[0].moment : undefined]];
  });
  for (const k of given) if (!keys.some(([key]) => key === k)) keys.push([k, k, undefined]);     // a value no row names
  const picked = adds ? ((cx.mapAdded || {})[f.key] || new Set()) : null;
  if (adds) for (const k of picked) if (!keys.some(([key]) => key === k)) keys.push([k, k, undefined]);
  const own = new Set(syms), label = f.label || f.key;
  const rows = keys.map(([s, name, m], i) => {
    const v = cur && Object.prototype.hasOwnProperty.call(cur, s) ? shown(cur[s]) : "";
    // an unset row says what is written there: the structure's moment (a magnetic CIF's), else nothing set
    const ph = typeof m === "number" ? `From the structure: ${shown(m)} μB` : "Not set";
    const rm = adds && !own.has(s)
      ? ` <button type="button" class="sf-reset" data-sf-mapdel="${esc(s)}" aria-label="${esc(`${label}: remove ${name}`)}">Remove</button>` : "";
    // the input in the control column, as every row's, and its element or site after it (as a unit is)
    return `<tr><td><input type="text" inputmode="decimal" data-el="${esc(s)}" aria-label="${esc(label)} ${esc(name)}"`
      + ` ${attrs(f, i ? `${id}-${i}` : id)} value="${esc(v)}" placeholder="${esc(ph)}"></td><th scope="row">${esc(name)}${rm}</th></tr>`;
  }).join("");
  const add = adds ? `<button type="button" class="tb-btn-text sf-chip-add" data-sf-mapadd="${esc(f.key)}" aria-label="${esc(`${label}: add an element`)}">Add</button>` : "";
  return `<table class="sf-emap"><tbody>${rows}</tbody></table>${add}`;
}

/** With no structure open (a Builder kind that builds from nothing: PyXtal's composition), an element map is typed
 * as Element=value pairs, "Na=4, Cl=4", as on the CLI; the pairs post as the map, a text that is not pairs as typed
 * (the server says why). */
function freeMapHtml(f, id, cur) {
  const v = typeof cur === "string" ? cur : Object.entries(cur).map(([el, x]) => `${el}=${shown(x)}`).join(", ");
  return `<input type="text" data-free ${attrs(f, id)} aria-label="${esc(f.label || f.key)}" value="${esc(v)}"`
    + ` placeholder="Element=value pairs: Na=4, Cl=4">`;
}

function freeMapValue(text) {
  const tokens = text.split(/[\s,;]+/).filter(Boolean);
  if (!tokens.length) return undefined;
  const out = {};
  for (const tok of tokens) {
    const m = /^([A-Za-z]{1,3})=(.+)$/.exec(tok);
    const x = m ? num(m[2], "float") : undefined;
    if (typeof x !== "number") return text;
    out[m[1]] = x;
  }
  return out;
}

function control(f, id, user, has, dflt, cx) {
  const t = f.type;
  const ph = (x) => (x === null || x === undefined ? "" : ` placeholder="${esc(shown(x))}"`);
  if (t === "bool") {
    // CRYSTAL's switch (panel.js): the row's label names it, the Yes/No text is visual only. An unset toggle is
    // drawn at what the code uses for it (the layout's unset_toggles, the CLI's [Y/n]), else as not set, never No
    const unset = !has && (dflt === null || dflt === undefined);
    const uses = unset && cx ? (cx.unset || {})[f.key] : undefined;
    // a grayed or read-only switch has its reason as its own tooltip too (its description is the reason's line)
    const why = grayedOf(f) || lockedOf(f), tip = why ? ` title="${esc(why)}"` : "";
    if (unset && typeof uses !== "boolean") {
      return `<span class="su-switch sf-unset"><input type="checkbox" role="switch" ${attrs(f, id)}${tip} aria-checked="mixed">`
        + `<span aria-hidden="true" class="sf-yn">Not set</span></span>`;
    }
    const on = has ? user === true : unset ? uses : dflt === true;
    return `<span class="su-switch"><input type="checkbox" role="switch" ${attrs(f, id)}${tip}${on ? " checked" : ""} aria-checked="${on}">`
      + `<span aria-hidden="true" class="sf-yn">${on ? "Yes" : "No"}</span></span>`;
  }
  if (t === "choice" || t === "dynamic_choice") return choiceHtml(f, id, user, has, dflt, cx);
  if (t === "orderings") {
    // the list of a field with a `source` (CODES section 11): drawn by setup/magnetic.js, loaded when a form has one;
    // the ticked ids are kept in a <data> part (a value, not a control: the list itself is the one focus stop)
    const v = has ? user : dflt;
    return `<data ${attrs(f, id)} value="${esc(v === null || v === undefined ? "" : JSON.stringify(v))}"></data>`
      + `<div class="sf-mag-host" data-mag-source="${esc(f.source || "")}" data-mag-key="${esc(f.key)}"></div>`;
  }
  if (t === "element_map" || t === "site_map") return elementMapHtml(f, id, user, has, dflt, cx);
  if (NUMBERS[t]) {
    // the resolved value's own text (3e-4, 0.001), never a placeholder; a text box so the text stays as sent, and one
    // style for every number (no spinners, as CRYSTAL's rows): the keyboard of its kind on a touch screen
    const type = `type="text" inputmode="${NUMBERS[t] === "float" ? "decimal" : "numeric"}"`;
    return `<input ${type} ${attrs(f, id)} value="${esc(has ? shown(user) : shownDefault(f, cx))}">`;
  }
  if (TRIPLES[t] || t === "range") {
    const names = t === "range" ? ["min", "max", "step"] : ["1", "2", "3"];
    const cur = t === "range" ? (has && user ? [user.min, user.max, user.step] : []) : (has && Array.isArray(user) ? user : []);
    const def = t === "range" ? (dflt ? [dflt.min, dflt.max, dflt.step] : []) : (Array.isArray(dflt) ? dflt : []);
    const val = (i) => (has ? cur[i] : def[i]);
    return names.map((n, i) => `<input type="text" inputmode="decimal" class="sf-part" aria-label="${esc(f.label)} ${esc(n)}" ${attrs(f, i ? `${id}-${i}` : id)} value="${esc(shown(val(i)))}">`).join("")
      + presetsHtml(f, has ? cur : def);
  }
  if (t === "matrix3i") {
    const cur = has && Array.isArray(user) ? user.flat() : [], def = Array.isArray(dflt) ? dflt.flat() : [];
    const cells = [];
    for (let i = 0; i < 9; i++) cells.push(`<input type="text" inputmode="numeric" class="sf-part" aria-label="${esc(f.label)} row ${Math.floor(i / 3) + 1} column ${(i % 3) + 1}" ${attrs(f, i ? `${id}-${i}` : id)} value="${esc(shown(cur[i]))}"${ph(def[i])}>`);
    return `<div class="sf-grid">${cells.join("")}</div>`;
  }
  if (t === "elements" && cx.o.pickElements) return elementChipsHtml(f, id, has ? user : dflt);
  if (t === "atoms" && cx.o.pickAtoms && !ATOM_TEXT.has(f.key)) return atomChipHtml(f, id, has ? user : dflt, cx.o.pickAtoms);
  if (t === "elements" || t === "atoms") {
    const join = (x) => (Array.isArray(x) ? x.join(", ") : shown(x));
    if (t === "atoms" && cx.o.pickAtoms) {
      // the selection chip turned into the text field (its edit button); Use Selection turns it back
      return `<input type="text" ${attrs(f, id)} value="${has ? esc(join(user)) : ""}"${ph(dflt === null || dflt === undefined ? null : join(dflt))}>`
        + `<button type="button" class="tb-btn-text sf-usesel" data-sf-usesel="${esc(f.key)}">Use Selection</button>`;
    }
    return `<input type="text" ${attrs(f, id)} value="${has ? esc(join(user)) : ""}"${ph(dflt === null || dflt === undefined ? null : join(dflt))}>`;
  }
  if (t === "text" && cx.o.singleLine) return `<input type="text" class="sf-mono" spellcheck="false" ${attrs(f, id)} value="${has ? esc(shown(user)) : ""}"${ph(dflt)}>`;
  if (t === "text") return `<textarea rows="3" ${attrs(f, id)}${ph(dflt)}>${has ? esc(shown(user)) : ""}</textarea>`;
  if (t === "str") return `<input type="text" ${attrs(f, id)} value="${has ? esc(shown(user)) : ""}"${ph(dflt)}>`;
  if (t === "file") {
    // a path relative to the served folder (the server resolves it inside); Choose… lists the folder's files
    const path = (x) => (x && typeof x === "object" ? x.path : x);
    return `<input type="text" spellcheck="false" ${attrs(f, id)} value="${has ? esc(shown(path(user))) : ""}"${ph(path(dflt))}>`
      + `<button type="button" class="tb-btn-text" data-sf-choose="${esc(f.key)}" aria-label="Choose ${esc(f.label)}">Choose…</button>`;
  }
  return null;
}

/* ---- the Builder's chips (UX-BLD1 §1.1; BUILDER_UX_AUDIT.md §4.0 B3, B7, B12): drawn only when the host passes
 * opts.pickElements / opts.pickAtoms, so a Setup form keeps its text fields; styles in css/builder_form.css */
// the atom fields whose chip was turned into the text field (this page)
const ATOM_TEXT = new Set();

/** A triple's quick picks (the form's `presets`): one button each, "[001]"; a click fills the three boxes. */
function presetsHtml(f, cur) {
  const ps = Array.isArray(f.presets) ? f.presets : [];
  if (!ps.length) return "";
  const text = (p) => `[${p.join(p.every((x) => Number.isInteger(x) && x >= 0 && x < 10) ? "" : " ")}]`;
  const on = (p) => Array.isArray(cur) && p.every((x, i) => cur[i] === x);
  return `<span class="sf-presets" role="group" aria-label="${esc(f.label || f.key)}: common directions">`
    + ps.map((p, i) => `<button type="button" class="sf-chip sf-preset" data-sf-preset="${i}" aria-pressed="${on(p)}">${esc(text(p))}</button>`).join("")
    + "</span>";
}

const elColor = (s) => (window.MACE && typeof window.MACE.elementColor === "function" ? window.MACE.elementColor(s) || "" : "");

/** An element field as chips (B3): each symbol with its element color and "▾" opens the periodic-table picker;
 * an empty one reads "Pick…"; a field that takes several elements gets "Add". The value stays in a hidden input
 * (read() as before). */
function elementChipsHtml(f, id, cur) {
  const list = Array.isArray(cur) ? cur : cur ? [cur] : [];
  const max = (f.constraints || {}).max_items, label = f.label || f.key;
  const chip = (s, i) => `<button type="button" class="sf-chip sf-el" data-sf-pick="${esc(f.key)}" data-i="${i}" aria-label="${esc(`${label}: ${s}, change`)}">`
    + `<span class="sf-el-dot" style="background:${esc(elColor(s))}" aria-hidden="true"></span>${esc(s)} <span aria-hidden="true">▾</span></button>`;
  const hidden = `<input type="hidden" ${attrs(f, id)} value="${esc(list.join(", "))}">`;
  if (!list.length) return hidden + `<button type="button" class="sf-chip sf-el sf-empty" data-sf-pick="${esc(f.key)}" data-i="0" aria-label="${esc(`${label}: not set, pick`)}">Pick…</button>`;
  const add = max === null || max === undefined || max > list.length
    ? `<button type="button" class="tb-btn-text sf-chip-add" data-sf-pick="${esc(f.key)}" data-i="${list.length}" aria-label="${esc(`${label}: add an element`)}">Add</button>` : "";
  return hidden + list.map(chip).join("") + add;
}

/** An atom field as the selection chip (B12): element + number from 1 ("H14", "O3 C2 O4"), Use Selection, and an
 * edit button that turns it into the text field. `pick()` gives {selected: [numbers from 1], symbol(n)}. */
function atomChipHtml(f, id, cur, pick) {
  const list = Array.isArray(cur) ? cur : [];
  let symbol = () => "";
  try { const p = pick(); if (p && typeof p.symbol === "function") symbol = p.symbol; } catch (e) { /* no structure */ }
  const text = list.map((n) => `${symbol(n) || "#"}${n}`).join(" ");
  const label = f.label || f.key;
  return `<input type="hidden" ${attrs(f, id)} value="${esc(list.join(", "))}">`
    + `<span class="sf-chip sf-atoms${list.length ? "" : " sf-empty"}" data-sf-atoms="${esc(f.key)}">${esc(text || "No atoms")}</span>`
    + `<button type="button" class="tb-btn-text sf-usesel" data-sf-usesel="${esc(f.key)}">Use Selection</button>`
    + `<button type="button" class="sf-chip-edit" data-sf-atomedit="${esc(f.key)}" aria-label="${esc(`${label}: type the atom numbers`)}" title="Type the atom numbers">✎</button>`;
}

/** The default line (R4): the form's own `default.line`, as written (UX-1 §1.4); `mode` "unset" keeps only a
 * "Not set:" line (a Builder form), "none" none. A form without the key (an older server) reads "Default <value>". */
function meta(f, mode) {
  const d = f.default || {};
  const line = typeof d.line === "string" && d.line ? d.line
    : d.value === null || d.value === undefined ? "Not set" : `Default ${typeof d.display === "string" && d.display ? d.display : shown(d.value)}`;
  if (mode === "none" || (mode === "unset" && !line.startsWith("Not set"))) return "";
  return line;
}

/** A changed row's line (U-032 b): the form's line for your value without "Default " ("PBE · yours"), then the
 * default it replaces (`default.initial`, code_setup.py: the default's own label, or its "Not set: ..." line); the
 * line as sent when the form has no `initial` for the row. */
function changedLine(f, line) {
  const d = f.default || {}, was = d.initial;
  if (typeof was !== "string" || !was || !line.startsWith("Default ")) return line;
  const shown = line.slice("Default ".length);
  // "Not set: this cell" (what an unset row means) reads as that default; a bare "Not set" stays "not set"
  return was.startsWith("Not set: ") ? `${shown} (default: ${was.slice("Not set: ".length)})`
    : was.startsWith("Not set") ? `${shown} (not set by default${was.slice("Not set".length)})` : `${shown} (default: ${was})`;
}

/** A value the host prefilled and nobody changed since (a Builder dialog's atoms from the selection; issue b22): it is
 * posted as typed, but its row is not "changed" and gets no Reset. Atom fields only: a Builder dialog's other values
 * come from what was typed last time, and keep their Reset. */
const prefilled = (cx, f, v) => f.type === "atoms" && !!cx.prefill && Object.prototype.hasOwnProperty.call(cx.prefill, f.key)
  && JSON.stringify(cx.prefill[f.key]) === JSON.stringify(v);

/** One field's row; `cx` = {o: the render options, vd: the form's values_display, species, prefill}; `adv` marks an
 * Advanced row (hidden in its section's Basic unless its value was changed). */
function fieldHtml(f, user, cx, adv) {
  const id = `sf-${slug(f.key)}`;
  const has = Object.prototype.hasOwnProperty.call(user, f.key);
  const changed = has && !prefilled(cx, f, user[f.key]);
  const dflt = f.default ? f.default.value : null;
  // a Setup form draws the unit after the field and the label without it, as CRYSTAL's rows (.su-unit); the field
  // names it in its description. A Builder form keeps it in its label, "(Å)"
  const after = !!f.units && cx.o.unitsAfter;
  const units = f.units && !after ? ` <span class="sf-units">(${esc(f.units)})</span>` : "";
  const unit = after ? `<span class="sf-units su-unit" id="${esc(id)}-u">${esc(f.units)}</span>` : "";
  // a grayed field (MAG-d, A.1 (g)): drawn disabled with its reason as the title of the control's box (a disabled
  // control shows no tooltip of its own) and as the help line its aria-describedby names; no default line
  // ("Not set: ..." would describe a value nobody can set), no Reset
  const gray = grayedOf(f), gid = `${id}-g`;
  // a field another row sets: read-only at the form's value, its reason as its line (the control's description)
  const lock = gray ? "" : lockedOf(f), lid = `${id}-l`, off = !!(gray || lock);
  const by = [after ? `${id}-u` : "", gray ? gid : "", lock ? lid : ""].filter(Boolean).join(" ");
  const c = control(by ? { ...f, describedBy: by } : f, id, off ? undefined : user[f.key], off ? false : has, dflt, cx);
  const ctl = c === null
    ? `<code class="sf-json" id="${esc(id)}">${esc(JSON.stringify(has ? user[f.key] : dflt))}</code>${unit}<span class="sf-ro">edited from the CLI</span>`
    : c + unit + (changed && !off ? ` <button type="button" class="sf-reset" data-sf-reset="${esc(f.key)}" aria-label="Reset ${esc(f.label)}">Reset</button>` : "");
  // the current value when the code does not offer it: one muted line with its caption (the full reason is the title)
  const now = (f.choices || []).find((x) => !x.offered && scalarEq(x.value, has ? user[f.key] : dflt));
  const why = now ? `<p class="sf-meta sf-why" title="${esc(now.reason || "")}">${esc(now.label)}: ${esc(now.short || now.reason || "not available")}</p>` : "";
  const help = f.help ? ` title="${esc(f.help)}"` : "";
  // a Builder form's "Not set:" line only while nothing is set (a Setup pane keeps its default line under a changed
  // value, as CRYSTAL's does)
  const line = off || (has && cx.o.defaultLine === "unset") ? "" : meta(f, cx.o.defaultLine);
  const m = changed && line && !off ? changedLine(f, line) : line;
  const grayed = gray ? `<p class="sf-grayed" id="${esc(gid)}">${esc(gray)}</p>`
    : lock ? `<p class="sf-meta sf-locked" id="${esc(lid)}">${esc(lock)}</p>`
    : cx.o.defaultLine === "all" ? grayedHtml(f.choices) : "";
  return `<div class="sf-field${changed && !off ? " changed" : ""}${gray ? " sf-off" : ""}${lock ? " sf-lock" : ""}" data-key="${esc(f.key)}" data-type="${esc(f.type)}"${adv ? ' data-sf-tier="advanced"' : ""}>`
    + `<label for="${esc(id)}"${help}>${esc(f.label || f.key)}${units}</label><div class="sf-ctl"${gray ? ` title="${esc(gray)}"` : ""}>${ctl}</div>`
    + `${m ? `<p class="sf-meta">${esc(m)}</p>` : ""}${grayed}${why}</div>`;
}

/** A row's list keeps its label at the left like every row (U-032 d, in place of FIX-W20E (a)'s list under its
 * label): the closed list is capped at the control column, its selected entry cut with an ellipsis and whole in the
 * list's title; the open list shows whole entries. `root` a form or a code pane (its `.su-code-row` lists). */
export function fitLists(root) {
  if (!root || !root.isConnected) return;
  for (const row of root.querySelectorAll(".sf-field, .su-code-row")) {
    row.classList.remove("sf-wide");
    const s = row.querySelector(":scope > .sf-ctl > select, :scope > select");
    if (!s) continue;
    Object.assign(s.style, { minWidth: "0", maxWidth: "100%", textOverflow: "ellipsis" });
    if (s.selectedIndex >= 0) s.title = s.options[s.selectedIndex].text;
  }
}

/** A grayed control's reason as its tooltip and its accessible description, in one sentence (words rule 9): with a
 * `reason` the control's title and a hidden line beside it that its aria-describedby names (a screen reader reads
 * it; a disabled control's tooltip alone is not); with none, the line goes and `title` (its own tooltip) comes back. */
let WHY = 0;
export function grayWhy(c, reason, title = "") {
  if (!c) return;
  // the line's id: the control's own hook (data-act, data-cs, ...), so a redrawn pane draws the same markup
  const hook = c.dataset.act || c.dataset.cs || c.dataset.nx || c.dataset.wact || c.id;
  let id = c.dataset.whyId || (reason ? `sf-why-${hook ? String(hook).replace(/[^\w-]/g, "_") : ++WHY}` : "");
  if (!id) { if (title) c.title = title; else c.removeAttribute("title"); return; }
  // the line beside the control first (also before its dialog is in the page); a line of the same hook in another
  // dialog or outside it (a Builder dialog's Copy beside Setup's pane) is another control's: this one takes a number
  // of its own, so no two lines share an id
  const at = c.nextElementSibling;
  let line = at && at.id === id ? at : document.getElementById(id);
  if (line && line !== at && !c.dataset.whyId && line.closest("dialog") !== c.closest("dialog")) {
    id = `${id}-${++WHY}`;
    line = null;
  }
  if (reason) c.dataset.whyId = id;
  const others = (c.getAttribute("aria-describedby") || "").split(/\s+/).filter((x) => x && x !== id);
  if (reason) {
    if (!line) { line = document.createElement("span"); line.id = id; line.hidden = true; c.insertAdjacentElement("afterend", line); }
    line.textContent = reason;
    c.title = reason;
    c.setAttribute("aria-describedby", [...others, id].join(" "));
    return;
  }
  if (line) line.remove();
  delete c.dataset.whyId;
  if (others.length) c.setAttribute("aria-describedby", others.join(" ")); else c.removeAttribute("aria-describedby");
  if (title) c.title = title; else c.removeAttribute("title");
}

/** Each pane's names for the one footer: CRYSTAL's (`su-foot`, `#su-state`, `data-act`) and another code's
 * (`su-code-foot`, `#su-code-status`, `data-cs`); the layout classes (`su-foot-acts`, `su-foot-line`, `su-foot-state`,
 * `su-foot-next`) are the same in both. */
export const FOOT_CRYSTAL = { foot: "su-foot", acts: "su-foot-acts", next: "su-foot-next", attr: "data-act",
  state: 'class="su-foot-state" id="su-state" aria-live="polite"' };
export const FOOT_CODE = { foot: "su-code-foot", acts: "su-foot-acts su-code-acts", next: "su-foot-next su-code-acts", attr: "data-cs",
  state: 'class="su-foot-state su-code-status" id="su-code-status" role="status"' };

/** The Setup pane's footer, one for every code (U-022, UXR2-SF2 A.3): the launch row (Preview, Write Input, Run on
 * This Node…, Submit…), then the state line with Batch Prepare + Submit… and Live at its end. `o.hooks`: the pane's
 * names (FOOT_CRYSTAL, FOOT_CODE, or another `attr` such as the "next" pane's `data-nx`); `o.acts`: {id (the
 * hook's value), label, icon, title, primary, kbd, attrs, off (a reason: disabled with it as its tooltip), then (on the
 * state line)}; an action a pane does not have is not in its list, so its button is left out. `o.state`: the state
 * line's HTML; `o.live`: Live's tick (true or false), or undefined for a pane that does not preview as you edit. */
export function launchFooter(o, icon) {
  const h = o.hooks;
  // a grayed action's reason: its title and the hidden line its aria-describedby names (grayWhy's form)
  const why = (a) => `${h.foot}-why-${a.id}`;
  const btn = (a) => `<button type="button" class="tb-btn-text${a.primary ? " primary" : ""}" ${h.attr}="${esc(a.id)}"${a.attrs || ""}`
    + `${a.off ? ` disabled aria-disabled="true" title="${esc(a.off)}" aria-describedby="${why(a)}" data-why-id="${why(a)}"` : a.title ? ` title="${esc(a.title)}"` : ""}>`
    + `${icon(a.icon)}<span>${esc(a.label)}</span>${a.kbd ? `<kbd>${esc(a.kbd)}</kbd>` : ""}</button>`
    + `${a.off ? `<span id="${why(a)}" hidden>${esc(a.off)}</span>` : ""}`;
  const now = o.acts.filter((a) => !a.then), then = o.acts.filter((a) => a.then);
  const live = o.live === undefined ? ""
    : `<label class="su-live" title="Preview the deck while editing (Settings › Calculation)"><input type="checkbox" id="su-auto"${o.live ? " checked" : ""}><span>Live</span></label>`;
  return `<footer class="${h.foot}"><div class="${h.acts}" role="group" aria-label="Launch">${now.map(btn).join("")}</div>`
    + `<div class="su-foot-line"><div ${h.state}>${o.state || ""}</div>`
    + (then.length || live ? `<div class="${h.next}" role="group" aria-label="Then">${then.map(btn).join("")}${live}</div>` : "")
    + `</div></footer>`;
}

/** A key table's empty state (U-016 i): "No other pw.x keys set." from its section label "Other pw.x keys" (a first
 * word that is a plain capitalized word goes lower case; a name such as "LAMMPS" keeps its spelling). */
function noneSet(label) {
  const s = String(label || "keys");
  return `No ${/^[A-Z][a-z]/.test(s) ? s[0].toLowerCase() + s.slice(1) : s} set.`;
}

/* ---------------------------------------------------------------- the form */
/** Draw `specJSON` into `host`; `values` are the ones typed so far (the canonical GUI JSON of each key);
 * `onChange(values, {refresh})` after each change, `refresh` when the host must ask for a new form. */
export function render(host, specJSON, values, onChange, opts) {
  let spec = specJSON;
  const user = Object.fromEntries(Object.entries(values || {}).map(([k, v]) => [k, typedOf(v)]));
  // the keys whose number was typed in its field (posted with the field's unit); a merged pick drops its keys
  const typed = new Set(Object.entries(values || {}).filter(([, v]) => typedOf(v) !== v).map(([k]) => k));
  // a Builder dialog draws its form once with the values it prefills (the selection's atoms); a Setup pane passes the
  // values typed so far on every draw, so only a Builder form has a prefill
  const prefill = spec && spec.host === "builder" ? JSON.parse(JSON.stringify(user)) : null;
  // a layout form keeps its open folds and its added key rows across the host's redraws (a new form after each change)
  const keep = spec && spec.layout ? kept(spec) : null;
  const opened = keep ? keep.opened : new Set();
  const added = keep ? keep.added : new Set();          // key-table rows added through the picker and not set yet
  const mapAdded = {};                                  // element-map rows added with Add, per field (this form only)
  const custom = spec && spec.layout ? customOf(spec) : new Set();   // merged questions on their Custom… entry

  const fields = () => (spec && Array.isArray(spec.fields) ? spec.fields : []);
  const byKey = (k) => fields().find((f) => f.key === k);

  /** The render options with their defaults for this form (§1.1); read on every draw (a new form may follow). */
  function o() {
    const host_ = spec && spec.host, x = opts || {};
    return { tiers: x.tiers !== false, numbers: x.numbers === undefined ? host_ === "setup" : !!x.numbers,
      unitsAfter: x.unitsAfter === undefined ? host_ === "setup" : !!x.unitsAfter,
      defaultLine: x.defaultLine || (host_ === "builder" ? "unset" : "all"), segments: !!x.segments, singleLine: !!x.singleLine,
      onAxis: typeof x.onAxis === "function" ? x.onAxis : null, species: Array.isArray(x.species) ? x.species : null,
      tierKey: x.tierKey || (host_ === "builder" ? `builder:${((spec && spec.subject) || {}).kind || ""}` : ((spec && spec.subject) || {}).code || ""),
      pickElements: typeof x.pickElements === "function" ? x.pickElements : null,
      pickAtoms: typeof x.pickAtoms === "function" ? x.pickAtoms : null,
      // the level of the sections' headings: one below the host's own (Batch Setup's h2: 3), else 4
      heading: x.heading === 3 ? 3 : 4 };
  }
  const cxOf = () => { const oo = o(); return { o: oo, vd: (spec && spec.values_display) || {}, species: oo.species, prefill, mapAdded,
    unset: (spec && spec.layout && spec.layout.unset_toggles) || {} }; };

  function refuse() {
    const name = spec && typeof spec.schema === "string" ? spec.schema : "(none)";
    const m = /^mace\.optionform\/(\d+)$/.exec(name);
    if (m && Number(m[1]) === MAJOR) return null;
    const need = spec && typeof spec.requires === "string" ? `MACE ${spec.requires}` : "a newer MACE";
    return `this form needs ${need}: schema ${name} is not supported`;
  }

  /** Each field's visible_when now (with the values typed so far): {key: shown}. */
  function shownNow() {
    const mapping = { ...((spec && spec.selection) || {}) };
    const resolved = (spec && spec.values) || {};
    const out = {};
    for (const f of fields()) {
      const on = !f.visible_when || evalWhen(f.visible_when, mapping);
      out[f.key] = on;
      const v = Object.prototype.hasOwnProperty.call(user, f.key) ? user[f.key]
        : Object.prototype.hasOwnProperty.call(resolved, f.key) ? resolved[f.key] : null;
      mapping[`field:${f.key}`] = on ? v : null;
    }
    return out;
  }
  function visibility() {
    const on = shownNow();
    for (const f of fields()) {
      const row = host.querySelector(`.sf-field[data-key="${CSS.escape(f.key)}"]`);
      if (row) row.hidden = !on[f.key];
    }
    counts();
  }
  /** The values to post: a field its visible_when hides now posts nothing (the cell of an order that has none, after
   * the order changed: the server refuses a value for a setting that does not apply), so a host that keeps the posted
   * values drops it, as a change of calculation type drops a setting that no longer applies. */
  function postNow() {
    const out = posted(user, fields(), spec && spec.host, typed), on = shownNow();
    for (const k of Object.keys(out)) if (on[k] === false) delete out[k];
    return out;
  }

  /* ---- the per-section Basic / Advanced switch (README rule 1; §1.5) */
  /** Each switched section's "N more in Advanced": the Advanced rows Basic still hides (not changed, not hidden by
   * their visible_when), a key table counted as one row; none in Advanced. */
  function counts() {
    for (const sec of host.querySelectorAll(".sf-sec[data-su-tier]")) {
      // no switch while every Advanced row of the section is hidden by its visible_when (nothing to reveal)
      const sw = sec.querySelector(":scope > .sf-sec-h .su-tier");
      if (sw) sw.hidden = !TIER.shownAdvanced(sec);
      const n = sec.dataset.suTier !== "basic" ? 0 : [...sec.querySelectorAll('[data-sf-tier="advanced"]')]
        .filter((x) => !x.classList.contains("changed") && !x.hidden && !(x.parentElement && x.parentElement.closest('[data-sf-tier="advanced"]'))).length;
      let more = sec.querySelector(":scope > .tier-more");
      if (!n) { if (more) more.remove(); continue; }
      if (more && more.dataset.n === String(n)) continue;
      if (more) more.remove();
      sec.insertAdjacentHTML("beforeend", TIER.moreHtml(n));
    }
  }
  /** The section header: its title and, when it has an Advanced row, its switch. */
  function headHtml(id, label, adv) {
    const sw = adv && o().tiers ? TIER.switchHtml(o().tierKey, id, label || "Settings") : "";
    if (!label && !sw) return "";
    const h = `h${o().heading}`;
    return `<div class="sf-sec-h">${label ? `<${h}>${esc(label)}</${h}>` : ""}${sw}</div>`;
  }
  /** A section's opening tag; a section with an Advanced row carries its tier. */
  function secOpen(id, adv) {
    const tier = adv && o().tiers ? ` data-su-tier="${TIER.tierOf(o().tierKey, id)}"` : "";
    return `<section class="sf-sec" data-sec="${esc(id)}"${tier}>`;
  }
  function setSectionTier(sec, tier) {
    TIER.setTier(o().tierKey, sec.dataset.sec, tier);
    sec.dataset.suTier = tier;
    sec.querySelectorAll(":scope > .sf-sec-h .su-tier [data-su-tier]").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.suTier === tier)));
    counts();
  }

  /** The axis rows of `section` (§1.7: LAMMPS's force field), drawn first there; only with opts.onAxis. */
  function axisHtml(section) {
    const oo = o();
    if (!oo.onAxis) return "";
    return ((spec && spec.axis_rows) || []).filter((r) => (r.section || "") === section).map((r) => {
      const f = { key: `axis:${r.axis}`, label: r.label, choices: r.choices || [], groups: r.groups || [], required: true };
      const cur = ((spec && spec.selection) || {})[`axis:${r.axis}`];
      const id = `sf-axis-${slug(r.axis)}`;
      const sel = choiceHtml(f, id, cur === undefined ? null : cur, true, null, { o: { ...oo, segments: false } }).replace("<select ", "<select data-apart ");
      const line = oo.defaultLine === "all" && r.default && r.default.line ? `<p class="sf-meta">${esc(r.default.line)}</p>` : "";
      const grayed = oo.defaultLine === "all" ? grayedHtml(f.choices) : "";
      return `<div class="sf-field sf-axis" data-axis="${esc(r.axis)}"><label for="${esc(id)}">${esc(r.label)}</label><div class="sf-ctl">${sel}</div>${line}${grayed}</div>`;
    }).join("");
  }
  const axisSections = () => new Set(o().onAxis ? ((spec && spec.axis_rows) || []).map((r) => r.section || "") : []);

  function draw() {
    const a = document.activeElement, focus = a && host.contains(a) ? { id: a.id, s: a.selectionStart, e: a.selectionEnd } : null;
    // a grayed field holds no value here (a value carried from another code or calculation is dropped, not posted)
    for (const f of fields()) if (grayedOf(f) || lockedOf(f)) delete user[f.key];
    for (const d of host.querySelectorAll("details.sf-sec")) if (d.open) opened.add(d.dataset.sec); else opened.delete(d.dataset.sec);
    const bad = refuse();
    if (bad) {
      host.innerHTML = `<div class="sf-form sf-refused" role="alert"><p class="sf-version">${esc(bad)}</p></div>`;
      return;
    }
    if (spec.layout) { drawLayout(focus); return; }
    const cx = cxOf();
    const secs = spec.sections || [];
    const groups = [{ id: "", label: "", advanced: false, items: [] }, ...secs.map((s) => ({ ...s, items: [] }))];
    for (const f of fields()) (groups.find((g) => g.id === (f.section || "")) || groups[0]).items.push(f);
    const ref = (spec.refusals || []).map((r) => `<li>${esc(r.reason)}</li>`).join("");
    const subs = (spec.substitutions || []).map((s) => `<li>${esc(s.reason)}</li>`).join("");
    const axes = axisSections();
    let html = `<style>${STYLE}${UX_STYLE}</style><div class="sf-form">`;
    // the role on a box around each list: a list keeps its own role, so its items stay inside a list (axe listitem)
    if (ref) html += `<div role="alert"><ul class="sf-refusals">${ref}</ul></div>`;
    if (subs) html += `<div role="note"><ul class="sf-subs">${subs}</ul></div>`;
    for (const g of groups) {
      if (!g.items.length && !axes.has(g.id)) {
        // a section with no setting here and its note (CRYSTAL's Spin-orbit coupling outside a single point): drawn
        // grayed in its place, holding nothing, as a layout form's (drawLayout)
        if (g.note) html += `<div class="sf-sec sf-sec-note" data-sec="${esc(g.id)}" aria-disabled="true">${headHtml(g.id, g.label, false)}`
          + `<p class="sf-meta sf-note">${esc(g.note)}</p></div>`;
        continue;
      }
      // an Expert section (a form's advanced settings with no section of their own) is all Advanced rows
      const advOf = (f) => !!(g.advanced || f.advanced);
      const adv = g.items.some(advOf);
      const rows = axisHtml(g.id) + g.items.map((f) => fieldHtml(f, user, cx, advOf(f))).join("");
      html += `${secOpen(g.id, adv)}${headHtml(g.id, g.label, adv)}${rows}</section>`;
    }
    host.innerHTML = html + "</div>";
    visibility();
    fitLists(host);
    const back = focus && focus.id && host.querySelector(`#${CSS.escape(focus.id)}`);
    if (back) {
      back.focus({ preventScroll: true });
      if (focus.s !== undefined && focus.s !== null && back.setSelectionRange) try { back.setSelectionRange(focus.s, focus.e); } catch (x) { /* not text */ }
    }
    sourced();
  }

  /* A form with a `layout` (the code's prompt layout, the TUI's sections): each section in order, its axis rows, merged
   * questions and Basic rows, then its Advanced rows (shown by the section's switch), and a key-table section as the
   * keys already set plus an Add key picker; the form's own "expert" section is not drawn (UX-1 §1.6). */
  function drawLayout(focus) {
    const L = spec.layout, by = new Map(fields().map((f) => [f.key, f]));
    const merged = L.merged || [], inMerged = new Set(merged.flatMap((q) => q.keys));
    const groups = L.key_groups || {};
    const cx = cxOf(), axes = axisSections();
    const ref = (spec.refusals || []).map((r) => `<li>${esc(r.reason)}</li>`).join("");
    const subs = (spec.substitutions || []).map((s) => `<li>${esc(s.reason)}</li>`).join("");
    let html = `<style>${STYLE}${LAYOUT_STYLE}${UX_STYLE}</style><div class="sf-form sf-layout">`;
    // the role on a box around each list: a list keeps its own role, so its items stay inside a list (axe listitem)
    if (ref) html += `<div role="alert"><ul class="sf-refusals">${ref}</ul></div>`;
    if (subs) html += `<div role="note"><ul class="sf-subs">${subs}</ul></div>`;
    const order = (L.order || []).filter((k) => by.has(k));
    const isAdv = (k) => !!(L.advanced || {})[k];
    for (const sec of L.sections || []) {
      const keys = order.filter((k) => (L.key_section[k] || "") === sec.id && !inMerged.has(k));
      const qs = merged.filter((q) => (q.section || "") === sec.id);
      const note = (L.section_notes || {})[sec.id];
      if (!keys.length && !qs.length && !axes.has(sec.id)) {
        // a section the code has no setting in, with its note (QE's Spin-orbit coupling, UX-2 §1, Q7 (a)): drawn
        // grayed in its place, holding nothing
        if (note) html += `<div class="sf-sec sf-sec-note" data-sec="${esc(sec.id)}" aria-disabled="true">${headHtml(sec.id, sec.label, false)}`
          + `<p class="sf-meta sf-note">${esc(note)}</p></div>`;
        continue;
      }
      let body, adv;
      if (keys.length && keys.every((k) => groups[k] !== undefined)) {
        adv = keys.every(isAdv);
        body = keyTable(sec, keys, by, groups, adv);
      } else {
        const basic = keys.filter((k) => !isAdv(k)), more = keys.filter(isAdv);
        adv = more.length > 0;
        // U7: each merged question at its first Basic key's place in the layout's order, as the CLI asks it (QE's
        // Functional before its Wavefunction cutoff); one with no such key leads the section
        const at = (q) => (L.order || []).findIndex((k) => q.keys.includes(k) && !isAdv(k));
        const rows = qs.map((q) => [at(q), mergedHtml(q, by, cx)])
          .concat(basic.map((k) => [(L.order || []).indexOf(k), fieldHtml(by.get(k), user, cx, false)]));
        body = rows.sort((a, b) => a[0] - b[0]).map((r) => r[1]).join("")
          + more.map((k) => fieldHtml(by.get(k), user, cx, true)).join("");
      }
      html += `${secOpen(sec.id, adv)}${headHtml(sec.id, sec.label, adv)}${axisHtml(sec.id)}${body}</section>`;
    }
    host.innerHTML = html + "</div>";
    visibility();
    fitLists(host);
    const back = focus && focus.id && host.querySelector(`#${CSS.escape(focus.id)}`);
    if (back) {
      back.focus({ preventScroll: true });
      if (focus.s !== undefined && focus.s !== null && back.setSelectionRange) try { back.setSelectionRange(focus.s, focus.e); } catch (x) { /* not text */ }
    }
    sourced();
  }

  /** A field whose entries come from the host's endpoint (type `orderings`, its `source`): setup/magnetic.js draws
   * it, loaded on first use only (a form without such a field never loads it); `opts.sources` may map the name to
   * another endpoint (a host's own). A follow-up's Magnetic order (no list) loads it too: Custom's rows and Spin
   * polarized following the order are drawn there. */
  function sourced() {
    if (!fields().some((f) => f.type === "orderings" || f.key === "magnetic.order")) return;
    const mount = (m) => { if (host.isConnected) m.mount(host, { spec, values: () => ({ ...user }), visible: () => visibility(),
      sources: (opts && opts.sources) || null, batch: !!(opts && opts.magneticBatch) }); };
    // after the current task, as on the first load: a host may be drawn before its pane is put in the page
    // (panel.js builds Settings off the page), and an unconnected host draws no list
    if (MAGNETIC) { Promise.resolve().then(() => mount(MAGNETIC)); return; }
    import("./magnetic.js").then((m) => { MAGNETIC = m; mount(m); }, () => { /* the list stays empty: its row's line says why */ });
  }

  /** One merged question (what to optimize, a cutoff, a tolerance tier): one numbered menu whose pick writes its keys;
   * `default` is the label of the values the server resolved (yours or the defaults), `initial` the label of the
   * defaults alone, `line` (when sent) its default line. A choice with `custom: true` (Custom…) keeps the values and
   * shows the rows of its `shows` keys (else the keys its own values do not set) in place, under the menu. */
  function mergedHtml(q, by, cx) {
    const id = `sf-m-${slug(q.id)}`, cs = q.choices || [];
    const changed = q.keys.some((k) => Object.prototype.hasOwnProperty.call(user, k));
    let at = custom.has(q.id) ? cs.findIndex((c) => c.custom && (!(custom.picked && q.id in custom.picked) || c.label === custom.picked[q.id])) : -1;
    if (at < 0) at = cs.findIndex((c) => c.label === q.default);
    const lab = (c, i) => (cx.o.numbers ? `${c.num !== undefined && c.num !== null ? c.num : i + 1} - ${c.label}` : c.label);
    // a choice not offered (offered: false) is grayed with its caption, its full reason as the title, as the CLI lists it
    const off = (c) => c.offered === false;
    const opts_ = cs.map((c, i) => `<option value="${i}"${i === at ? " selected" : ""}${off(c) ? " disabled" : ""}`
      + `${off(c) && c.reason ? ` title="${esc(c.reason)}"` : ""}>`
      + `${esc(lab(c, i) + (off(c) ? " (not available)" : ""))}</option>`).join("");
    const reset = changed ? ` <button type="button" class="sf-reset" data-sf-mreset="${esc(q.id)}" aria-label="Reset ${esc(q.label)}">Reset</button>` : "";
    const first = cs.findIndex((c) => c.label === q.initial);
    const line = cx.o.defaultLine !== "all" ? "" : typeof q.line === "string" && q.line ? q.line
      : q.initial ? `Default ${first >= 0 ? lab(cs[first], first) : q.initial}` : "";
    let rows = "";
    const c = cs[at];
    if (c && c.custom) {
      const shows = Array.isArray(c.shows) ? c.shows : q.keys.filter((k) => !Object.prototype.hasOwnProperty.call(c.values || {}, k));
      rows = shows.filter((k) => by.has(k)).map((k) => fieldHtml(by.get(k), user, cx, false)).join("");
      if (rows) rows = `<div class="sf-custom">${rows}</div>`;
    }
    return `<div class="sf-field sf-merged${changed ? " changed" : ""}" data-merged="${esc(q.id)}">`
      + `<label for="${esc(id)}">${esc(q.label)}</label><div class="sf-ctl"><select id="${esc(id)}" data-mpart>${opts_}</select>${reset}</div>`
      + (line ? `<p class="sf-meta">${esc(line)}</p>` : "") + (cx.o.defaultLine === "all" ? grayedHtml(cs) : "") + rows + `</div>`;
  }

  /** A key table: the keys set (or added) as rows, each with Remove, then the Add key picker; a name the
   * code refuses (an L or P row, a key an option owns) is posted and its reason shown inline, never a row.
   * `adv`: every key is Advanced, so the table is one Advanced row (shown in Basic once a key is set). */
  function keyTable(sec, keys, by, groups, adv) {
    const prefix = keys[0].slice(0, keys[0].indexOf(".") + 1);
    const known = new Set(keys);
    const cx = cxOf();
    const rows = keys.filter((k) => Object.prototype.hasOwnProperty.call(user, k) || added.has(k)).map((k) => {
      const f = by.get(k);
      const kind = `<span class="sf-ktype">${esc(groups[k])} · ${esc(f.type)}${f.units ? ` · ${esc(f.units)}` : ""}</span>`;
      return fieldHtml(f, user, cx, false).replace(/<\/div>$/, `${kind}<button type="button" class="sf-reset" data-sf-remove="${esc(k)}" aria-label="Remove ${esc(f.label)}">Remove</button></div>`);
    }).join("");
    const refusedKeys = Object.keys(user).filter((k) => k.startsWith(prefix) && !known.has(k) && !by.has(k));
    const why = refusedKeys.map((k) => {
      const r = (spec.refusals || []).find((x) => x.value === k);
      return `<p class="sf-meta sf-why sf-krefused" role="alert" data-refused="${esc(k)}">${esc(k.slice(prefix.length))}: ${esc(r ? r.reason : "")}`
        + ` <button type="button" class="sf-reset" data-sf-remove="${esc(k)}" aria-label="Remove ${esc(k.slice(prefix.length))}">Remove</button></p>`;
    }).join("");
    const sorted = [...keys].sort((a, b) => (groups[a] + a).localeCompare(groups[b] + b));
    const list = sorted.map((k) => { const f = by.get(k); return `<option value="${esc(k.slice(prefix.length))}" label="${esc(`${groups[k]} · ${f.type} · ${f.help || ""}`)}"></option>`; }).join("");
    const dl = `sf-keys-${slug(sec.id)}`;
    const set = !!rows || !!why;
    return `<div class="sf-ktable${set ? " changed" : ""}" data-prefix="${esc(prefix)}"${adv ? ' data-sf-tier="advanced"' : ""}>${rows || `<p class="sf-meta">${esc(noneSet(sec.label))}</p>`}${why}`
      + `<div class="sf-kadd"><label for="${dl}-in">Add key</label><input type="text" id="${dl}-in" class="sf-addkey" list="${dl}" autocomplete="off" placeholder="name">`
      + `<button type="button" class="tb-btn-text sf-kadd-btn" data-sf-add="${esc(dl)}-in">Add</button><datalist id="${dl}">${list}</datalist></div></div>`;
  }

  function take(e) {
    const row = e.target.closest && e.target.closest(".sf-field");
    const f = row && byKey(row.dataset.key);
    if (!f || !e.target.hasAttribute("data-part")) return null;
    const v = read(row, f);
    if (v === undefined) delete user[f.key]; else user[f.key] = v;
    if (NUMBERS[f.type] && typeof v === "number") typed.add(f.key); else typed.delete(f.key);
    // a changed row stays in sight when its section goes back to Basic (README rule 1)
    row.classList.toggle("changed", v !== undefined && !prefilled(cxOf(), f, v));
    // a Builder form's "Not set:" line goes as soon as a value is typed (b13), not first at the next draw
    if (v !== undefined && o().defaultLine === "unset") {
      const m = row.querySelector(":scope > .sf-meta:not(.sf-why)");
      if (m) m.remove();
    }
    // a list's title is its selected entry's text (a long one is cut short with an ellipsis)
    if (e.target.tagName === "SELECT" && e.target.selectedIndex >= 0) e.target.title = e.target.options[e.target.selectedIndex].text;
    if (f.type === "bool") {
      e.target.setAttribute("aria-checked", String(e.target.checked));
      const sw = e.target.closest(".su-switch");
      if (sw) sw.classList.remove("sf-unset");
      const yn = row.querySelector(".sf-yn");
      if (yn) yn.textContent = e.target.checked ? "Yes" : "No";
    }
    return f;
  }
  /** A switch that sets another row (its `sets`, {key, off}: Spin polarized turned off by hand sets Magnetic order to
   * Nonmagnetic, on again back to Not set, MAG-SPEC §4.1), or a choice that clears one (its `clears`, {value, key,
   * values}: Custom drops a searched cell of Search in): both rows change in this one change; true when it did. */
  function follow(f) {
    const k = f && f.clears && f.clears.key ? f.clears : null;
    if (k && byKey(k.key) && scalarEq(user[f.key], k.value) && (k.values || []).some((x) => scalarEq(x, user[k.key]))) {
      delete user[k.key];
      return true;
    }
    const s = f && f.type === "bool" && f.sets && f.sets.key ? f.sets : null;
    if (!s || !byKey(s.key)) return false;
    const v = user[f.key];
    if (v === false && user[s.key] !== s.off) { user[s.key] = s.off; return true; }
    if (v === true && user[s.key] === s.off) { delete user[s.key]; return true; }
    return false;
  }
  const refreshes = (key) => fields().some((x) => (x.refresh_on || []).includes(key));
  const tell = (key) => { if (onChange) onChange(postNow(), { refresh: refreshes(key) }); };

  function onInput(e) { if (take(e)) visibility(); }
  function onChanged(e) {
    if (spec && spec.layout && onMerged(e)) return;
    const f = take(e);
    if (!f) return;
    if (follow(f)) draw();                    // the other row shows its new value at once
    visibility();
    tell(f.key);
  }
  function onMerged(e) {
    const row = e.target.closest && e.target.closest(".sf-merged");
    const q = row && ((spec.layout || {}).merged || []).find((x) => x.id === row.dataset.merged);
    if (!q || !e.target.hasAttribute("data-mpart")) return false;
    const c = (q.choices || [])[Number(e.target.value)];
    if (!c) return true;
    if (c.custom) {
      // Custom…: the values stay as they are (or take the entry's own); its keys' rows show under the menu
      custom.add(q.id); custom.picked = { ...custom.picked, [q.id]: c.label };   // which Custom… entry (k-point mesh has two)
      for (const [k, v] of Object.entries(c.values || {})) { user[k] = v; typed.delete(k); }
      draw();
      if (onChange) onChange(postNow(), { refresh: true });
      return true;
    }
    custom.delete(q.id);
    for (const k of q.keys) {
      if (Object.prototype.hasOwnProperty.call(c.values, k)) user[k] = c.values[k]; else delete user[k];
      typed.delete(k);                          // the pick's values are the server's canonical ones
    }
    if (onChange) onChange(postNow(), { refresh: true });
    return true;
  }
  function onLayoutClick(e) {
    const t = e.target.closest && e.target.closest("[data-sf-mreset], [data-sf-remove], [data-sf-add]");
    if (!t || !host.contains(t)) return false;
    if (t.dataset.sfMreset) {
      const q = ((spec.layout || {}).merged || []).find((x) => x.id === t.dataset.sfMreset);
      if (q) for (const k of q.keys) delete user[k];
      custom.delete(t.dataset.sfMreset);
    } else if (t.dataset.sfRemove) {
      delete user[t.dataset.sfRemove];
      added.delete(t.dataset.sfRemove);
    } else {
      const input = host.querySelector(`#${CSS.escape(t.dataset.sfAdd)}`);
      const name = input ? input.value.trim() : "";
      const table = t.closest(".sf-ktable");
      if (!name || !table) return true;
      const key = table.dataset.prefix + name;
      if (byKey(key)) {
        // a key of the table: its row, set from there (nothing changed yet, nothing posted); a key another field
        // of the form sets (its own option): that field
        if (((spec.layout || {}).key_groups || {})[key] !== undefined) added.add(key);
        draw();
        focusField(key);
        return true;
      }
      user[key] = null;                         // any other name: the server answers its reason
    }
    draw();
    if (onChange) onChange(postNow(), { refresh: true });
    return true;
  }
  /** Focus the control of ``key``'s row, its section switched to Advanced first when Basic hides it. */
  function focusField(key) {
    const row = host.querySelector(`.sf-field[data-key="${CSS.escape(key)}"]`);
    if (!row) return;
    const sec = row.closest(".sf-sec[data-su-tier]");
    if (sec && sec.dataset.suTier === "basic" && row.closest('[data-sf-tier="advanced"]')) setSectionTier(sec, "advanced");
    const c = row.querySelector("[data-part]");
    if (c) { c.focus({ preventScroll: true }); row.scrollIntoView({ block: "nearest" }); }
  }
  /** A file field's Choose…: the served folder's files (the list the GUI already holds) in the palette's pick list,
   * or the host's own list for the field (`opts.files(key)`: CRYSTAL's SPOLBP reference, the outputs whose
   * wavefunction is beside them); the pick fills the field as typing would. No request: the lists are the page's. */
  function choose(key) {
    const input = host.querySelector(`#sf-${CSS.escape(slug(key))}`);
    if (!input) return;
    const own = opts && typeof opts.files === "function" ? opts.files(key) : null;
    const files = Array.isArray(own) ? own.map((p) => ({ path: p }))
      : ((window.MACE && window.MACE.state && window.MACE.state.files) || []).filter((x) => x && x.path && x.kind !== "dir");
    import("../palette.js").then((P) => P.openPick({ title: "Choose a file", placeholder: "Choose a file in the served folder",
      items: files.map((x) => ({ label: x.path, current: x.path === input.value,
        run: () => { input.value = x.path; input.dispatchEvent(new Event("input", { bubbles: true })); input.dispatchEvent(new Event("change", { bubbles: true })); } })) }));
  }
  function onClick(e) {
    if (spec && spec.layout && onLayoutClick(e)) return;
    const c = e.target.closest && e.target.closest("[data-sf-choose]");
    if (c && host.contains(c)) { choose(c.dataset.sfChoose); return; }
    const b = e.target.closest && e.target.closest("[data-sf-reset]");
    if (!b || !host.contains(b)) return;
    const key = b.dataset.sfReset;
    delete user[key];
    draw();
    tell(key);
  }
  // a fold opened or closed by hand: remembered for the next draw (toggle does not bubble)
  function onToggle(e) {
    const d = e.target;
    if (d && d.matches && d.matches("details.sf-sec")) { if (d.open) opened.add(d.dataset.sec); else opened.delete(d.dataset.sec); }
  }
  host.addEventListener("input", onInput);
  host.addEventListener("change", onChanged);
  host.addEventListener("click", onClick);
  host.addEventListener("toggle", onToggle, true);
  /* the section switch, its "N more in Advanced", a segmented choice (§1.1, §1.5); a click never toggles a fold */
  function onTierClick(e) {
    const t = e.target.closest && e.target.closest(".su-tier [data-su-tier], [data-su-more], [data-seg-i]");
    if (!t || !host.contains(t)) return;
    e.stopPropagation();
    if (t.matches("[data-seg-i]")) {
      const row = t.closest(".sf-field"), f = row && byKey(row.dataset.key);
      const c = f && (f.choices || [])[Number(t.dataset.segI)];
      if (!c || !c.offered) return;
      user[f.key] = c.value;
      draw();
      tell(f.key);
      return;
    }
    const sec = t.closest(".sf-sec[data-su-tier]");
    if (sec) setSectionTier(sec, t.matches("[data-su-more]") ? "advanced" : t.dataset.suTier);
  }
  /** An axis row's pick goes to the host (opts.onAxis), which asks for the next form. */
  function onAxisChange(e) {
    const s = e.target;
    if (!s || !s.hasAttribute || !s.hasAttribute("data-apart")) return;
    const row = s.closest(".sf-axis"), r = row && ((spec && spec.axis_rows) || []).find((x) => x.axis === row.dataset.axis);
    const c = r && (r.choices || [])[Number(s.value)];
    const cb = o().onAxis;
    if (c && cb) cb(r.axis, c.value);
  }
  host.addEventListener("click", onTierClick);
  host.addEventListener("change", onAxisChange);
  /* the Builder's chips (UX-BLD1 §1.1): the element picker, Delete on an optional element, Use Selection, the atom
   * chip's edit button, a triple's preset; each sets the value as typing would (a new draw, then the host) */
  function setValue(key, v) {
    if (v === undefined) delete user[key]; else user[key] = v;
    draw();
    tell(key);
  }
  function onChipClick(e) {
    const t = e.target.closest && e.target.closest("[data-sf-pick], [data-sf-usesel], [data-sf-atomedit], [data-sf-preset], [data-sf-mapadd], [data-sf-mapdel]");
    if (!t || !host.contains(t)) return;
    const row = t.closest(".sf-field"), f = row && byKey(row.dataset.key);
    if (!f) return;
    const oo = o(), cur = Object.prototype.hasOwnProperty.call(user, f.key) ? user[f.key] : (f.default || {}).value;
    if (t.dataset.sfMapadd !== undefined && oo.pickElements) {
      oo.pickElements(t, null, (sym) => {
        if (!sym) return;
        (mapAdded[f.key] = mapAdded[f.key] || new Set()).add(sym);
        draw();
        const input = host.querySelector(`.sf-field[data-key="${CSS.escape(f.key)}"] input[data-el="${CSS.escape(sym)}"]`);
        if (input) input.focus({ preventScroll: true });
      });
    } else if (t.dataset.sfMapdel !== undefined) {
      const sym = t.dataset.sfMapdel, map = cur && typeof cur === "object" ? { ...cur } : {};
      if (mapAdded[f.key]) mapAdded[f.key].delete(sym);
      delete map[sym];
      setValue(f.key, Object.keys(map).length ? map : undefined);
    } else if (t.dataset.sfPick !== undefined && oo.pickElements) {
      const list = Array.isArray(cur) ? [...cur] : [], i = Number(t.dataset.i) || 0;
      oo.pickElements(t, list[i] || null, (sym) => {
        if (!sym) return;
        list[i] = sym;
        setValue(f.key, [...new Set(list)]);
        const back = host.querySelector(`[data-sf-pick="${CSS.escape(f.key)}"][data-i="${i}"]`);
        if (back) back.focus({ preventScroll: true });
      });
    } else if (t.dataset.sfUsesel !== undefined && oo.pickAtoms) {
      const p = oo.pickAtoms() || {}, sel = Array.isArray(p.selected) ? p.selected : [];
      ATOM_TEXT.delete(f.key);
      setValue(f.key, sel.length ? sel : undefined);
    } else if (t.dataset.sfAtomedit !== undefined) {
      ATOM_TEXT.add(f.key);
      draw();
      const input = host.querySelector(`#sf-${CSS.escape(slug(f.key))}`);
      if (input) input.focus({ preventScroll: true });
    } else if (t.dataset.sfPreset !== undefined) {
      const p = (f.presets || [])[Number(t.dataset.sfPreset)];
      if (Array.isArray(p)) setValue(f.key, [...p]);
    }
  }
  function onChipKey(e) {
    const t = e.target;
    if (!(e.key === "Delete" || e.key === "Backspace") || !t || !t.matches || !t.matches("[data-sf-pick]")) return;
    const row = t.closest(".sf-field"), f = row && byKey(row.dataset.key);
    if (!f || f.required) return;
    e.preventDefault();
    setValue(f.key, undefined);
  }
  host.addEventListener("click", onChipClick);
  host.addEventListener("keydown", onChipKey);
  draw();

  return {
    update(next) { spec = next; draw(); },
    values() { return { ...user }; },
    destroy() {
      host.removeEventListener("input", onInput);
      host.removeEventListener("change", onChanged);
      host.removeEventListener("click", onClick);
      host.removeEventListener("toggle", onToggle, true);
      host.removeEventListener("click", onTierClick);
      host.removeEventListener("change", onAxisChange);
      host.removeEventListener("click", onChipClick);
      host.removeEventListener("keydown", onChipKey);
      host.innerHTML = "";
    },
  };
}
