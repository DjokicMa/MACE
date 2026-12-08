/* The Properties table, one renderer (DB_UX_AUDIT §3.0): the bottom panel's Properties tab and the Database
 * explorer's Calculation page draw the rows of properties/run (mace/properties/rows.py: label, unit, group,
 * display) with it: one group header per group, the Units preset and Normalize (prop_units.js) with a row's own
 * unit, the JSON View button, the database key and where the value came from. A text value wraps at 48
 * characters (css/prop_table.css, DB-14), so a long note never pushes the numbers and units out of the pane. */
import { loadCss } from "./lazy_util.js";
import * as PU from "./prop_units.js";

const EXTRACTOR = "crystal_property_extractor.py";
export const ready = loadCss(import.meta.url, "../../css/prop_table.css");

/** A label's markup (<sub>, <sup>, from the registry) kept, everything else escaped. */
export function labelHtml(esc, label) {
  return esc(label || "").replace(/&lt;(\/?)(sub|sup)&gt;/g, "<$1$2>");
}
export function scriptName(s) {
  if (!s) return "";
  if (s === EXTRACTOR) return "extractor";
  return s;
}
/** Where a row came from: its file, the extractor (or another code's reader), a derived property's version. */
export function source(r) {
  const bits = [];
  if (r.file) bits.push(r.file);
  bits.push(scriptName(r.script));
  if (r.derived) bits.push(`${r.derived} v${r.version || "?"}`);
  return bits.filter(Boolean).join(" · ");
}
/** The preset and normalization controls (only when a row shown can be converted); ``units``: {preset, norm, over}. */
export function unitBar(esc, rows, cat, units) {
  if (!cat || !rows.some((r) => PU.choices(r, cat).length)) return "";
  const opt = (v, t, cur) => `<option value="${esc(v)}"${v === cur ? " selected" : ""}>${esc(t)}</option>`;
  const ext = rows.some((r) => r.extensive && (r.atoms > 0 || r.formula_units > 0));
  return `<span class="prp-units">
    <label title="Sets every row's unit. A unit picked in a row's Unit cell wins until this changes.">Units
      <select class="field" data-u="preset" aria-label="Unit preset">${cat.presets.map((p) => opt(p.id, p.label, units.preset)).join("")}</select></label>
    ${ext ? `<label title="Per-cell (extensive) values: as stored (the cell), per atom or per formula unit; a row keeps the unit picked in its Unit cell. Intensive values (a gap, an energy per atom) are not changed.">Normalize
      <select class="field" data-u="norm" aria-label="Normalize extensive values">${Object.entries(PU.NORMS).map(([k, t]) => opt(k, t, units.norm)).join("")}</select></label>` : ""}
  </span>`;
}
/** A row's value and unit cells under the unit state. */
export function unitCells(esc, r, cat, units) {
  const ch = PU.chosen(r, cat, units), s = PU.shown(r, cat, ch);
  const groups = PU.choices(r, cat);
  if (!groups.length) return { val: esc(s.text), unit: esc(s.unit) };
  const key = `${ch.unit}|${ch.norm}`;
  const own = !!units.over[r.name];
  const opts = (g) => g.choices.map((c) => `<option value="${esc(c.key)}"${c.key === key ? " selected" : ""}>${esc(c.label)}</option>`).join("");
  const body = groups.map((g) => (g.group ? `<optgroup label="${esc(g.group)}">${opts(g)}</optgroup>` : opts(g))).join("");
  const tip = own ? "The unit picked for this row (the Units preset at the top resets it)" : "Pick this row's unit";
  return { val: esc(s.text), unit: `<select class="prp-usel${own ? " own" : ""}" aria-label="Unit of ${esc(r.label_plain)}" title="${esc(tip)}">${body}</select>` };
}
/** Update one row's value and unit in place (nothing else is drawn again). */
export function updateRow(tr, r, cat, units) {
  if (!r || r.json) return;
  const ch = PU.chosen(r, cat, units), s = PU.shown(r, cat, ch);
  tr.querySelector(".prp-val .prp-v").textContent = s.text;
  const sel = tr.querySelector("select.prp-usel");
  if (sel) {
    sel.value = `${ch.unit}|${ch.norm}`;
    const own = !!units.over[r.name];
    sel.classList.toggle("own", own);
    sel.title = own ? "The unit picked for this row (the Units preset at the top resets it)" : "Pick this row's unit";
  } else tr.querySelector(".prp-unit").textContent = s.unit;
}
/** The one source of every row, its file and the code that read it ("diamond_sp.out · extractor"; a derived
 * property's name and version stay in its row's tooltip), or null when the rows have several (or none). */
export function oneSource(rows) {
  const of = (r) => [r.file, scriptName(r.script)].filter(Boolean).join(" · ");
  const s = rows.length ? of(rows[0]) : "";
  return s && rows.every((r) => of(r) === s) ? s : null;
}
/** The rows a filter keeps: its words in the label, the database key (or a twin's), or the group. */
export function filterRows(rows, filter) {
  const f = String(filter || "").trim().toLowerCase();
  return f ? rows.filter((r) => `${r.label_plain} ${r.name} ${(r.also || []).join(" ")} ${r.group}`.toLowerCase().includes(f)) : rows;
}
/** The table of ``rows``: ``opts`` {cat (the unit catalog), units, group(r) (the header a row goes under: its group
 * by default), compact ({keys, one}: the Calculation page's Results: the database key a small line under the label,
 * shown when ``keys``; no Source column when ``one``: every row of the run has one source, oneSource)}. Each group's heading once, its rows in the order
 * they come (the payload's: mace/properties/display.rows_sorted); each row carries data-i (its index in ``rows``)
 * and data-name. */
export function table(esc, rows, opts) {
  const { cat, units, compact } = opts;
  const groupOf = opts.group || ((r) => r.group);
  const keyCol = !compact, srcCol = !compact || !compact.one;
  const cols = 3 + keyCol + srcCol;
  const groups = new Map();
  rows.forEach((r, i) => {
    const g = groupOf(r);
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push([r, i]);
  });
  let html = "";
  for (const [g, members] of groups) {
    html += `<tbody class="prp-group"><tr class="prp-gh"><th scope="rowgroup" colspan="${cols}">${esc(g)}</th></tr>`;
    for (const [r, i] of members) {
      const tip = [r.description, r.extracted_at ? `extracted ${r.extracted_at}` : "", r.inputs ? `from ${r.inputs.join(", ")}` : "",
        srcCol ? "" : source(r)].filter(Boolean).join("\n");
      const u = r.json ? null : unitCells(esc, r, cat, units);
      // a carrier value of a molecule in a periodic box: stored, marked not meaningful (mace/properties/molecule_box)
      const note = r.note ? ` <span class="insp-hint prp-note">(${esc(r.note)})</span>` : "";
      const val = (r.json ? `<span class="prp-json">${esc(r.display)}</span> <button type="button" class="tb-btn-text prp-view" data-view="${esc(r.name)}" data-calc="${esc(r.calc_id || "")}">View</button>`
        : `<span class="prp-v">${u.val}</span>`) + note;
      // a text value (a category, a note) wraps; numbers stay on one line (DB-14)
      const text = !r.json && typeof r.value === "string" ? " text" : "";
      const also = r.also && r.also.length ? ` <span class="prp-also" title="${esc(`Also stored as ${r.also.join(", ")}: the same quantity in another unit (pick the unit in the Unit column)`)}">+${r.also.length}</span>` : "";
      const key = `<code>${esc(r.name)}</code>${also}`;
      // the key under the label breaks only after one of its underscores (between its words), never inside a word
      const keyLine = compact && compact.keys ? `<span class="prp-keyline"><code>${esc(r.name).replace(/_/g, "_<wbr>")}</code>${also}</span>` : "";
      html += `<tr data-i="${i}" data-name="${esc(r.name)}"${also ? ` data-also="${esc(r.also.join(" "))}"` : ""}${r.interactive ? ' class="prp-gui"' : ""}><td class="prp-label" title="${esc(tip)}">${labelHtml(esc, r.label)}${keyLine}</td>
        <td class="prp-val${text}">${val}</td><td class="prp-unit">${u ? u.unit : esc(r.unit_text || "")}</td>${keyCol ? `<td class="prp-key">${key}</td>` : ""}
        ${srcCol ? `<td class="prp-src" title="${esc(tip)}">${esc(source(r))}</td>` : ""}</tr>`;
    }
    html += "</tbody>";
  }
  return `<table class="an-table num prp-table${compact ? " compact" : ""}" aria-label="Properties"><thead><tr><th scope="col">Property</th><th scope="col">Value</th><th scope="col">Unit</th>
    ${keyCol ? `<th scope="col">Database key</th>` : ""}${srcCol ? `<th scope="col">Source</th>` : ""}</tr></thead>${html}</table>`;
}
