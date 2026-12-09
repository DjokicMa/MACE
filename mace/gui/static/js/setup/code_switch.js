/* Calculation Setup for a code other than the default (QE.md Q18; QE_PARITY.md §3.3-§3.5; UX-4b §1.1): the code
 * pane under the Code row, in CRYSTAL23's frame. 1 Structure: the file, the Dimensionality list and the code's
 * Structure section; 2 Settings: the numbered calculation grid (Regular / Properties Calculations), the Ensemble
 * list of a time evolution, then the code's other sections (setup/form's answer drawn by schema_form.js, each with
 * its Basic / Advanced switch); 3 Save: the command the pane runs (setup/code/command: mace convert --code <code>
 * --batch <cif> and the generated flags of every value you changed) with Copy, and the launch row: Preview (the
 * input the command writes, nothing moved, as a text document beside Setup: CRYSTAL's deck document), Write Input
 * (setup/code/write, the same command as a task), Run on This Node… and Submit… (as CRYSTAL's: the input written
 * unless it already is, then the dialog on it) and Batch Prepare + Submit… (Batch Setup on this CIF's folder with
 * this code and form, CRYSTAL's order). A refused form or a document that is not a CIF on disk
 * disables them with the reason. Every reason comes from the server; nothing here names a code. */

import { fitLists, launchFooter, FOOT_CODE, render as renderForm } from "./schema_form.js";
import { valuesOf, applyValues } from "./model.js";
import { esc as escHtml, icon as iconHtml, overlayHost, place } from "../ui.js";
import { loadCss } from "../lazy/lazy_util.js";

/** The dimensionality list as the CLI asks it (UX-1 §1.9): 3D first, numbered from 1. */
const DIMS = [[3, "3D (bulk)"], [2, "2D (slab)"], [1, "1D (polymer)"], [0, "0D (molecule)"]];
/** A row's note for its grayed entries (the entries say only "(not available)"): each distinct reason once. */
const grayedLines = (xs, esc) => [...new Set(xs.filter((x) => !x.offered).map((x) => x.reason || x.short || ""))].filter(Boolean)
  .map((r) => `<p class="su-code-meta su-code-grayed">Grayed: ${esc(r)}</p>`).join("");
/** The "next" pane's kinds that cannot follow the run (U-034 a): one line per group, "<group>: BAND, DOSS, …" (`groups`:
 * kind -> mace next's group sentence, setup/next/form), each kind's own reason staying its cell's tooltip; a kind
 * without a group keeps its "Grayed:" line. */
function groupedLines(kinds, groups, h) {
  const by = new Map(), rest = [];
  for (const k of kinds.filter((x) => !x.offered)) {
    const g = groups && groups[k.value];
    if (!g) rest.push(k);
    else (by.get(g) || by.set(g, []).get(g)).push(h.text ? h.text(k.value) : k.value);
  }
  return [...by].map(([g, ks]) => `<p class="su-code-meta su-code-grayed">${h.esc(`${g}: ${ks.join(", ")}`)}</p>`).join("")
    + grayedLines(rest, h.esc);
}

/** The code pane into `body` for document `d` and state `c` (the picked code: name, axes, values, form).
 * `h`: {S, esc, icon, el, path, src, groups, form(host, part), ask(), pick(axis, value), render()} from panel.js
 * (`path`: the CIF on disk the pane reads, null for an edited or unsaved structure; `src`: the file line;
 * `groups`: the calculation groups of setup/schema). */
export function pane(body, d, c, h) {
  const { esc, el } = h;
  const form = c.form;
  const subj = (form && form.subject) || {};
  const axes = subj.axes || {};
  const s1 = el(`<section class="su-step su-code-s1" aria-label="Structure"><h3 id="su-s1"><span class="num">1</span>Structure</h3></section>`);
  if (h.src) s1.appendChild(h.src);
  // a finished run's follow-up (mace convert --code <code> <run>): where the structure and the defaults come from,
  // as CRYSTAL's follow-up pane says it (panel.js parentLine)
  const fol = form && form.layout && form.layout.follow;
  if (fol && !fol.refusal && (fol.banner || []).length) {
    // another code's run (the cross-code follow-up): mace next's banner, the substitutions and what is not carried
    s1.appendChild(el(`<div class="su-parentbox"><p class="su-note su-parent su-code-follow">${h.icon("info")}<span>${bannerHtml(fol.banner, esc)}</span></p></div>`));
  } else if (fol && !fol.refusal && fol.input) {
    // an input without its run (MAG-SPEC §4.9): a new calculation of its structure, no parent; mace convert's Note
    // lines (what it does not read), and its starting spins saved as a magnetic CIF (§4.9 (c))
    const box = el(`<div class="su-parentbox"><p class="su-note su-parent su-code-follow">${h.icon("info")}<span>Geometry and settings from the input <b class="mono">${esc(fol.run)}</b> (no run): a new calculation of its structure (mace convert --code ${esc(fol.code)}); fields marked “from the input” keep its values.</span></p></div>`);
    for (const n of fol.notes || []) box.appendChild(el(`<p class="su-note su-code-input-note"><span>${esc(`Note: ${n}`)}</span></p>`));
    if (fol.spins && h.S && h.S.saveAsMagneticCif) {
      const b = el(`<button class="tb-btn-text" data-mag-cif>${h.icon("save")}<span>Save Structure as Magnetic CIF…</span></button>`);
      b.addEventListener("click", () => h.S.saveAsMagneticCif(d));
      box.appendChild(b);
    }
    s1.appendChild(box);
  } else if (fol && !fol.refusal) {
    s1.appendChild(el(`<div class="su-parentbox"><p class="su-note su-parent su-code-follow">${h.icon("info")}<span>Geometry and settings from the parent run <b class="mono">${esc(fol.run)}</b> (mace convert --code ${esc(fol.code)}); fields marked “from the parent” keep its values.</span></p></div>`));
  }
  const dims = axes.dimensionality || [];
  if (dims.length) {
    const cur = form.selection ? form.selection["axis:dimensionality"] : null;
    const opts = DIMS.map(([v, lab], i) => {
      const x = dims.find((y) => y.value === v);
      if (!x) return "";
      const why = x.offered ? "" : x.reason || "not offered";
      const cap = x.offered ? "" : " (not available)";
      const det = subj.detected_dimensionality === v ? " (detected)" : "";
      return `<option value="${v}"${v === cur ? " selected" : ""}${why ? ` disabled title="${esc(why)}"` : ""}>${esc(`${i + 1} - ${lab}${det}${cap}`)}</option>`;
    }).join("");
    // its default line (R4, U25), in CRYSTAL's wording (setup.py): the kind, then "· detected from the structure" when it is
    // the detected value ("· from the structure": the open cell's when no CIF is read)
    const dv = subj.detected_dimensionality ?? (c.dimensionality == null ? cur : null);
    const di = DIMS.findIndex(([v]) => v === dv);
    const line = di >= 0 ? `<p class="su-code-meta">${esc(`${DIMS[di][1]} · ${subj.detected_dimensionality === dv ? "detected " : ""}from the structure`)}</p>` : "";
    s1.appendChild(el(`<div class="su-code-row su-code-dim"><label for="su-code-dimensionality">Dimensionality</label><select id="su-code-dimensionality" data-cs="dimensionality">${opts}</select>${line}${grayedLines(dims, esc)}</div>`));
  }
  if (subj.note) s1.appendChild(el(`<p class="su-note" id="su-code-note"><span>${esc(subj.note)}</span></p>`));
  if (subj.code_note) body.appendChild(el(`<p class="su-note" id="su-code-version"><span>${esc(subj.code_note)}</span></p>`));   // R456-F-8: under the Code row
  const host1 = el(`<div class="su-form su-form-structure"></div>`);
  s1.appendChild(host1);
  body.appendChild(s1);
  const s2 = el(`<section class="su-step su-code-s2" aria-label="Settings"><h3 id="su-s2"><span class="num">2</span>Settings</h3></section>`);
  const kinds = nextKinds(axes.calc_type || [], h.next);
  if (form) s2.insertAdjacentHTML("beforeend", calcGrid(c, { ...axes, calc_type: kinds }, h) + grayedLines(kinds.filter((x) => x.next), esc));
  const ens = ensembleRow(c, axes, h);
  if (ens) s2.appendChild(ens);
  const host2 = el(`<div class="su-form"></div>`);
  s2.appendChild(host2);
  body.appendChild(s2);
  h.form(host1, "structure");
  h.form(host2, "settings");
  originNote(s2, c, h);                  // where the method or a loaded file's values come from (M6, U14)
  optionsSection(body, c, h);            // the Options file (JSON) section after 2 Settings, as CRYSTAL's
  const { section, bar } = launchRow(d, c, h);
  body.appendChild(section);
  wire(body, d, c, h);
  // the launch row is pinned under the pane as CRYSTAL's footer is (h.foot puts it after the scrolling body)
  if (h.foot) h.foot(bar); else section.appendChild(bar);
  wire(bar, d, c, h);
  // the Dimensionality and Ensemble lists hold their longest entry, as the form's lists do
  requestAnimationFrame(() => fitLists(body));
}

/** The calculation menu after a finished run (setup/codes' kinds for this code, `next`): a kind mace next refuses
 * after the run is grayed with its reason (`next: true`, its "Grayed:" line under the grid); without `next`, `axes`. */
function nextKinds(axes, next) {
  if (!Array.isArray(next)) return axes;
  return axes.map((x) => {
    const k = next.find((y) => y.kind === x.value);
    return k && !k.offered && x.offered ? { ...x, offered: false, reason: k.reason, short: k.short, next: true } : x;
  });
}

/** Decision 43's banner of a cross-code follow-up as the CLI prints it: its head, then one line per item. */
const bannerHtml = (lines, esc) => lines.map((l, i) => (i ? `<br>${esc(String(l).trim())}` : esc(l))).join("");

/** The numbered calculation grid (R8; CRYSTAL's calcSegment): per group, the kinds the code runs and the kinds it
 * runs later (grayed, the caption as the tooltip), and after a finished run the kinds mace next refuses there
 * (grayed, their reason under the grid); a kind the code never runs is not drawn. */
function calcGrid(c, axes, h) {
  const { esc } = h;
  // a kind a later MACE brings: Choice.later, or the capability table's NOT_YET reason ("… arrives in MACE <release>" or "… arrives in the MACE <release> full release")
  const later = (x) => x.later || /arrives in (the )?MACE /.test(x.reason || "");
  const groups = (h.groups || []).length ? h.groups : [{ key: "regular", label: "Regular Calculations", types: [] }];
  const flat = groups.flatMap((g) => (g.types || []).map((t) => t.calc));
  const at = (v) => (flat.includes(v) ? flat.indexOf(v) : flat.length);
  const items = (axes.calc_type || []).filter((x) => x.offered || later(x) || x.next).sort((a, b) => at(a.value) - at(b.value));
  if (!items.length) return "";
  const groupOf = (v) => {
    const g = groups.find((x) => (x.types || []).some((t) => t.calc === v));
    return g ? g.key : groups[0].key;
  };
  let html = `<div class="su-calc grouped su-code-calc" role="radiogroup" aria-label="Calculation type">`;
  // a grayed type's reason: its tooltip and, for a screen reader, a hidden line its aria-describedby names
  const lines = [];
  for (const g of groups) {
    const mine = items.filter((x) => groupOf(x.value) === g.key);
    if (!mine.length) continue;
    html += `<div class="su-calc-cap" role="presentation" data-group="${esc(g.key)}">${esc(g.label)}</div>`;
    for (let k = 0; k < mine.length; k += 3) {
      html += `<div class="su-calc-row">${mine.slice(k, k + 3).map((x, j) => {
        const why = x.offered ? "" : x.short || x.reason || "";
        const wid = `su-cs-why-${String(x.value).replace(/[^A-Za-z0-9_-]/g, "_")}`;
        if (why) lines.push(`<span id="${wid}" hidden>${esc(x.reason || why)}</span>`);
        return `<button type="button" role="radio" aria-checked="${x.value === c.calc_type}" data-cs-calc="${esc(x.value)}" data-n="${k + j + 1}"`
          + `${g.key === "properties" ? ' class="prop' + (why ? " refused" : "") + '"' : why ? ' class="refused"' : ""}`
          + `${why ? ` aria-disabled="true" aria-describedby="${wid}"` : ""} title="${esc(why || x.label || x.value)}">${esc(h.text ? h.text(x.value) : x.value)}</button>`;
      }).join("")}</div>`;
    }
  }
  return html + lines.join("") + "</div>";
}

/** The Ensemble list under the grid (a time evolution only): UX-1's six labels, numbered, grayed with the caption,
 * and its default line: the first one offered, the CLI's default (UX-1 §1.10, `[NVT (canonical)]`). */
function ensembleRow(c, axes, h) {
  const { esc, el } = h;
  const items = axes.ensemble || [];
  if (!items.length) return null;
  const first = items.findIndex((x) => x.offered);
  const line = first >= 0 ? `<p class="su-code-meta">${esc(`Default ${first + 1} - ${items[first].label || items[first].value} · MACE`)}</p>` : "";
  const opts = items.map((x, i) => {
    const why = x.offered ? "" : x.reason || "not offered";
    return `<option value="${esc(x.value)}"${x.value === c.ensemble ? " selected" : ""}${why ? ` disabled title="${esc(why)}"` : ""}>${esc(`${i + 1} - ${x.label || x.value}${why ? " (not available)" : ""}`)}</option>`;
  }).join("");
  return el(`<div class="su-code-row su-code-ens"><label for="su-code-ensemble">Ensemble</label><select id="su-code-ensemble" data-cs="ensemble">${opts}</select>${line}${grayedLines(items, esc)}</div>`);
}

/** The last setup/code/command answer for this form and this source, else null. */
const cmdOf = (c, h) => (c.cmd && c.cmd.form === c.form && c.cmd.path === h.path ? c.cmd : null);

/** The written input, while the command on screen is the one that wrote it (else Run and Submit write it again
 * first: they never launch an input the pane no longer describes). */
const sameArgv = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((x, i) => x === b[i]);
const inputOf = (c, cmd) => (c.input && cmd && !cmd.error && sameArgv(cmd.argv, c.inputArgv) ? c.input : null);

/** 3 Save: the command line and the overwrite switch; and the launch row with the status line, in a bar pinned under
 * the pane as CRYSTAL's footer (Preview, Write Input, Run on This Node…, Submit…, with CRYSTAL's tooltips). */
function launchRow(d, c, h) {
  const { esc, el, icon } = h;
  const cmd = cmdOf(c, h);
  if (c.form && !cmd) ask(d, c, h);
  const why = !c.form ? "Loading the form…" : !cmd ? "Building the command…" : cmd.error || "";
  const line = cmd && cmd.command ? `<code class="su-code-cmd" id="su-code-cmd">${cmdHtml(cmd.command, esc)}</code>` : "";
  const ow = !!c.overwrite;
  const section = el(`<section class="su-step su-code-launch" aria-label="Save"><h3 id="su-s3"><span class="num">3</span>Save</h3>`
    + `<div class="su-code-line">${line}<button type="button" class="btn sm" data-cs="copy"${cmd && cmd.command ? "" : " disabled"}>${icon("copy")}<span>Copy</span></button></div>`
    + (why && c.form && cmd ? `<p class="su-warnline su-code-why" id="su-code-why" role="alert">${icon("triangle-alert")}<span>${esc(why)}</span></p>` : "")
    + layoutHtml(c, h)
    // the label, then the switch and its Yes/No, as a switch row of the form reads
    + `<div class="su-code-ow"><label for="su-code-ow">Overwrite an existing input (a .bak is kept)</label>`
    + `<div class="su-code-ctl"><span class="su-switch"><input type="checkbox" role="switch" id="su-code-ow" data-cs="overwrite" aria-checked="${ow}"${ow ? " checked" : ""}><span aria-hidden="true">${ow ? "Yes" : "No"}</span></span></div></div>`
    + `</section>`);
  // CRYSTAL's footer (setup/panel.js footer, schema_form.js launchFooter: one footer for every code, U-022) with this
  // pane's actions and names; CRYSTAL's sentences, for the input of this code; no Live (this pane previews on Preview)
  const off = why || undefined;
  const bar = el(launchFooter({ hooks: FOOT_CODE, state: statusHtml(c, cmd, why, h), acts: [
    { id: "preview", label: "Preview", icon: "file-text", primary: true, off },
    { id: "write", label: "Write Input", icon: "save", off },
    { id: "runHere", label: "Run on This Node…", icon: "terminal", off, title: "Write this input, then open Run on This Node on it (mace run, previewed first): you confirm there before anything runs" },
    { id: "submit", label: "Submit…", icon: "play", off, title: "Write this input, then open Submit on it: you confirm there before anything is submitted" },
    { id: "batch", label: "Batch Prepare + Submit…", icon: "list-checks", then: true, off: off || batchWhy(h),
      title: "Batch Setup on this folder: these settings for every file like this one, written, then Submit" }] }, icon));
  return { section, bar };
}

/** Where Write Input puts the files, shown before anything is written (U-015, U-036; CRYSTAL's 3 Save): a CIF offers
 * "Own folder: setup/<stem>/" (the default) and "In place: beside <file>", posted as setup/code/write's `layout`
 * ("own" or "beside"); a finished run's follow-up has no choice: it is written beside its parent. */
function layoutOf(c, h) {
  return h.path && /\.cif$/i.test(h.path) ? c.layout || "own" : null;
}
function layoutHtml(c, h) {
  const { esc, icon } = h;
  if (!h.path) return "";
  const file = h.path.split("/").pop();
  const lay = layoutOf(c, h);
  if (!lay) return `<p class="su-target">${icon("folder")}<span>Files go beside ${esc(file)}</span></p>`;
  const stem = file.replace(/\.cif$/i, "");
  return `<div class="su-layout su-code-layout" role="radiogroup" aria-label="Where the input goes">`
    + `<label class="su-radio"><input type="radio" name="su-code-layout" data-cs="layout" value="own"${lay === "own" ? " checked" : ""}><span><b>Own folder: ${esc((cmdOf(c, h) || {}).own_folder || `setup/${stem}/`)}</b></span></label>`
    + `<label class="su-radio"><input type="radio" name="su-code-layout" data-cs="layout" value="beside"${lay === "beside" ? " checked" : ""}><span><b>In place: beside ${esc(file)}</b></span></label></div>`;
}

/** The notes of the written run record in a mace convert log: its "Note: <text>" lines (``cli.NOTE_LINE``), in order. */
const NOTE_HEAD = "Note: ";
const logNotes = (log) => String(log || "").split("\n").filter((l) => l.startsWith(NOTE_HEAD)).map((l) => l.slice(NOTE_HEAD.length));

/** Batch Prepare + Submit… is for a CIF: a finished run's follow-up is set up one at a time (provisional words). */
const batchWhy = (h) => (h.path && /\.cif$/i.test(h.path) ? ""
  : "Batch Setup reads the CIF files of a folder: follow-up batches are set up one at a time (Calculation Setup on the run)");

/** Batch Setup on this CIF's folder for this code, its calculation, method, ensemble and the values you set, this
 * file the representative (CRYSTAL's Batch Prepare + Submit…, setup/panel.js batchFrom). */
function batchFrom(c, h) {
  const path = h.path, f = c.form || {};
  const dir = path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "";
  const preset = { filter: "cif", code: (f.subject && f.subject.code) || c.name, calc: c.calc_type, rep: path,
    method: c.method || null, ensemble: c.ensemble || null, dimensionality: c.dimensionality ?? null, values: { ...(c.values || {}) } };
  h.S.run("calc.batch", { dir, preset });
  h.S.run("calc.setup");                  // Batch is a document of its own: its tables get the room
}

/** The command as units that wrap between flags, never inside one: a flag with its value, or a lone word, each kept on
 * one line (the text, and what Copy copies, are the command as it is). */
function cmdHtml(command, esc) {
  const words = String(command).split(" "), units = [];
  for (let i = 0; i < words.length; i++) {
    const w = words[i], next = words[i + 1];
    if (w.startsWith("-") && next !== undefined && !next.startsWith("-")) { units.push(`${w} ${next}`); i++; } else units.push(w);
  }
  return units.map((u) => (u.length > 48 ? esc(u) : `<span class="su-code-u">${esc(u)}</span>`)).join(" ");
}

/** The footer's state line (CRYSTAL's words, U-022): while a command runs, the busy line with its bar; the last
 * action's text while the command is the one it ran with; else "Input matches these settings" (the input the command
 * on screen writes is these settings, as CRYSTAL's "Deck matches these settings"). */
function statusHtml(c, cmd, why, h) {
  const { esc, icon } = h;
  if (c.status && (!cmd || !c.statusArgv || sameArgv(cmd.argv, c.statusArgv))) {
    if (!c.running) return `<span class="su-code-msg" title="${esc(c.status)}">${esc(c.status)}</span>`;   // two lines, whole in its tooltip
    const pct = Math.round((c.running.progress || 0) * 100);
    return `<span class="spinner sm"></span><span class="su-busy-t">${esc(c.status)}</span>`
      + `<span class="st-task-bar" role="progressbar" aria-label="mace convert" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100"><span style="width:${pct}%"></span></span>`;
  }
  if (why) return "";
  return `<span class="ok">${icon("circle-check")}<span>Input matches these settings</span></span>`;
}

/** setup/code/write as a task, its progress on the state line's bar while it runs. */
async function runTask(c, h, post) {
  c.running = c.running || { progress: 0.02 };
  try {
    return await h.S.apiTask("setup/code/write", post, (t) => {
      if (!c.running || !t || typeof t.progress !== "number") return;
      c.running.progress = t.progress;
      const bar = document.querySelector("#su-code-status .st-task-bar");
      if (bar) { bar.setAttribute("aria-valuenow", String(Math.round(t.progress * 100))); bar.firstElementChild.style.width = `${Math.round(t.progress * 100)}%`; }
    });
  } finally { c.running = null; }
}

/** POST setup/code/command for the current form; a 400 is the reason the launch is off. */
function ask(d, c, h) {
  const f = c.form, path = h.path;
  if (c.cmdAsked === f && c.cmdPath === path) return;
  c.cmdAsked = f;
  c.cmdPath = path;
  const body = { selection: f.selection, values: c.values, path, ...codeDefaults(h.S) };
  const mine = () => c.form === f && c.cmdPath === path;
  h.S.api("setup/code/command", { body }).then((r) => {
    if (!mine()) return;
    c.cmd = { form: f, path, ...r };
    h.render();
  }, (e) => {
    if (!mine()) return;
    c.cmd = { form: f, path, error: e.message };
    h.render();
  });
}

function wire(body, d, c, h) {
  body.addEventListener("change", (e) => {
    const t = e.target;
    if (t.dataset.cs === "dimensionality") { c.dimensionality = Number(t.value); c.cmd = null; h.ask(); h.render(); }
    else if (t.dataset.cs === "ensemble") h.pick("ensemble", t.value);
    else if (t.dataset.cs === "overwrite") { c.overwrite = t.checked; h.render(); }
    else if (t.dataset.cs === "layout") { c.layout = t.value; h.render(); }
  });
  body.addEventListener("click", async (e) => {
    const g = e.target.closest && e.target.closest("button[data-cs-calc]");
    if (g) {
      if (g.getAttribute("aria-disabled") !== "true" && g.dataset.csCalc !== c.calc_type) h.pick("calc_type", g.dataset.csCalc);
      return;
    }
    const b = e.target.closest && e.target.closest("button[data-cs]");
    if (!b || b.disabled) return;
    const act = b.dataset.cs;
    const cmd = cmdOf(c, h);
    if (act === "copy" && cmd && cmd.command) { await h.S.copyText(cmd.command, "Command copied"); return; }
    const lay = layoutOf(c, h);
    const post = { selection: c.form.selection, values: c.values, path: h.path, overwrite: !!c.overwrite, ...(lay ? { layout: lay } : {}), ...codeDefaults(h.S) };
    c.statusArgv = cmd && !cmd.error ? cmd.argv : null;
    if (act === "preview" && cmd && !cmd.error) {
      c.status = `Running ${cmd.command}`;
      c.running = { progress: 0.02 };
      h.render();
      try {
        const r = await runTask(c, h, { ...post, preview: true });
        if (r.code || typeof r.preview !== "string") c.status = r.refused || `mace convert stopped (exit ${r.code})`;
        else {
          // the input as a text document beside Setup (CRYSTAL's deck document, shell.js setupDeck), with the run
          // record's notes as mace convert prints them after its Wrote lines (the CLI's and MCP's same lines)
          const also = r.preview_also || "";
          // U-016 i: the pseudopotentials as one line first, the notes under it (the family's first use last)
          const notes = Array.isArray(r.notes) ? [r.preview_head, ...r.notes].filter(Boolean) : logNotes(r.log);
          h.S.setupDeck(d, { deck: r.preview, deck_name: r.preview_name || "", command: cmd.command, codeArgv: r.argv,
            notes, also }, true);
          c.status = `Preview of ${r.preview_name || "the input"}: nothing written${also ? `; Write Input ${also}` : ""}`;
        }
      } catch (err) { c.status = err.message; }
      h.render();
      return;
    }
    if (act === "write" && cmd && !cmd.error) { await writeInput(c, h, cmd, post); return; }
    if (act === "batch") { batchFrom(c, h); return; }
    // CRYSTAL's Run on This Node… / Submit… (setup/panel.js submitDeck): refused up front while the GUI is open to the
    // network; the input written unless the one on disk is this command's; then the shell's dialog on it (shell.js
    // submitTargets passes paths through), where you confirm
    if ((act === "runHere" || act === "submit") && cmd && !cmd.error) {
      let caps = {};
      try { caps = await h.S.api("submit/capabilities"); } catch (err) { caps = {}; }
      if (caps.network) { h.S.toast(`${act === "runHere" ? "Running" : "Submitting"} is turned off while MACE GUI is open to the network`, "error"); return; }
      const input = inputOf(c, cmd) || (await writeInput(c, h, cmd, post));
      if (input && inputOf(c, cmdOf(c, h))) h.S.run(`calc.${act}`, { paths: [input] });
    }
  });
}

/** Write Input (setup/code/write as a task): the status line says what was written or why not; the written input,
 * or null. */
async function writeInput(c, h, cmd, post) {
  c.status = `Running ${cmd.command}`;
  c.running = { progress: 0.02 };
  h.render();
  try {
    const r = await runTask(c, h, post);
    if (r.code) {
      c.status = r.refused || `mace convert stopped (exit ${r.code})`;
      c.written = [];
      c.input = c.inputArgv = null;
    } else {
      c.written = r.written || [];
      c.input = r.input || null;
      c.inputArgv = r.argv || null;
      c.status = `Wrote ${c.written.join(", ")}${(r.backups || []).length ? ` (kept ${r.backups.join(", ")})` : ""}`;
      h.S.refreshFiles();
    }
  } catch (err) { c.status = err.message; }
  h.render();
  return c.input;
}

/** Settings › Calculation defaults' method of each code (a run made from a CIF; a follow-up keeps its parent's), sent
 * with every setup/form and setup/code/* body: the server takes it as the form's method and never reads the
 * MACE_SETUP_* variables (M6). Blank is MACE's own default. */
const SETTING_KEYS = { qe_functional: "qeFunctional", lammps_force_field: "lammpsForceField", rejoin: "rejoin", rejoin_margin: "rejoinMargin" };
export const codeDefaults = (S) => Object.fromEntries(Object.entries(SETTING_KEYS).map(([k, key]) => [k, k === "rejoin_margin" ? String(S.setting(key) ?? "") : S.setting(key) || ""]));

/** A line per value whose source is not the form itself, as the CLI's banner names them ("<label>: <value> · from
 * <source>"): the method Settings › Calculation defaults gave a run without a parent, and the values a loaded options
 * file gave that are still the form's. */
function originNote(host, c, h) {
  const { esc, el, icon } = h;
  const L = (c.form && c.form.layout) || {};
  const lines = [];
  if (L.setting) lines.push(`${L.setting.label}: ${L.setting.display} · from your settings (Settings › Calculation defaults)`);
  const ld = c.opts && c.opts.loaded;
  if (ld) {
    for (const r of ld.rows) {
      const kept = r.key === "method" ? c.method === ld.selection.method : JSON.stringify(c.values[r.key]) === JSON.stringify(ld.values[r.key]);
      if (kept) lines.push(`${r.label}: ${r.display} · from ${ld.name}`);
    }
  }
  if (!lines.length) return;
  host.appendChild(el(`<p class="su-note su-code-origin" id="su-code-origin">${icon("info")}<span>${lines.map(esc).join("<br>")}</span></p>`));
}

/** The Options file (JSON) section (U14; CRYSTAL's section, panel.js advanced(): the same title and place, collapsed
 * until opened): the file `mace convert --code <code> --save-options` writes for this form (setup/code/options view,
 * shown when the section opens), its name in the CIF's folder (Settings' Options file name, else <code>_options.json,
 * the file --batch reads), Load… (the form takes the file's values, each line "· from <file>") and Save…. Its own
 * listeners; nothing here names a code. */
function optionsSection(body, c, h) {
  const { esc, el, icon, S } = h;
  const o = c.opts || (c.opts = { open: false, name: "", overwrite: false, status: "" });
  const code = (c.form && c.form.subject && c.form.subject.code) || c.name || "";
  const pref = S.setting("optionsFileName");
  const name = o.name || (pref && pref !== "gui_options.json" ? pref : `${code}_options.json`);
  const sec = el(`<div class="su-sec su-code-opts${o.open ? "" : " collapsed"}" data-sec="Options file (JSON)">`
    + `<button type="button" class="su-sec-h" aria-expanded="${o.open}">${icon("chevron-down")}<span>Options file (JSON)</span>`
    + `<span class="su-count">${o.loaded ? esc(o.loaded.name) : ""}</span></button><div class="su-rows"></div></div>`);
  const rows = sec.querySelector(".su-rows");
  if (o.open) {
    const v = o.view && o.view.form === c.form && JSON.stringify(o.view.values) === JSON.stringify(c.values) ? o.view : null;
    if (!v) viewOptions(c, h);
    rows.appendChild(el(`<p class="su-h">The file <code>mace convert --code ${esc(code)} --save-options</code> writes for this form; `
      + `<code>mace convert --code ${esc(code)} --batch --options-file ${esc(name)}</code> reads it.</p>`));
    rows.appendChild(el(`<div class="su-code-preview" id="su-code-json"><div class="su-code-preview-h"><span class="mono">${esc(name)}</span></div>`
      + `<pre class="mono" tabindex="0" aria-label="The options file" aria-readonly="true">${esc(v ? v.text : o.viewError || "Building the file…")}</pre></div>`));
    // the pane's own label / control rows (the Overwrite switch of 3 Save)
    rows.appendChild(el(`<div class="su-code-ow"><label for="su-code-optname">File</label><div class="su-code-ctl">`
      + `<input id="su-code-optname" class="field mono" value="${esc(name)}" spellcheck="false"></div></div>`));
    rows.appendChild(el(`<div class="su-code-ow"><label for="su-code-optover">Overwrite an existing file</label><div class="su-code-ctl">`
      + `<span class="su-switch"><input type="checkbox" role="switch" id="su-code-optover" aria-checked="${!!o.overwrite}"${o.overwrite ? " checked" : ""}>`
      + `<span aria-hidden="true">${o.overwrite ? "Yes" : "No"}</span></span></div></div>`));
    rows.appendChild(el(`<div class="su-json-acts"><button type="button" class="tb-btn-text" data-cso="load">${icon("upload")}<span>Load…</span></button>`
      + `<button type="button" class="tb-btn-text primary" data-cso="save"${v ? "" : " disabled"}>${icon("save")}<span>Save…</span></button></div>`));
    // the message of Load… and Save… on its own line under the buttons, at the section's width (U-033)
    rows.appendChild(el(`<div class="su-json-state muted small" id="su-code-optstate" role="status">${esc(o.status || "")}</div>`));
  }
  body.appendChild(sec);
  // ... and in view: after each draw until the form and the command of the loaded file are back (the rows above move)
  if (o.reveal && o.open && o.status) {
    if (cmdOf(c, h) && o.view && o.view.form === c.form) o.reveal = false;
    requestAnimationFrame(() => { const s = sec.querySelector("#su-code-optstate"); if (s && s.isConnected) s.scrollIntoView({ block: "nearest" }); });
  }
  sec.addEventListener("input", (e) => { if (e.target.id === "su-code-optname") o.name = e.target.value.trim(); });
  sec.addEventListener("change", (e) => { if (e.target.id === "su-code-optover") { o.overwrite = e.target.checked; h.render(); } });
  sec.addEventListener("click", async (e) => {
    const head = e.target.closest(".su-sec-h"), b = e.target.closest("button[data-cso]");
    if (!head && !b) return;
    e.stopPropagation();                  // the panel's own section switch keeps CRYSTAL's state; this one is the pane's
    if (head) { o.open = !o.open; h.render(); return; }
    if (b.disabled) return;
    const req = { ...optionsBody(c, h), action: b.dataset.cso, name: o.name || name, overwrite: !!o.overwrite };
    try {
      const r = await S.api("setup/code/options", { body: req });
      if (b.dataset.cso === "save") { o.status = `Saved ${r.written}`; S.refreshFiles(); }
      else {
        // the form takes the file's calculation, dimensionality, model and values, as --options-file gives them
        const sel = r.selection || {};
        if (sel.calc_type) c.calc_type = sel.calc_type;
        if (sel.dimensionality !== null && sel.dimensionality !== undefined) c.dimensionality = sel.dimensionality;
        if (sel.method) c.method = sel.method;
        c.values = { ...r.values };
        c.cmd = null;
        o.loaded = r;
        o.status = `Loaded ${r.file}`;
        h.ask();
      }
    } catch (err) { o.status = err.message; }
    o.reveal = true;
    h.render();
  });
}

const optionsBody = (c, h) => ({ selection: c.form.selection, values: c.values, path: h.path, ...codeDefaults(h.S) });

/** setup/code/options view for the current form: the text the section shows (a refusal is shown in its place). */
function viewOptions(c, h) {
  const o = c.opts, f = c.form, values = c.values;
  if (!f || o.asking === f) return;
  o.asking = f;
  h.S.api("setup/code/options", { body: { ...optionsBody(c, h), action: "view" } }).then((r) => {
    if (c.form !== f) return;
    o.asking = null;
    o.view = { form: f, values, text: r.text };
    o.viewError = "";
    h.render();
  }, (e) => {
    if (c.form !== f) return;
    o.asking = null;
    o.viewError = e.message;
    h.render();
  });
}

/** The default code after another code's finished run (decision 40; F456-207): what mace next offers there, in
 * CRYSTAL's frame, and the deck mace next writes. 1 Structure: the run and mace next's banner for these answers;
 * 2 Settings: the calculation grid of setup/codes' kinds for the code (`row.kinds`; a kind mace next refuses after this
 * run grayed, its reason as a "Grayed:" line), the hand-off rows of the picked kind (setup/next/form's fields: the MD
 * frame, the FREQ geometry, the MD supercell, the dropped dispersion, each with the CLI's default line) and the Options
 * file row (a JSON file of the run's folder, mace convert's options: --options-file); 3 Save: the mace next command
 * with Copy, the Overwrite switch, and the launch row pinned under the pane (Preview: the deck as a text document
 * beside Setup, nothing written; Write Input: setup/next/write, the same command as a task). `st.nextKind` keeps the
 * pick, `st.next` the answers. Every text but the frame's and the row labels' comes from the server. For the default
 * code's own deck (round 225 item 3) setup/next/form answers the form of the questions mace next asks (`optionform`:
 * the hand-off rows first, then the single Setup's rows of those questions), drawn by nextForm; its answers are posted
 * with Preview and Write Input. */
export function nextPane(body, st, row, h) {
  const { esc, el, icon } = h;
  // the kinds CRYSTAL's own grid draws (setup/schema's groups), the others' reasons stay mace next's
  const drawn = new Set((h.groups || []).flatMap((g) => (g.types || []).map((t) => t.calc)));
  const kinds = (row.kinds || []).filter((k) => !drawn.size || drawn.has(k.kind))
    .map((k) => ({ value: k.kind, label: k.kind, offered: k.offered, reason: k.reason, short: k.short, next: !k.offered, command: k.command }));
  if (!kinds.some((k) => k.offered && k.value === st.nextKind)) st.nextKind = (kinds.find((k) => k.offered) || {}).value || null;
  const pick = kinds.find((k) => k.value === st.nextKind) || null;
  const nx = st.next && st.next.path === h.path ? st.next
    : (st.next = { path: h.path, values: {}, answers: {}, options_file: "", overwrite: false, form: null, asked: null, status: "", statusSig: null });
  const sig = JSON.stringify([h.path, st.nextKind, nx.values, nx.options_file, nx.answers]);
  if (pick && h.path && nx.asked !== sig) askNext(nx, sig, st.nextKind, h);
  const f = nx.form && nx.form.sig === sig ? nx.form : null;
  const pane = el(`<div class="su-next-pane"></div>`);
  const s1 = el(`<section class="su-step su-code-s1" aria-label="Structure"><h3 id="su-s1"><span class="num">1</span>Structure</h3></section>`);
  if (h.src) s1.appendChild(h.src);
  const banner = f && Array.isArray(f.banner) && f.banner.length ? bannerHtml(f.banner, esc)
    : `Geometry from the ${esc(h.parent)} run <b class="mono">${esc(h.run || "")}</b> (a cross-code follow-up: mace next --code ${esc(row.name)}).`;
  s1.appendChild(el(`<div class="su-parentbox"><p class="su-note su-parent su-code-follow">${icon("info")}<span>${banner}</span></p></div>`));
  pane.appendChild(s1);
  const s2 = el(`<section class="su-step su-code-s2" aria-label="Settings"><h3 id="su-s2"><span class="num">2</span>Settings</h3></section>`);
  s2.insertAdjacentHTML("beforeend", calcGrid({ calc_type: st.nextKind }, { calc_type: kinds }, h));
  // the picked kind's rows right under the grid (the grayed kinds' long reasons after them, so a row that turns the
  // launch on is in view)
  if (f && !f.error) for (const x of f.fields || []) s2.appendChild(nextRow(x, nx, h));
  if (f && !f.error) s2.appendChild(optionsRow(f, nx, h));
  // then the questions mace next asks (the document's sections after its hand-off section, which the rows above draw)
  const form = f && !f.error && f.optionform ? nextForm(f, nx, h) : null;
  if (form) s2.appendChild(form);
  // U-034 a: one line per group once setup/next/form has answered (none while it is asked, so the lines do not jump)
  s2.insertAdjacentHTML("beforeend", f ? groupedLines(kinds, f.groups, h) : pick && h.path ? "" : grayedLines(kinds, esc));
  pane.appendChild(s2);
  const cmd = f && f.command ? f.command : pick && pick.command ? pick.command : "";
  const why = !pick ? "Nothing can follow this run in this code" : !h.path ? "Save the run's folder first" : !f ? "Building the command…"
    : f.error || f.refusal || "";
  const ow = !!nx.overwrite;
  pane.appendChild(el(`<section class="su-step su-code-launch" aria-label="Save"><h3 id="su-s3"><span class="num">3</span>Save</h3>`
    + `<div class="su-code-line">${cmd ? `<code class="su-code-cmd" id="su-code-cmd">${cmdHtml(cmd, esc)}</code>` : ""}`
    + `<button type="button" class="btn sm" data-cs="copy"${cmd ? "" : " disabled"}>${icon("copy")}<span>Copy</span></button></div>`
    + (why && f ? `<p class="su-warnline su-code-why" id="su-code-why" role="alert">${icon("triangle-alert")}<span>${esc(why)}</span></p>`
      : !pick ? `<p class="su-note su-code-why"><span>${esc(why)}</span></p>` : "")
    + `<div class="su-code-ow"><label for="su-code-ow">Overwrite an existing deck (a .bak is kept)</label>`
    + `<div class="su-code-ctl"><span class="su-switch"><input type="checkbox" role="switch" id="su-code-ow" data-nx="overwrite" aria-checked="${ow}"${ow ? " checked" : ""}><span aria-hidden="true">${ow ? "Yes" : "No"}</span></span></div></div>`
    + `</section>`));
  body.appendChild(pane);
  // the launch row (code panes' footer): Preview and Write Input run the command; a refusal turns them off with it
  // the one footer (launchFooter, U-022) with this pane's two actions and its data-nx names; its state line in
  // CRYSTAL's words ("Deck matches these settings": mace next writes a CRYSTAL deck)
  const status = nx.status && nx.statusSig === sig ? `<span class="su-code-msg" title="${esc(nx.status)}">${esc(nx.status)}</span>`
    : why ? "" : `<span class="ok">${icon("circle-check")}<span>Deck matches these settings</span></span>`;
  // U-034 c: while its preview runs, Preview is busy and off (the run takes seconds to a minute)
  const busy = nx.busy === sig;
  const bar = el(launchFooter({ hooks: { ...FOOT_CODE, attr: "data-nx" }, state: status, acts: [
    { id: "preview", label: "Preview", icon: "file-text", primary: true, off: why || undefined,
      attrs: busy && !why ? ' disabled aria-busy="true"' : "" },
    { id: "write", label: "Write Input", icon: "save", off: why || undefined }] }, icon));
  if (h.foot) h.foot(bar); else pane.appendChild(bar);
  pane.addEventListener("change", (e) => {
    const t = e.target, k = t.dataset && t.dataset.nx;
    if (!k) return;
    if (k === "overwrite") nx.overwrite = t.checked;
    else if (k === "options") nx.options_file = t.value;
    else if (k.startsWith("value:")) {
      const key = k.slice(6), x = ((f && f.fields) || []).find((y) => y.key === key);
      const v = String(t.value || "").trim();
      if (!v || (x && x.default && v === String(x.default.value))) delete nx.values[key]; else nx.values[key] = v;
    }
    h.render();
  });
  const act = async (e) => {
    const g = e.target.closest && e.target.closest("button[data-cs-calc]");
    if (g) {
      if (g.getAttribute("aria-disabled") !== "true" && g.dataset.csCalc !== st.nextKind) { st.nextKind = g.dataset.csCalc; h.render(); }
      return;
    }
    const b = e.target.closest && e.target.closest("button[data-cs=copy], button[data-nx]");
    if (!b || b.disabled) return;
    if (b.dataset.cs === "copy") { if (cmd) await h.S.copyText(cmd, "Command copied"); return; }
    const what = b.dataset.nx;
    if ((what !== "preview" && what !== "write") || why) return;
    const post = { path: h.path, calc_type: st.nextKind, values: { ...nx.values }, answers: { ...nx.answers }, options_file: nx.options_file || "", overwrite: ow };
    nx.status = what === "preview" ? "Writing the preview…" : `Running ${cmd}`;
    nx.statusSig = sig;
    nx.busy = what === "preview" ? sig : null;
    h.render();
    try {
      const r = await h.S.apiTask("setup/next/write", what === "preview" ? { ...post, preview: true } : post);
      if (r.code || (what === "preview" && typeof r.preview !== "string")) nx.status = r.refused || `mace next stopped (exit ${r.code})`;
      else if (what === "preview") {
        // the deck as a text document beside Setup (CRYSTAL's deck document, shell.js setupDeck)
        h.S.setupDeck(h.d, { deck: r.preview, deck_name: r.preview_name || "", command: r.command, codeArgv: r.argv, notes: [], also: "" }, true);
        nx.status = `Preview of ${r.preview_name || "the deck"}: nothing written`;
      } else {
        nx.status = `Wrote ${(r.written || []).join(", ")}${(r.backups || []).length ? ` (kept ${r.backups.join(", ")})` : ""}`;
        h.S.refreshFiles();
      }
    } catch (err) { nx.status = err.message; }
    nx.statusSig = sig;
    nx.busy = null;
    h.render();
  };
  pane.addEventListener("click", act);
  bar.addEventListener("click", act);
}

/** POST setup/next/form for the picked kind and answers (`full`: with the form of the questions mace next asks, a task
 * of a few CLI runs): the banner, the rows, the options files and the command (a refusal of these answers as
 * `refusal`; a 400 as `error`, the launch off with it). */
function askNext(nx, sig, kind, h) {
  nx.asked = sig;
  const body = { path: h.path, calc_type: kind, values: { ...nx.values }, answers: { ...nx.answers }, options_file: nx.options_file || "", full: true };
  h.S.apiTask("setup/next/form", body).then((r) => {
    if (nx.asked !== sig) return;
    nx.form = { ...r, sig };
    h.render();
  }, (e) => {
    if (nx.asked !== sig) return;
    nx.form = { sig, error: e.message, fields: [], options_files: [] };
    h.render();
  });
}

/** The questions mace next asks for the default code's own deck: setup/next/form's form document (`optionform`) less its
 * hand-off section (nextRow draws those rows), drawn by schema_form.js as CRYSTAL's own form is (panel.js cryForm);
 * a change goes into the answers by model.js applyValues against `f.form` (the single Setup's rule: a value equal to
 * its default is no answer). null when the command asks nothing (an options file, a refusal). */
function nextForm(f, nx, h) {
  const doc = f.optionform, hand = new Set((f.fields || []).map((x) => x.key));
  const fields = (doc.fields || []).filter((x) => !hand.has(x.key));
  if (!fields.length) return null;
  const used = new Set(fields.map((x) => x.section));
  const host = h.el(`<div class="su-next-form"></div>`);
  renderForm(host, { ...doc, fields, sections: (doc.sections || []).filter((s) => used.has(s.id)) },
    valuesOf(f, nx.answers, {}, {}), (next) => {
      const was = valuesOf(f, nx.answers, {}, {});
      const keys = [...new Set([...Object.keys(was), ...Object.keys(next)])]
        .filter((k) => !hand.has(k) && JSON.stringify(was[k]) !== JSON.stringify(next[k]));
      if (!keys.length) return;
      const ch = Object.fromEntries(keys.map((k) => [k, next[k]]));
      // a Method type change drops the functional (CRT-UX M8, as in CRYSTAL's own form): the default inside the new type
      const m = (f.form || []).find((r) => r.id === "method");
      if ("method" in ch && m && String(nx.answers.method ?? m.value) !== String(ch.method)) delete nx.answers.functional;
      applyValues({ answers: nx.answers, patches: {}, flags: {}, hand: null }, f, ch, (o) => o);
      h.render();
    }, { tiers: true, numbers: true, unitsAfter: true, defaultLine: "all" });
  return host;
}

/** One hand-off row of setup/next/form (its label, its choices numbered as the CLI asks them or a text for the MD
 * frame rule, the CLI's default line), as the Dimensionality row is drawn; posted back by its key. */
function nextRow(x, nx, h) {
  const { esc, el } = h;
  const id = `su-next-${x.key}`;
  const cur = nx.values[x.key] ?? (x.default ? x.default.value : "");
  const line = x.default && x.default.line ? `<p class="su-code-meta">${esc(x.default.line)}</p>` : "";
  const ctl = Array.isArray(x.choices) && x.choices.length
    ? `<select id="${id}" data-nx="value:${esc(x.key)}">${x.choices.map((c) => `<option value="${esc(c.value)}"${c.value === cur ? " selected" : ""}>${esc(`${c.num} - ${c.label || c.value}`)}</option>`).join("")}</select>`
    : `<input id="${id}" class="field mono" data-nx="value:${esc(x.key)}" value="${esc(nx.values[x.key] || "")}" placeholder="${esc(x.default ? x.default.value : "")}" spellcheck="false">`;
  return el(`<div class="su-code-row su-next-row" data-key="${esc(x.key)}" title="${esc(x.help || "")}"><label for="${id}">${esc(x.label)}</label>${ctl}${line}</div>`);
}

/** The Options file row: a JSON file of the run's folder (mace convert's options, the deck's settings as one mapping:
 * mace next --options-file), or none (the cross-code defaults: the method matched to the parent's). */
function optionsRow(f, nx, h) {
  const { esc, el } = h;
  const files = f.options_files || [];
  const opts = [`<option value=""${nx.options_file ? "" : " selected"}>None</option>`]
    .concat(files.map((n) => `<option value="${esc(n)}"${n === nx.options_file ? " selected" : ""}>${esc(n)}</option>`)).join("");
  return el(`<div class="su-code-row su-next-row su-next-opts" data-key="options_file"><label for="su-next-options">Options file</label>`
    + `<select id="su-next-options" data-nx="options">${opts}</select>`
    + `<p class="su-code-meta">${esc(files.length ? "mace convert's options in the run's folder (--options-file); none: the parent's method matched" : "No JSON file in the run's folder; none: the parent's method matched")}</p></div>`);
}

/** The id of a form's Structure section (drawn in 1 Structure), "" when it has none. */
function structureSection(form) {
  const L = form && form.layout;
  const s = L ? (L.sections || []).find((x) => x.id === "structure" || x.label === "Structure") : null;
  return s ? s.id : null;
}

/** The form as `part` of the pane draws it: "structure" only the Structure section, "settings" every other
 * section, none the whole form (the Workflow dialog's code step: F456-122, one function for both); the display
 * questions (G9) become rows of their section and the group captions go on their lists. */
export function formPart(form, part) {
  const L = form.layout;
  const out = { ...form, selection: { ...(form.selection || {}) } };
  // the method mace convert writes without a method flag: what the force-field row shows until one is picked
  const dm = (form.subject || {}).default_method;
  if (dm && out.selection["axis:method"] == null) out.selection["axis:method"] = dm;
  if (L && L.group_short) {
    out.fields = (form.fields || []).map((f) => (L.group_short[f.key] && Array.isArray(f.groups)
      ? { ...f, groups: f.groups.map((g) => (L.group_short[f.key][g.label] ? { ...g, short: L.group_short[f.key][g.label] } : g)) } : f));
  }
  // the default each value you set replaces (code_setup.py's layout `initial`): the field's `default.initial`, which
  // schema_form.js names on the changed row's line (U-032 b)
  if (L && L.initial) {
    out.fields = (out.fields || []).map((f) => (typeof L.initial[f.key] === "string" && f.default
      ? { ...f, default: { ...f.default, initial: L.initial[f.key] } } : f));
  }
  if (L && Array.isArray(L.questions) && L.questions.length) {
    const rows = L.questions.map((q) => ({ axis: `display:${q.id}`, section: q.section, label: q.label, choices: q.choices,
      groups: [], default: q.default }));
    out.axis_rows = [...rows, ...(form.axis_rows || [])];
    for (const q of L.questions) if (out.selection[`axis:display:${q.id}`] == null) out.selection[`axis:display:${q.id}`] = q.default.value;
  }
  // a code whose method is neither a field (QE's method.functional) nor an axis row (LAMMPS's force field) keeps
  // its method list as one row, so the header select's job is never lost (the development fakes)
  const methods = ((form.subject || {}).axes || {}).method || [];
  if (methods.length && !(form.fields || []).some((f) => f.key.startsWith("method."))
      && !(out.axis_rows || []).some((r) => r.axis === "method")) {
    const secs = L ? L.sections || [] : [];
    const sec = (secs.find((x) => x.id === "method") || secs.find((x) => x.id !== structureSection(form)) || { id: "" }).id;
    out.axis_rows = [{ axis: "method", section: sec, label: "Method", groups: [], choices: methods.map((x, i) => ({ ...x, num: i + 1 })),
      default: { line: "" } }, ...(out.axis_rows || [])];
  }
  if (!L) return part === "structure" ? null : out;
  // a merged question's default line names where its default comes from (UX-2 §1, UX-3 §1): when the default is the
  // only choice offered and the others share one caption, that caption ("Default 1 - Atoms only · hybrid stresses in
  // QE do not match the energy"); else as its first key's line does ("Default 2 - Cell and atoms · MACE (pw.x: no
  // default)"), never the pick's own source (" · your value", formerly " · yours")
  const byKey = new Map((form.fields || []).map((f) => [f.key, f]));
  const merged = (L.merged || []).map((q) => {
    if (typeof q.line !== "string" || !q.line || q.line.includes(" · ")) return q;
    const cs = q.choices || [], on = cs.filter((c) => c.offered !== false), off = cs.filter((c) => c.offered === false);
    const caps = [...new Set(off.map((c) => c.short || ""))];
    if (cs.length > 1 && on.length === 1 && on[0].label === q.initial && caps.length === 1 && caps[0]) {
      return { ...q, line: `${q.line} · ${caps[0]}` };
    }
    const f = byKey.get((q.keys || [])[0]);
    const fl = f && f.default && typeof f.default.line === "string" ? f.default.line : "";
    const at = fl.indexOf(" · ");
    return at >= 0 && !YOURS.includes(fl.slice(at)) ? { ...q, line: q.line + fl.slice(at) } : q;
  });
  if (!part) return { ...out, layout: { ...L, merged } };
  const sid = structureSection(form);
  if (sid === null) return part === "structure" ? null : { ...out, layout: { ...L, merged } };
  const keep = (s) => (part === "structure" ? s.id === sid : s.id !== sid);
  out.layout = { ...L, merged, sections: (L.sections || []).filter(keep) };
  if (out.axis_rows) out.axis_rows = out.axis_rows.filter((r) => keep({ id: r.section || "" }));
  return out;
}

// the source a default line names for a value you set (UX-POLISH's "· your value"; "· yours" before it): a merged
// question's default line never takes it from its first key
const YOURS = [" · your value", " · yours"];

/* ---------------------------------------------------------------- What This Build Runs… (round 229 item 9) */
/** A status's mark (decoration beside its word, aria-hidden) and class: the three words of a version table, a version
 * the build is below ("needs <code> <version>") and a feature the recorded build lacks (CF1's "not in this build"). */
const FEAT_MARKS = { validated: ["✓", "ok"], checked: ["✓", "ok"], untested: ["○", "muted"], needs: ["!", "warn"], other: ["✕", "bad"] };
const featMark = (s) => FEAT_MARKS[s] || FEAT_MARKS[String(s).startsWith("needs ") ? "needs" : "other"];
let featOpen = null, featSeq = 0;
// the button that is to hold the keyboard focus ({btn, row, code}): the one focused last, or the one Escape gave it
// back to; a row drawn again in the meantime puts its new button there (codeRowExtra)
let featFocus = null;

/** The Code row's hook (round 229 item 9): into `span` (the row's `span.code-row-extra`, after the code menu) the
 * button "What This Build Runs…" for `code`. It opens a popover with what `mace codes CODE` prints
 * (setup/code/features: the groups Calculation types, Methods and Keywords with the columns Feature, Status here
 * and Note), titled with the code and its installed version, in the shell's overlay layer (ui.js overlayHost and
 * place). `h`: {path: the document as setup/codes takes it (a finished run's banner version), api: the shell's GET
 * (window.MACE.api)}. Setup, Batch Setup and the workflow builder call it after their Code row is drawn and after
 * each change of the code. */
export function codeRowExtra(span, code, h = {}) {
  if (!span || !code) return;
  loadCss(import.meta.url, "../../css/setup.css");
  const b = document.createElement("button");
  b.type = "button";
  b.className = "tb-btn-text sm code-feat-btn";
  b.textContent = "What This Build Runs…";
  b.setAttribute("aria-haspopup", "dialog");
  b.setAttribute("aria-expanded", String(!!(featOpen && featOpen.code === code && featOpen.row === hostId(span))));
  b.addEventListener("click", () => (featOpen && featOpen.btn === b ? closeFeatures(true) : openFeatures(b, code, h)));
  span.replaceChildren(b);
  const row = hostId(span);
  b.addEventListener("focus", () => { featFocus = { btn: b, row, code }; });
  // the host drew its row again while the popover was open: the new button is its button
  if (featOpen && featOpen.code === code && featOpen.row === row && !featOpen.btn.isConnected) {
    featOpen.btn = b;
    requestAnimationFrame(placeFeatures);
  }
  // ... and while its button held the focus (or Escape closed the popover while the row was being drawn): the new
  // button takes the focus back, unless the user has put it elsewhere since
  const a = document.activeElement;
  if (featFocus && !featFocus.btn.isConnected && featFocus.row === row && featFocus.code === code && (!a || a === document.body)) {
    b.focus({ preventScroll: true });
  }
}
const hostId = (el) => ((el && el.closest("[id]")) || {}).id || "";

function featTable(group, rows) {
  const cells = rows.map((r) => {
    const [mark, cls] = featMark(r.status);
    return `<tr><td>${escHtml(r.feature)}</td><td class="code-feat-s"><span class="code-feat-m ${cls}" aria-hidden="true">${mark}</span>${escHtml(r.status)}</td>`
      + `<td>${escHtml(r.note || "")}</td></tr>`;
  }).join("");
  return `<table class="code-feat-t"><caption>${escHtml(group)}</caption><thead><tr><th scope="col">Feature</th><th scope="col">Status here</th>`
    + `<th scope="col">Note</th></tr></thead><tbody>${cells}</tbody></table>`;
}

function placeFeatures() {
  if (!featOpen) return;
  const { pop, btn } = featOpen;
  // under its button; while the host draws its row again, at the button's last place, kept inside the window
  if (btn.isConnected) featOpen.rect = btn.getBoundingClientRect();
  const r = featOpen.rect;
  if (!r) return;
  // never over its button: as tall as the larger room below or above it (the rest scrolls), as plotkit.js's menus
  const z = window.maceZoom ? window.maceZoom.of(pop) : 1, below = innerHeight - r.bottom - 12 * z, above = r.top - 12 * z;
  pop.style.maxHeight = `${Math.max(120, Math.floor(Math.max(below, above) / z))}px`;
  place(pop, r, "bottom", 4);
}

async function openFeatures(btn, code, h) {
  closeFeatures(false);
  const id = `code-feat-${++featSeq}`, pop = document.createElement("div");
  pop.className = "code-feat";
  pop.setAttribute("role", "dialog");
  pop.setAttribute("aria-labelledby", `${id}-t`);
  pop.tabIndex = -1;
  const title = (r) => `What this build runs: ${r ? `${r.label}${r.installed ? ` ${r.installed}` : ""}` : ""}`;
  pop.innerHTML = `<div class="code-feat-head"><h3 class="code-feat-title" id="${id}-t">${escHtml(title(null))}</h3>`
    + `<button type="button" class="icon-btn sm code-feat-x" aria-label="Close">${iconHtml("x")}</button></div>`
    + `<div class="code-feat-body"><p class="code-feat-note">Loading…</p></div>`;
  overlayHost().appendChild(pop);       // above every panel, or inside the open modal dialog (the workflow builder)
  featOpen = { pop, btn, code, row: hostId(btn) };
  btn.setAttribute("aria-expanded", "true");
  pop.querySelector(".code-feat-x").addEventListener("click", () => closeFeatures(true));
  pop.addEventListener("focusout", (e) => {
    if (featOpen && featOpen.pop === pop && e.relatedTarget && !pop.contains(e.relatedTarget) && e.relatedTarget !== featOpen.btn) closeFeatures(false);
  });
  placeFeatures();
  pop.focus({ preventScroll: true });
  const api = h.api || (globalThis.MACE && globalThis.MACE.api);
  let r = null, error = "";
  try {
    r = await api(`setup/code/features?code=${encodeURIComponent(code)}${h.path ? `&path=${encodeURIComponent(h.path)}` : ""}`);
  } catch (e) { error = e.message || String(e); }
  if (!featOpen || featOpen.pop !== pop) return;
  const body = pop.querySelector(".code-feat-body");
  if (error) body.innerHTML = `<p class="code-feat-note bad" role="alert">${escHtml(error)}</p>`;
  else {
    pop.querySelector(".code-feat-title").textContent = title(r);
    const groups = [...new Set(r.rows.map((x) => x.group))];
    body.innerHTML = (r.note ? `<p class="code-feat-note">${escHtml(r.note)}</p>` : "")
      + groups.map((g) => featTable(g, r.rows.filter((x) => x.group === g))).join("");
  }
  placeFeatures();
}

function closeFeatures(refocus) {
  if (!featOpen) return;
  const { pop, btn, row, code } = featOpen;
  featOpen = null;
  pop.remove();
  const to = btn.isConnected ? btn : (row && document.querySelector(`#${CSS.escape(row)} .code-feat-btn`));
  if (to) to.setAttribute("aria-expanded", "false");
  // the focus goes back to the button: this one, or the one its row is drawing now (codeRowExtra)
  featFocus = refocus ? { btn: to || btn, row, code } : null;
  if (refocus && to) to.focus();
}
// the focus put anywhere but a feature button, or a press anywhere else: no row's redraw takes it back
document.addEventListener("focusin", (e) => { if (featFocus && !(e.target.classList && e.target.classList.contains("code-feat-btn"))) featFocus = null; }, true);
document.addEventListener("pointerdown", (e) => { if (featFocus && !(e.target.closest && e.target.closest(".code-feat-btn"))) featFocus = null; }, true);
// Escape closes it and gives the focus back to its button, before a modal dialog's own Escape (the workflow builder)
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && featOpen) { e.preventDefault(); e.stopPropagation(); closeFeatures(true); }
}, true);
document.addEventListener("pointerdown", (e) => {
  if (featOpen && !featOpen.pop.contains(e.target) && !featOpen.btn.contains(e.target)) closeFeatures(false);
}, true);
document.addEventListener("mace-doc-switch", () => closeFeatures(false));
window.addEventListener("resize", placeFeatures);
