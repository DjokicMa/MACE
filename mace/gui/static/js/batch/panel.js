/* Batch Setup (PLAN_submit T11): a document tab "Batch: <folder>" in four
 * steps. 1 Pick files: CIFs, completed runs that need a follow-up (with why
 * a file is not offered), or failed runs. 2 Settings for all files: the
 * Setup form of one representative file; only the fields you change are
 * applied, to each file on its own (each follow-up keeps its parent's
 * settings otherwise). 3 Preview: each file's deck, its changes against its
 * default, an override for one file, and the diff. 4 Write the batch folder
 * (options, decks, commands.sh, batch.json) and Submit… its decks.
 * Another code (the Quantum ESPRESSO or LAMMPS pane's Batch Prepare + Submit…, round 70 Q7 a): the same four steps on
 * CIFs only (the follow-up and failed lists stay CRYSTAL's, grayed with the reason), the code pane's form of the
 * representative CIF (setup/form, drawn by schema_form.js), each file's input through mace convert --code --preview,
 * and the folder with options/template.json, inputs/, the inputs, commands.sh and batch.json. */

import * as CF from "../setup/charge.js";
import * as SM from "../setup/model.js";
import * as settings from "../settings.js";

const FOLLOWUPS = ["SP", "OPT", "FREQ", "BAND", "DOSS", "TRANSPORT", "CHARGE", "POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP"];
const STEPS = [["pick", "1 · Pick files"], ["settings", "2 · Settings for all files"], ["preview", "3 · Preview"], ["write", "4 · Write"]];
const NAME_RE = /^[A-Za-z0-9._+-]{1,80}$/;
// CRYSTAL's form as Setup's pane draws it (UXR2-SF2's render options: tiers, numbered lists, units after the field,
// every row's default line, the Basic/Advanced choice CRYSTAL's sections share with the pane)
// the sections' headings one level under Batch Setup's h2 (and the Override dialog's title)
const CRY_OPTS = { tiers: true, numbers: true, unitsAfter: true, defaultLine: "all", tierKey: "crystal", magneticBatch: true, heading: 3 };
// the Magnetic order rows (batch/scan's magnetic_fields): one rule for every structure, the batch's own answers
const MAG = "magnetic.";
const magneticOf = (answers) => Object.fromEntries(Object.entries(answers || {}).filter(([k]) => k.startsWith(MAG)));
const plainOf = (answers) => Object.fromEntries(Object.entries(answers || {}).filter(([k]) => !k.startsWith(MAG)));
/** A file or deck name that breaks only after "/" and "_" (never inside a word), so its column keeps its width. */
const brk = (esc, t) => esc(t).replace(/([/_])/g, "$1<wbr>");
/** The width (in characters) that puts each of ``names`` on at most two lines when it breaks only after "/" and "_":
 * for each name the best break leaves its longer half, the widest name's is the column's. */
/** A line of small type that never widens its column's minimum (a grid track of minmax(0, 1fr): its minimum width is
 * 0, its wanted width the whole text), cut with an ellipsis when the column is narrower; the whole text stays in the
 * line (screen readers read it) and in its title (the mouse shows it). */
const oneLine = (esc, text, part) => `<div style="display:grid;grid-template-columns:minmax(0,1fr)"><div class="note" data-part="${part}" title="${esc(text)}" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(text)}</div></div>`;
function twoLineWidth(names) {
  let w = 0;
  for (const n of names) {
    let best = n.length;
    for (let k = 1; k < n.length; k++) if ("/_".includes(n[k - 1])) best = Math.min(best, Math.max(k, n.length - k));
    w = Math.max(w, best);
  }
  return w + 1;
}
const CHARGE_KEY = "charge.";
// the rows whose choices the batch's answers can gray (batch.py GRAYABLE: the plan refuses the same three)
const GRAYABLE = ["method", "dispersion_form", "gcp"];
/** The job ids the Submit dialog got, shortened as a range when they follow on ("5000-5002", "123_0-2"). */
function jobIdsText(ids) {
  const m = ids.map((x) => /^(\d+_)?(\d+)$/.exec(String(x)));
  if (ids.length > 1 && m.every((x, i) => x && x[1] === m[0][1] && Number(x[2]) === Number(m[0][2]) + i)) return `${ids[0]}-${m[m.length - 1][2]}`;
  return ids.slice(0, 6).join(", ") + (ids.length > 6 ? ", …" : "");
}

let socSchema = null;                 // Setup's schema.soc (the CLI's SOC tables), asked for once
let SF = null;                        // schema_form.js: the Settings form (every code's), loaded on first use
/** The page's Settings › Calculation defaults method of each code, sent with another code's requests as the code
 * pane sends it (setup/code_switch.js codeDefaults; loaded with that code's form). */
const codeDefaults = async () => (await import("../setup/code_switch.js")).codeDefaults({ setting: settings.get });

export function createBatch(host, h) {
  const { esc, icon, api, toast } = h;
  let doc = null;
  // Setup's schema: the charged-system switches a batch takes (setup/charge.js)
  let setupSchema = null;
  const loadSchema = () => setupSchema ? Promise.resolve(setupSchema)
    : api("setup/schema").then((r) => { setupSchema = r; return r; }).catch(() => { setupSchema = {}; return setupSchema; });
  /** convert and opt2d12 batches take the charged-system switches; a properties batch (opt2d3) none */
  const chargeable = (s) => !!setupSchema && (s.filter === "cif" || s.filter === "d12"
    || (s.filter === "followup" && ((setupSchema.calc_types || {}).opt2d12 || []).includes(s.followup)));

  const S = () => doc.batch;
  function init(d) {
    const pre = d.batchPreset;
    if (pre) { d.batchPreset = null; d.batch = null; }          // from Calculation Setup: start over with its choices
    if (!d.batch) {
      d.batch = { step: "pick", filter: "cif", followup: "SP", recursive: false, rows: null, selected: new Set(), scanning: false,
        calc: "OPT", form: null, formFor: null, result: null, answers: {}, patches: {}, soc: null, overrides: {}, overridePatches: {}, plan: null, planning: false, name: "",
        nameEdited: false, overwrite: false, written: null, writing: false, error: "", code: null };
      if (pre) {
        const b = d.batch;
        b.filter = pre.filter || "cif";
        if (b.filter === "followup") b.followup = pre.calc || "SP"; else b.calc = pre.calc || b.calc;
        b.rep = pre.rep || null; b.answers = { ...(pre.answers || {}) }; b.flags = { ...(pre.flags || {}) }; b.patches = { ...(pre.patches || {}) }; b.scannedOnce = true;
        if (pre.code) {             // another code's pane: its calculation, method, ensemble and the values you set
          b.code = pre.code; b.filter = "cif"; b.calcs = [b.calc];
          b.codeSel = { method: pre.method || null, ensemble: pre.ensemble || null, dimensionality: pre.dimensionality ?? null };
          b.values = { ...(pre.values || {}) };
        }
      }
    }
    retitle(d);
    return d.batch;
  }
  /** The tab and the heading name another code's batch ("Batch: cifs · Quantum ESPRESSO"); the shell draws its tabs,
   * Open Editors and the window title from the document's title, and redraws them when it is set (h.retitle). */
  function retitle(d) {
    const b = d.batch, t = `Batch: ${d.folder || "this folder"}${b && b.code && b.product ? ` · ${b.product}` : ""}`;
    // the batch's code on the document (U-054): another code's id, null for the default code's batch; the
    // Inspector's and the Atoms tab's titles can follow it
    d.code = (b && b.code) || null;
    if (d.title === t) return;
    d.title = t;
    h.retitle();
  }
  const calcOf = (s) => (s.filter === "cif" || s.filter === "d12" ? s.calc : s.followup);
  const eligible = (s) => (s.rows || []).filter((r) => r.eligible);

  async function scan() {
    const s = S();
    s.scanning = true; s.error = ""; render();
    try {
      const r = await h.apiTask("batch/scan", { folder: doc.folder, filter: s.filter, followup_type: s.followup,
        recursive: s.recursive, doc: `batch-${doc.id}`, code: s.code || undefined });
      if (r.product) { s.product = r.product; s.cifsOnly = r.why_cifs_only || ""; retitle(doc); }
      s.magFields = r.magnetic_fields || null;
      // a folder of outputs with no CIF: the first scan moves on to the follow-ups
      if (!s.scannedOnce && s.filter === "cif" && !r.rows.length && !s.code) {
        s.scannedOnce = true; s.filter = "followup"; s.scanning = false;
        return scan();
      }
      s.scannedOnce = true;
      s.rows = r.rows;
      s.selected = new Set(eligible(s).map((x) => x.rel));
      if (s.rep && !s.selected.has(s.rep)) s.rep = null;
      s.plan = null; s.written = null;
    } catch (e) { s.error = e.message; s.rows = []; }
    s.scanning = false; render();
  }
  function representative(s) { return s.rep && s.selected.has(s.rep) ? s.rep : [...s.selected][0]; }
  async function loadForm() {
    const s = S();
    const rep = representative(s);
    if (!rep) return;
    if (s.code) return loadCodeForm(s, rep);
    if (s.formFor === `${rep}|${calcOf(s)}`) return;
    s.form = null; s.result = null; s.error = ""; render();
    try {
      const r = await h.apiTask("setup/defaults", { source: { path: rep }, calc_type: calcOf(s), doc: `batch-form-${doc.id}` });
      s.form = (r.form || []).filter((f) => f.how !== "readonly");
      s.result = r;                       // its mace.optionform/1 document (r.optionform) is what step 2 draws
      s.soc = r.soc || null;
      s.formFor = `${rep}|${calcOf(s)}`;
      if (!socSchema) socSchema = ((await loadSchema()) || {}).soc || {};
      if (!SF) SF = await import("../setup/schema_form.js");
      if (r.refused || r.save_blocked) s.error = r.save_blocked || "The CLI refused this file";
    } catch (e) { s.error = e.message; s.form = []; s.result = null; }
    render();
    if (s.result && (Object.keys(s.answers).length || Object.keys(s.patches).length)) refreshGrays(s);
  }
  /** Another code's Settings: its pane's form for the representative CIF (setup/form with the values set so far), the
   * calculation list of its Pick step from the form's axes, and the first offered ensemble when none is picked. */
  async function loadCodeForm(s, rep) {
    const key = `${rep}|${s.calc}`;
    if (s.formFor !== key) s.form = null;
    const mine = (s.asked = (s.asked || 0) + 1);
    s.error = ""; render();
    try {
      const sel = { code: s.code, calc_type: s.calc, method: s.codeSel.method, ensemble: s.codeSel.ensemble, dimensionality: s.codeSel.dimensionality };
      const r = await api("setup/form", { body: { selection: sel, values: s.values, host: "setup", path: rep, ...(await codeDefaults()) } });
      if (s.asked !== mine || S() !== s) return;
      const axes = (r.subject || {}).axes || {};
      s.calcs = (axes.calc_type || []).filter((x) => x.offered).map((x) => x.value);
      const ens = (axes.ensemble || []).find((x) => x.offered);
      if (!s.codeSel.ensemble && ens) { s.codeSel.ensemble = ens.value; return loadCodeForm(s, rep); }
      s.form = r; s.formFor = key;
      if (!SF) SF = await import("../setup/schema_form.js");
      if ((r.refusals || []).length) s.error = r.refusals[0].reason;
    } catch (e) { if (s.asked === mine) { s.error = e.message; s.form = null; } }
    render();
  }
  /** The code form into its box after each draw (schema_form.js draws into an element): the method mace convert
   * writes without a method flag stands in the force-field row until one is picked, as in the code pane. */
  function drawCodeForm(s) {
    const box = host.querySelector('[data-part="code-form"]');
    if (!box || !SF || !s.form) return;
    const f = { ...s.form, selection: { ...(s.form.selection || {}) } };
    const dm = (s.form.subject || {}).default_method;
    if (dm && f.selection["axis:method"] == null) f.selection["axis:method"] = dm;
    SF.render(box, f, s.values, (values) => { s.values = values; s.plan = null; loadForm(); }, {
      magneticBatch: true, heading: 3,
      onAxis: (axis, v) => { if (axis === "method" || axis === "ensemble") { s.codeSel[axis] = v === "" ? null : v; s.plan = null; loadForm(); } },
    });
  }
  async function plan() {
    const s = S();
    s.planning = true; s.error = ""; render();
    if (s.code) return planCode(s);
    try {
      const r = await h.apiTask("batch/plan", { folder: doc.folder, files: [...s.selected], calc: calcOf(s),
        template_answers: s.answers, template_patches: s.patches, overrides: s.overrides, override_patches: s.overridePatches || {},
        representative: representative(s), batch_id: s.plan ? s.plan.batch_id : undefined,
        flags: chargeable(s) && s.flags && Object.keys(s.flags).length ? s.flags : undefined });
      s.plan = r; s.written = null;
      // the folder's name follows the calculation until you edit it (U-052)
      if (!s.nameEdited) s.name = defaultName(s);
    } catch (e) { s.error = e.message; }
    s.planning = false; render();
  }
  // today's date where the student is (toISOString is UTC: tomorrow's date in an evening in the Americas)
  function defaultName(s) {
    const t = new Date(), p2 = (n) => String(n).padStart(2, "0");
    return `batch_${s.code ? `${s.code}_` : ""}${calcOf(s).replace("+", "_")}_${t.getFullYear()}-${p2(t.getMonth() + 1)}-${p2(t.getDate())}`;
  }
  /** Another code: each file's input through mace convert --code <code> --preview with the form's options file. */
  async function planCode(s) {
    try {
      const r = await h.apiTask("batch/plan", { folder: doc.folder, files: [...s.selected], calc: s.calc, code: s.code,
        selection: s.codeSel, values: s.values, representative: representative(s), batch_id: s.plan ? s.plan.batch_id : undefined,
        ...(await codeDefaults()) });
      s.plan = r; s.written = null;
      if (!s.nameEdited) s.name = defaultName(s);
    } catch (e) { s.error = e.message; }
    s.planning = false; render();
  }
  async function write() {
    const s = S();
    if (!NAME_RE.test(s.name) || s.name.startsWith(".")) { s.error = "The batch folder name: 1 to 80 letters, digits, . _ + - (not starting with a dot)"; render(); return; }
    s.writing = true; s.error = ""; render();
    try {
      s.written = await h.apiTask("batch/write", { batch_id: s.plan.batch_id, name: s.name, overwrite: s.overwrite });
      if (s.written.code) s.error = `A command exited with ${s.written.code}; see its log`;
      h.refreshFiles();
      toast(`Wrote ${s.written.written.length} file(s) in ${s.written.folder_rel}`, "success");
    } catch (e) { s.error = e.message; }
    s.writing = false; render();
  }

  /* ---------------------------------------------------------------- CRYSTAL's form (UXR2-SF3a row 1, PX-F2)
   * Step 2 and the Override dialog draw the representative file's mace.optionform/1 document (setup/defaults'
   * result.optionform, the one Setup's pane draws) with schema_form.js; a change goes back into the batch's template
   * answers, patches and charged-system switches through model.js applyValues, so the plan body is what the rows
   * made. The batch's own parts of the document: no Calculation row (step 1 picks it), the charged-system switches
   * a batch takes (Setup's schema, "batch"), STUTSC's entry for every selected file (batch/stutsc, server side).
   * MAG-j and other hosts add fields through `batchDoc` (the document) and `decorate` (lines under a row). */
  function batchDoc(s, { charged = chargeable(s), stutsc } = {}) {
    const r = s.result, d = r && r.optionform;
    if (!d || !Array.isArray(d.fields)) return null;
    if (stutsc === undefined) stutsc = d.fields.some((f) => f.key === "soc_ecp") ? stutscInfo(s) : null;
    const ro = new Set((r.form || []).filter((f) => f.how === "readonly").map((f) => f.id));
    const takes = new Set(((setupSchema || {}).charge_flags || []).filter((c) => c.batch).map((c) => c.id));
    const mine = (f) => f.key !== "calc_type" && !ro.has(f.key)
      && (f.section !== "charged" || (charged && (!f.key.startsWith(CHARGE_KEY) || takes.has(f.key.slice(CHARGE_KEY.length)))));
    const fields = d.fields.filter(mine).map((f) => (f.key === "soc_ecp" && stutsc && stutsc.choice
      ? { ...f, note: stutsc.note || f.note, choices: (f.choices || []).map((c) => (c.value === "stutsc" ? { ...c, ...stutsc.choice } : c)) } : f));
    if (s.magFields && s.filter === "cif" && !s.code) {
      // the Magnetic order rows directly after Spin polarized, as Setup's pane places them
      const at = fields.findIndex((f) => f.key === "spin");
      fields.splice(at >= 0 ? at + 1 : fields.filter((f) => f.section === "method").length, 0, ...s.magFields);
    }
    const used = new Set(fields.map((f) => f.section));
    const sections = (d.sections || []).filter((x) => used.has(x.id) || (x.note && x.id !== "charged"));
    return { ...d, host: "batch", fields, sections };
  }
  /** The batch's lines under the drawn rows: a row's note (STUTSC's files, a basis set's hint), and SMEAR's "Use
   * <the CLI's metal smearing>" while another value is set. */
  function decorate(box, d, vals, use = true) {
    const at = (key) => box.querySelector(`.sf-field[data-key="${CSS.escape(key)}"]`);
    for (const f of d.fields) {
      const x = f.note && at(f.key);
      if (x) x.insertAdjacentHTML("beforeend", `<p class="sf-meta sf-fnote">${String(f.note).split("\n").map(esc).join("<br>")}</p>`);
    }
    const sm = at("smear"), sug = (socSchema || {}).metal_smear;
    if (use && sm && !sm.hidden && sug !== undefined && String(vals.smear ?? "") !== String(sug)) {
      sm.insertAdjacentHTML("beforeend", `<button type="button" class="tb-btn-text sm" data-soc-use="smear">Use ${esc(sug)}</button>`);
    }
  }
  const valuesOf = (st, r) => ({ ...SM.valuesOf(r, plainOf(st.answers), st.patches, st.flags, !!st.chargeOn), ...magneticOf(st.answers) });
  /** The keys a change in the form moves against the values the form was drawn with (`drawn`), written back as
   * Setup's pane writes them; a value the state took since the draw (a button, a preset) is kept. */
  function applyForm(st, r, next, drawn) {
    const was = drawn || valuesOf(st, r);
    const grayed = new Set(((r.optionform || {}).fields || []).filter((f) => typeof f.grayed === "string").map((f) => f.key));
    const keys = [...new Set([...Object.keys(was), ...Object.keys(next)])]
      .filter((k) => !grayed.has(k) && JSON.stringify(was[k]) !== JSON.stringify(next[k]));
    if (!keys.length) return false;
    // the Magnetic order rows are the batch's answers as the form holds them (an unset row or a No: no answer)
    for (const k of keys.filter((x) => x.startsWith(MAG))) {
      const v = next[k];
      if (v === undefined || v === null || v === "" || v === false || (typeof v === "object" && !Object.keys(v).length)) delete st.answers[k];
      else st.answers[k] = v;
    }
    const rest = keys.filter((x) => !x.startsWith(MAG));
    if (rest.length) SM.applyValues(st, r, Object.fromEntries(rest.map((k) => [k, next[k]])), CF.withValue);
    return true;
  }
  function drawCryForm(s) {
    const box = host.querySelector('[data-part="cry-form"]'), d = SF && batchDoc(s);
    if (!box || !d) return;
    const vals = valuesOf(s, s.result);
    SF.render(box, d, vals, (next) => { if (applyForm(s, s.result, next, vals)) { s.plan = null; render(); refreshGrays(s); } }, CRY_OPTS);
    decorate(box, d, vals);
  }
  /** The choices grayed for these answers (U-051): setup/defaults grays them for the CLI's defaults (a D2 refused
   * with HSE06 stays refused after PBE0 is picked), so the run is asked again with the batch's answers, as Setup's
   * pane asks it; only the grayable rows' choices and reasons are taken from it (the values and the rows that write
   * the plan body stay setup/defaults'). A run that fails keeps the last ones (Preview says what the CLI refuses). */
  async function refreshGrays(s) {
    const rep = representative(s), key = `${rep}|${calcOf(s)}`, mine = (s.grayAsk = (s.grayAsk || 0) + 1);
    if (!s.result || s.formFor !== key) return;
    let r = null;
    try {
      r = await h.apiTask("setup/run", { source: { path: rep }, calc_type: calcOf(s), answers: plainOf(s.answers), patches: s.patches,
        flags: chargeable(s) && s.flags && Object.keys(s.flags).length ? s.flags : undefined, doc: `batch-grays-${doc.id}` });
    } catch (e) { return; }
    if (s.grayAsk !== mine || S() !== s || s.formFor !== key || !r || !r.optionform || !s.result.optionform) return;
    const now = Object.fromEntries((r.optionform.fields || []).filter((f) => GRAYABLE.includes(f.key)).map((f) => [f.key, f]));
    const same = s.result.optionform.fields.every((f) => !now[f.key]
      || JSON.stringify([f.choices, f.grayed]) === JSON.stringify([now[f.key].choices, now[f.key].grayed]));
    if (same) return;                                  // nothing to draw again (a field being typed in keeps its focus)
    s.result.optionform = { ...s.result.optionform, fields: s.result.optionform.fields.map((f) => (now[f.key]
      ? { ...f, choices: now[f.key].choices, grayed: now[f.key].grayed } : f)) };
    if (s.step === "settings" && doc && S() === s) render();
  }
  /** A value as the summary says it: a choice's words, Yes or No, a number with its unit. */
  function said(f, v) {
    if (v && typeof v === "object" && "value" in v) return `${v.value}${v.unit ? ` ${v.unit}` : ""}`;
    if (typeof v === "boolean") return v ? "Yes" : "No";
    if (v && typeof v === "object" && !Array.isArray(v)) return Object.entries(v).map(([k, x]) => `${k}=${x}`).join(", ");
    const c = ((f && f.choices) || []).find((x) => String(x.value) === String(v));
    return c ? c.label : String(v);
  }
  /** Step 2's summary (U-053): each change by its label ("Calculation = Single Point (SP)"). */
  function changedHtml(s) {
    const d0 = (s.code ? s.form : s.result && s.result.optionform) || { fields: [] };
    const d = { ...d0, fields: [...(d0.fields || []), ...(s.code ? [] : s.magFields || [])] };
    const label = (k) => { const f = d.fields.find((x) => x.key === k); return f ? f.label || k : k; };
    const parts = [];
    if (s.code) {
      for (const [k, v] of Object.entries(s.values || {})) parts.push(`${label(k)} = ${said(d.fields.find((x) => x.key === k), v)}`);
      return parts.length ? `${parts.length} changed: ${parts.map(esc).join(", ")}` : "No setting changed: every file gets the defaults.";
    }
    const calc = d.fields.find((x) => x.key === "calc_type");
    if ((s.filter === "cif" || s.filter === "d12") && s.calc !== "OPT") parts.push(`Calculation = ${calc && calc.default ? calc.default.display || calc.default.value : s.calc}`);
    const vals = valuesOf(s, s.result);
    for (const [k, v] of Object.entries(vals)) if (k !== "charged") parts.push(`${label(k)} = ${said(d.fields.find((x) => x.key === k), v)}`);
    for (const [k, v] of Object.entries(s.patches)) if (v === null) parts.push(`${label(k)} = not set`);
    return parts.length ? `${parts.length} changed: ${parts.map(esc).join(", ")}` : "No field changed: every file gets the CLI's default (a follow-up: its parent's settings).";
  }

  // the batch's code as a text row (round 229 item 9; SF3a's row 8): fixed by the pane the batch came from, named as
  // Setup's Code menu names it (setup/codes, asked once), with the Code row's hook; none with one code, as Setup
  let codeList = null;
  function codeLine(s) {
    if (!codeList) { codeList = { codes: [] }; api("setup/codes").then((r) => { codeList = r; if (doc && S().step === "pick") render(); }, () => {}); }
    const c = codeList.codes.length > 1 ? codeList.codes.find((x) => x.name === (s.code || codeList.default)) : null;
    return c ? `<div class="bat-row" id="bs-code-row"><span class="bs-code">Code: ${esc(c.product_name || c.label || c.name)}</span><span class="code-row-extra"></span></div>` : "";
  }

  function stepPick(s) {
    // another code batches CIFs only: CRYSTAL's other kinds are not drawn (U-054), the reason stays as a note
    let html = codeLine(s) + (s.code ? "" : `<div class="bat-row" role="radiogroup" aria-label="Files">
      <label class="tog"><input type="radio" name="bat-filter" value="cif"${s.filter === "cif" ? " checked" : ""}><span>CIF files</span></label>
      <label class="tog"><input type="radio" name="bat-filter" value="followup"${s.filter === "followup" ? " checked" : ""}><span>Completed runs needing a follow-up</span></label>
      <label class="tog"><input type="radio" name="bat-filter" value="d12"${s.filter === "d12" ? " checked" : ""}><span>Decks (.d12) as parents</span></label>
      <label class="tog"><input type="radio" name="bat-filter" value="failed"${s.filter === "failed" ? " checked" : ""}><span>Failed runs</span></label></div>`);
    html += `${s.code && s.cifsOnly ? `<p class="note" id="bat-cifs-only">${esc(s.cifsOnly)}</p>` : ""}
      <div class="bat-row">${s.filter === "followup" ? `<label class="f inline">Follow-up<select class="field" data-b="followup" aria-label="Follow-up type">${FOLLOWUPS.map((x) =>
        `<option${x === s.followup ? " selected" : ""}>${x}</option>`).join("")}</select></label>` : ""}
      ${s.filter === "cif" || s.filter === "d12" ? `<label class="f inline">Calculation<select class="field" data-b="calc" aria-label="Calculation">${(s.code ? s.calcs || [s.calc] : ["OPT", "SP", "FREQ"]).map((x) =>
        `<option${x === s.calc ? " selected" : ""}>${x}</option>`).join("")}</select></label>` : ""}
      <label class="tog"><input type="checkbox" data-b="recursive"${s.recursive ? " checked" : ""}><span>Include subfolders</span></label>
      <button type="button" class="tb-btn-text" data-act="scan">${icon("refresh-cw")}<span>Scan</span></button>
      <button type="button" class="tb-btn-text" data-act="all"${s.rows && eligible(s).length ? "" : " disabled"}>Select All Eligible</button></div>`;
    if (s.scanning) html += `<p class="note">Scanning…</p>`;
    else if (s.rows && !s.rows.length) html += `<p class="note">Nothing found.</p>`;
    else if (s.rows) {
      html += `<table class="bat-table" data-part="rows"><thead><tr><th></th><th>File</th><th>${s.filter === "cif" ? "" : "Status"}</th><th>Why not</th></tr></thead><tbody>${s.rows.map((r) =>
        `<tr class="${r.eligible ? "" : "off"}"><td><input type="checkbox" data-row="${esc(r.rel)}"${s.selected.has(r.rel) ? " checked" : ""}${r.eligible ? "" : " disabled"} aria-label="Select ${esc(r.rel)}"></td>
         <td class="mono">${esc(r.rel)}</td><td>${esc(r.bucket || "")}${r.calc_type ? ` (${esc(r.calc_type)})` : ""}</td>
         <td class="why">${esc(r.why_not || "")}${r.recover ? ` <code>${esc(r.recover)}</code> <button type="button" class="tb-btn-text sm" data-copy="${esc(r.recover)}">Copy Command</button>` : ""}</td></tr>`).join("")}</tbody></table>`;
      if (s.filter === "failed") html += `<p class="note">Failed runs are listed with what can be done; for a tracked one <code>mace recover</code> shows each failed tracked calculation of its database with its fix and, once confirmed, applies the fixes and resubmits them (<code>--dry-run</code> shows the changes first; <b>Recover Failed…</b> in Jobs does the same).</p>`;
    }
    html += `<div class="bat-row"><button type="button" class="tb-btn-text primary" data-go="settings"${s.selected.size && s.filter !== "failed" ? "" : " disabled"}>Next: Settings (${s.selected.size})</button>` +
      `<button type="button" class="tb-btn-text" data-act="legend"${s.selected.size ? "" : " disabled"} title="A legend of the elements of the selected files, for figures">${icon("list")}<span>Element Legend…</span></button></div>`;
    return html;
  }
  function stepSettings(s) {
    const rep = representative(s);
    let html = `<div class="bat-row"><label class="f inline">Representative file<select class="field" data-b="rep" aria-label="Representative file">${[...s.selected].map((x) =>
      `<option value="${esc(x)}"${x === rep ? " selected" : ""}>${esc(x)}</option>`).join("")}</select></label></div>
      <p class="note">${s.code ? "Changed fields apply to every file. Each file keeps its own detected dimensionality." : "Changed fields apply to every file. Each follow-up keeps its own parent's settings otherwise."}</p>`;
    if (!s.form) html += `<p class="note">Asking the CLI for this file's settings…</p>`;
    else if (s.code) {
      html += `<div class="bat-codeform su-form" data-part="code-form"></div>
        <p class="note" data-part="changed">${changedHtml(s)}</p>`;
    } else {
      html += `<div class="bat-cryform su-form" data-part="cry-form"></div>`;
      if (chargeable(s)) {
        const sw = CF.argsText(setupSchema.charge_flags, s.flags);
        html += `<p class="note" data-part="charge">The CLI's charged-system switches, on every command of the batch${sw ? `: <code>${esc(sw)}</code>` : ""}. Each file is checked on its own; a file the CLI refuses shows why in Preview.</p>`;
      }
      html += `<p class="note" data-part="changed">${changedHtml(s)}</p>`;
    }
    html += `<div class="bat-row"><button type="button" class="tb-btn-text" data-go="pick">Back</button>
      <button type="button" class="tb-btn-text primary" data-go="preview"${s.form ? "" : " disabled"}>Next: Preview</button></div>`;
    return html;
  }
  /* STUTSC refused for an element of the selected files (the CLI's soc_ecp.py table and words, as Setup
     grays it out): asked once per selection; grayed out when every file has one, else named */
  function stutscInfo(s) {
    const key = [...s.selected].sort().join("\n");
    if (s.stutscFor === key) return s.stutsc;
    if (s.stutscAsking === key) return null;
    s.stutscAsking = key;
    h.apiTask("batch/stutsc", { files: [...s.selected], doc: `batch-stutsc-${doc.id}` }).then((r) => {
      if (s.stutscAsking !== key) return;
      s.stutsc = r; s.stutscFor = key; s.stutscAsking = null; render();
    }, () => { if (s.stutscAsking === key) s.stutscAsking = null; });
    return null;
  }
  /* Files that share a name (or a name typed here) run under a name of their own: the Preview shows "Runs as"
   * (editable; checked by the server's names rule) and "Why", only when the rule acted. A refused name is said
   * under its cell, and Write is grayed with that sentence. */
  const namedRows = (s) => !!s.plan && s.plan.files.some((f) => f.runs_as !== undefined);
  const nameRefusal = (s) => (s.plan ? s.plan.files.findIndex((f) => f.refused) : -1);
  const refusalId = (i) => `bat-ra-${doc.id}-${i}`;
  function whyText(f) {
    const same = f.identical_to ? `identical to ${f.identical_to}` : "";
    return f.why && same ? `${f.why}; ${same}` : f.why || same;
  }
  function changesText(s, f) {
    if (f.changed_lines === undefined) return "";
    const what = s.code ? "input" : "deck";
    return f.changed_lines === 0 ? `same as the default ${what}`
      : `differs from the default ${what} in ${f.changed_lines} line${f.changed_lines === 1 ? "" : "s"}`;
  }
  function runsAsCell(s, f, i) {
    if (f.status !== "ok" || f.runs_as === undefined) return "<td></td>";
    const bad = f.refused ? ` aria-invalid="true" aria-describedby="${refusalId(i)}"` : "";
    return `<td><input class="field mono" data-runs-as="${esc(f.rel)}" value="${esc(f.runs_as)}" size="${Math.max(8, String(f.runs_as).length + 1)}"
      style="min-width:0" spellcheck="false" aria-label="Runs as: ${esc(f.rel)}"${bad}>${f.refused ? `<p class="bad note" id="${refusalId(i)}">${esc(f.refused)}</p>` : ""}</td>`;
  }
  /** The attributes of a Write control while a typed name is refused: grayed, the refusal as its tooltip and its
   * accessible description. */
  function refusedAttrs(s) {
    const i = nameRefusal(s);
    return i < 0 ? "" : ` disabled title="${esc(s.plan.files[i].refused)}" aria-describedby="${refusalId(i)}"`;
  }
  async function typeName(rel, value) {
    const s = S();
    if (!s.plan) return;
    try {
      const r = await h.apiTask("batch/plan", { batch_id: s.plan.batch_id, runs_as: { [rel]: value } });
      if (S() === s) s.plan = r;
    } catch (e) { s.error = e.message; }
    render();
    const el = host.querySelector(`[data-runs-as="${CSS.escape(rel)}"]`);
    if (el) el.focus();
  }
  /** A file's Magnetic, Writes and Symmetry left cells (the server's plan of the folder under the rule): a file the
   * rule writes nothing for keeps its reason in Writes; a file without the rule (an override to Not set) none. */
  function magneticCells(f) {
    const m = f.magnetic;
    if (!m) return "<td></td><td></td><td></td>";
    return `<td>${esc(m.elements)}</td><td data-mag-status="${esc(m.status)}">${esc(m.writes)}</td><td>${symLines(m.symmetry)}</td>`;
  }
  /** Symmetry left breaks only between its space groups ("P4/mmm (123)" stays whole); the text is unchanged. */
  function symLines(t) {
    return String(t || "").split(", ").map((g) => `<span style="white-space:nowrap">${esc(g)}</span>`).join(", ");
  }
  /** A file's row buttons: with the rule's columns Diff and Deck on one line and Override… under them (two lines in
   * the narrow button column at 1280x800); without them as before. */
  function rowButtons(s, f, mag) {
    const ready = f.status === "ok";
    const dd = ready ? `<button type="button" class="tb-btn-text sm" data-diff="${esc(f.rel)}">Diff</button>
            <button type="button" class="tb-btn-text sm" data-deck="${esc(f.rel)}">${s.code ? "Input" : "Deck"}</button>` : "";
    const ov = !s.code && (ready || f.override || socApplies(s)) ? `<button type="button" class="tb-btn-text sm" data-override="${esc(f.rel)}">Override…</button>` : "";
    if (!mag) return `<div class="bat-row">${dd}
            ${ov}</div>`;
    return `${dd ? `<div class="bat-row" style="flex-wrap:nowrap;white-space:nowrap">${dd}</div>` : ""}${ov ? `<div class="bat-row"${dd ? ' style="margin-top:var(--s-1)"' : ""}>${ov}</div>` : ""}`;
  }
  function stepPreview(s) {
    let html = "";
    if (s.planning) html += `<p class="note">Running the CLI for each file…</p>`;
    if (s.plan) {
      // a path or deck name breaks after "/" and "_" when more columns are shown (never inside a name), so the
      // row buttons stay in the pane and the File column keeps a readable width
      const named = namedRows(s), mag = s.plan.magnetic || null, cut = named || !!mag;
      const nm = (t) => (cut ? brk(esc, t) : esc(t));
      // with the rule the File column takes the Deck column's place: at least wide enough for each file on two lines,
      // and the table's spare width (its deck name, one line, wants its whole width); the deck name and the change
      // against the default deck are cut with an ellipsis only when the pane is narrower
      const fileW = mag ? twoLineWidth(s.plan.files.map((f) => f.rel)) : 0;
      if (mag) html += `<p class="note" data-part="magnetic-rule">${esc(mag.header)}</p>`;
      html += `<table class="bat-table" data-part="plan"><thead><tr><th>File</th>${named ? "<th>Runs as</th><th>Why</th>" : ""}${mag ? "<th>Magnetic</th><th>Writes</th><th>Symmetry left</th>" : ""}${mag ? "" : `<th>${s.code ? "Input" : "Deck"}</th>`}<th>Status</th>${mag ? "" : "<th>Changes vs default</th>"}<th></th></tr></thead><tbody>${s.plan.files.map((f, i) =>
        `<tr class="${f.status === "ok" ? "" : "off"}">${mag ? `<td class="mono" style="min-width:${fileW}ch"><span data-part="file">${nm(f.rel)}</span>${f.deck_as || f.deck_name ? oneLine(esc, f.deck_as || f.deck_name, "deck-name") : ""}</td>` : `<td class="mono">${nm(f.rel)}</td>`}${named ? `${runsAsCell(s, f, i)}<td class="why">${esc(whyText(f))}</td>` : ""}${mag ? magneticCells(f) : `<td class="mono">${nm(f.deck_as || f.deck_name || "")}</td>`}
          <td>${f.status === "ok" ? "ok" : `<span class="bad">${esc(f.message || "refused")}</span>`}${f.override ? ' <span class="chip">override</span>' : ""}${
            f.soc_warnings && f.soc_warnings.length ? `<details class="bat-socwarn"><summary>${f.soc_warnings.length} SOC warning${f.soc_warnings.length === 1 ? "" : "s"}</summary>${f.soc_warnings.map((w) => `<p class="note">${esc(w)}</p>`).join("")}</details>` : ""}${
            // with the rule's three columns the deck goes under its file and the change against the default deck
            // under the status, so the table keeps the pane's width and its rows their height at 1280x800 with the
            // Inspector open
            // (the change wraps in its narrow column: a short sentence is read whole, never cut)
            mag ? (changesText(s, f) ? `<div class="note bat-changes" data-part="changes">${esc(changesText(s, f))}</div>` : "") : ""}</td>
          ${mag ? "" : `<td>${changesText(s, f)}</td>`}
          <td>${rowButtons(s, f, mag)}</td></tr>`).join("")}</tbody></table>`;
      if (mag && mag.closing) html += `<p class="note" data-part="magnetic-closing">${esc(mag.closing)}</p>`;
      if (s.plan.refused) html += `<p class="note">${s.plan.refused} file(s) refused by the CLI are left out.</p>`;
    }
    const ready = s.plan && s.plan.files.some((f) => f.status === "ok");
    html += `<div class="bat-row"><button type="button" class="tb-btn-text" data-go="settings">Back</button>
      <button type="button" class="tb-btn-text" data-act="plan">${icon("refresh-cw")}<span>Preview Again</span></button>
      <button type="button" class="tb-btn-text primary" data-go="write"${!ready ? " disabled" : refusedAttrs(s)}>Next: Write</button></div>`;
    return html;
  }
  function stepWrite(s) {
    // the inputs the batch writes: with a magnetic order rule, each structure's orderings (the Preview's closing line)
    const n = !s.plan ? 0 : s.plan.magnetic ? s.plan.magnetic.inputs : s.plan.files.filter((f) => f.status === "ok").length;
    const bad = s.name && (!NAME_RE.test(s.name) || s.name.startsWith("."));
    let html = `<div class="bat-row"><label class="f inline">Batch folder<input class="field" data-b="name" value="${esc(s.name)}"${s.code ? ` size="${Math.max(20, s.name.length + 2)}"` : ""} spellcheck="false" aria-label="Batch folder"${bad ? ' aria-invalid="true"' : ""}></label>
      <label class="tog"><input type="checkbox" data-b="overwrite"${s.overwrite ? " checked" : ""}><span>Overwrite</span></label>
      <button type="button" class="tb-btn-text primary" data-act="write"${n && !bad && !s.writing ? refusedAttrs(s) : " disabled"}>Write ${n} Input${n === 1 ? "" : "s"}</button></div>`;
    if (nameRefusal(s) >= 0) html += `<p class="bad note" id="${refusalId(nameRefusal(s))}">${esc(s.plan.files[nameRefusal(s)].refused)}</p>`;
    if (bad) html += `<p class="bad note">1 to 80 letters, digits, . _ + - (not starting with a dot)</p>`;
    // the real folder (U-054): the served folder's batch folder by its name
    html += `<p class="note" data-part="where">In ${esc(doc.folder ? `${doc.folder}/` : "")}${esc(s.name || "the batch folder")}/: ${s.code ? "options/, inputs/" : "options/, decks/"}, commands.sh and batch.json</p>`;
    if (s.writing) html += `<p class="note">Writing…</p>`;
    if (s.written) {
      const w = s.written;
      html += `<p class="note">Wrote ${w.written.length} file(s) in <code>${esc(w.folder_rel)}</code>${w.backups.length ? ` (${w.backups.length} replaced, .bak kept)` : ""}.</p>
        <pre class="bat-cmds" data-part="commands">${esc(w.commands.join("\n"))}</pre>
        <div class="bat-row"><button type="button" class="tb-btn-text" data-copy-cmds="1">Copy</button>
        <button type="button" class="tb-btn-text" data-open="${esc(w.commands_rel)}">Open commands.sh</button>
        <button type="button" class="tb-btn-text" data-open="${esc(w.template_options_rel)}">Open template.json</button>
        <button type="button" class="tb-btn-text primary" data-act="submit">Submit…</button></div>`;
      if (w.one_file_per_parent) html += `<p class="note">${esc(w.one_file_per_parent)}.</p>`;
      // what the Submit dialog submitted (its resolved value; nothing when it closed without a submit)
      if (w.submitted) {
        const ids = w.submitted.job_ids;
        html += `<div class="bat-row" data-part="submitted" role="status"><span class="note">Submitted ${ids.length} job${ids.length === 1 ? "" : "s"}${ids.length ? ` (${esc(jobIdsText(ids))})` : ""}</span>
          <button type="button" class="tb-btn-text" data-act="jobs">Open Jobs</button></div>`;
      }
    }
    html += `<div class="bat-row"><button type="button" class="tb-btn-text" data-go="preview">Back</button></div>`;
    return html;
  }

  function render() {
    if (!doc || !host) return;
    const s = S();
    const steps = `<nav class="bat-steps" aria-label="Batch Setup steps">${STEPS.map(([k, t]) =>
      `<button type="button" data-go="${k}"${s.step === k ? ' aria-current="step"' : ""}>${t}</button>`).join("")}</nav>`;
    const body = { pick: stepPick, settings: stepSettings, preview: stepPreview, write: stepWrite }[s.step](s);
    // the Preview with the magnetic rule's columns takes the pane's whole width (its cells wrap less on a wide screen)
    const wide = s.step === "preview" && s.plan && s.plan.magnetic ? " bat-plan-wide" : "";
    host.innerHTML = `<div class="bat${wide}" data-doc="${doc.id}"><h2>Batch Setup: ${esc(doc.folder || "the served folder")}${s.code && s.product ? ` · ${esc(s.product)}` : ""}</h2>${steps}
      <section class="bat-step" aria-label="${esc(STEPS.find((x) => x[0] === s.step)[1])}">${body}</section>
      ${s.error ? `<p class="bad" role="alert">${esc(s.error)}</p>` : ""}</div>`;
    if (s.code && s.step === "settings") drawCodeForm(s);
    else if (s.step === "settings") drawCryForm(s);
    const cx = host.querySelector("#bs-code-row > .code-row-extra");
    if (cx) import("../setup/code_switch.js").then((m) => m.codeRowExtra(cx, s.code || codeList.default, { api: (u) => api(u) }), () => {});
  }
  function go(step) {
    const s = S();
    if (step === "settings" && !s.selected.size) return;
    s.step = step; s.error = "";
    render();
    if (step === "settings") loadForm();
    if (step === "preview" && !s.planning) plan();
  }
  /* Spin-orbit coupling applies to the batch's calculation (Preview offers Override… for a refused file then) */
  function socApplies(s) {
    const sc = socSchema || {};
    if (!sc.keys || s.filter === "failed") return false;
    const calc = calcOf(s), mode = s.filter === "cif" ? "cif2d12" : (FOLLOWUPS.indexOf(calc) < 3 ? "opt2d12" : "opt2d3");
    return (sc.calcs || []).includes(calc) && (sc.modes || []).includes(mode);
  }
  /** The Override dialog (U-022): the same document with this file's values over the template's; its answers go
   * into `overrides`, its spin-orbit keys into `override_patches` (only what differs from the batch's). The
   * Charged system's switches are the batch's (on every command), so the dialog leaves that section out; STUTSC's
   * entry is this file's (batch/stutsc on the file alone). */
  async function override(rel) {
    const s = S(), r = s.result;
    if (!s.form || !r || !SF) return;
    const t = { answers: { ...s.answers, ...(s.overrides[rel] || {}) }, patches: { ...s.patches, ...((s.overridePatches || {})[rel] || {}) },
      flags: { ...(s.flags || {}) }, chargeOn: false };
    let mine = null;
    if (((r.optionform || {}).fields || []).some((f) => f.key === "soc_ecp")) {
      try { mine = await h.apiTask("batch/stutsc", { files: [rel], doc: `batch-stutsc-ov-${doc.id}` }); } catch (e) { mine = null; }
    }
    const d = batchDoc(s, { charged: false, stutsc: mine });
    const body = document.createElement("div");
    body.className = "bat-ovform su-form";
    const draw = () => { const v = valuesOf(t, r); SF.render(body, d, v, (next) => { if (applyForm(t, r, next, v)) draw(); }, CRY_OPTS); decorate(body, d, v, false); };
    draw();
    const ok = await h.confirmBody({ title: `Override for ${rel.split("/").pop()}`, body, yes: "Apply Override", no: "Cancel" });
    // the closed dialog stays in the page: its form goes, so no field id of it repeats step 2's
    body.remove();
    if (!ok) return;
    // the answers that differ from the batch's (a value the CLI takes by default stays an answer here: it differs)
    const ov = {}, rows = s.form;
    for (const k of new Set([...Object.keys(s.answers), ...Object.keys(t.answers)])) {
      const a = k in t.answers ? t.answers[k] : undefined, b = k in s.answers ? s.answers[k] : undefined;
      if (JSON.stringify(a) === JSON.stringify(b)) continue;
      const row = rows.find((x) => x.id === k);
      ov[k] = a !== undefined ? a : row && row.kind === "yesno" ? [true, "y", "Yes"].includes(row.value) : row ? row.value : null;
    }
    if (Object.keys(ov).length) s.overrides[rel] = ov; else delete s.overrides[rel];
    // the spin-orbit keys against the batch's: only those whose value differs (null removes a key)
    const base = (s.soc && s.soc.base) || {}, sp = {};
    for (const k of ["soc", ...SM.SOC_SUB]) {
      const a = k in t.patches ? t.patches[k] : undefined, b = k in s.patches ? s.patches[k] : undefined;
      if (JSON.stringify(a) !== JSON.stringify(b)) sp[k] = a === undefined ? (base[k] !== undefined ? base[k] : null) : a;
    }
    s.overridePatches = s.overridePatches || {};
    if (Object.keys(sp).length) s.overridePatches[rel] = sp; else delete s.overridePatches[rel];
    plan();
  }

  host.addEventListener("click", async (e) => {
    if (!doc) return;
    const s = S();
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.go) go(b.dataset.go);
    else if (b.dataset.socUse && s.result) {
      SM.applyValues(s, s.result, { smear: (socSchema || {}).metal_smear }, CF.withValue); s.plan = null; render();
    }
    else if (b.dataset.act === "scan") scan();
    else if (b.dataset.act === "all") { s.selected = new Set(eligible(s).map((x) => x.rel)); render(); }
    else if (b.dataset.act === "legend" && h.legend) h.legend([...s.selected], `${s.selected.size} selected file${s.selected.size === 1 ? "" : "s"} in ${doc.folder || "this folder"}`);
    else if (b.dataset.act === "plan") plan();
    else if (b.dataset.act === "write") write();
    else if (b.dataset.act === "submit" && s.written) {
      const w = s.written;
      const r = await h.submit([w.decks_rel], !s.code && w.written.filter((x) => /\.(d12|d3)$/.test(x)).length >= 2);
      if (r && r.job_ids && s.written === w) { w.submitted = r; render(); }
    }
    else if (b.dataset.act === "jobs") h.showJobs();
    else if (b.dataset.diff) {
      try { const r = await api(`batch/diff?batch_id=${encodeURIComponent(s.plan.batch_id)}&rel=${encodeURIComponent(b.dataset.diff)}&against=default`); h.showText(`Diff: ${b.dataset.diff.split("/").pop()}`, r.diff); }
      catch (err) { toast(err.message, "error"); }
    } else if (b.dataset.deck) {
      try { const r = await api(`batch/deck?batch_id=${encodeURIComponent(s.plan.batch_id)}&rel=${encodeURIComponent(b.dataset.deck)}`); h.showText(r.deck_name || "deck", r.deck || ""); }
      catch (err) { toast(err.message, "error"); }
    } else if (b.dataset.override) override(b.dataset.override);
    else if (b.dataset.open) h.openText(b.dataset.open);
    else if (b.dataset.copy) h.copyText(b.dataset.copy, "Command copied");
    else if (b.dataset.copyCmds && s.written) h.copyText(s.written.commands.join("\n"), "Commands copied");
  });
  host.addEventListener("change", (e) => {
    if (!doc) return;
    const s = S(), t = e.target;
    if (t.name === "bat-filter") { s.filter = t.value; s.rows = null; s.selected.clear(); render(); scan(); return; }
    if (t.dataset.row) { if (t.checked) s.selected.add(t.dataset.row); else s.selected.delete(t.dataset.row); s.plan = null; render(); return; }
    if (t.dataset.runsAs !== undefined) { typeName(t.dataset.runsAs, t.value.trim()); return; }
    const k = t.dataset.b;
    if (!k) return;
    if (k === "followup" || k === "calc") { s[k] = t.value; s.formFor = null; s.answers = {}; s.patches = {}; s.overrides = {}; s.overridePatches = {}; s.plan = null; s.chargeOn = false; if (s.code) { s.values = {}; s.codeSel.ensemble = null; } if (k === "followup") scan(); else render(); return; }
    if (k === "recursive") { s.recursive = t.checked; scan(); return; }
    if (k === "rep") { s.rep = t.value; s.formFor = null; s.answers = {}; s.patches = {}; loadForm(); return; }
    if (k === "overwrite") { s.overwrite = t.checked; return; }
  });
  host.addEventListener("input", (e) => {
    if (!doc) return;
    const t = e.target;
    if (t.dataset.b === "name") {
      S().name = t.value.trim();
      S().nameEdited = true;               // the name no longer follows the calculation (U-052)
      const bad = S().name && (!NAME_RE.test(S().name) || S().name.startsWith("."));
      t.setAttribute("aria-invalid", bad ? "true" : "false");
      const w = host.querySelector('[data-act="write"]');
      if (w) w.disabled = !!bad || !S().name || nameRefusal(S()) >= 0;
    }
  });
  return {
    show(d) { doc = d; init(d); render(); if (d.batch.rows === null && !d.batch.scanning) scan(); if (!setupSchema) loadSchema().then(() => { if (doc === d) render(); }); },
    state: () => doc && doc.batch,
  };
}
