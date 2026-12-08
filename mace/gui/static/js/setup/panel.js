/* Calculation Setup (spec §1.2, plan B1-B4): a panel docked in the inspector,
 * bound to the active document, in three steps (structure, settings, save
 * for the CLI) with a sticky footer; the previewed deck opens as a Deck
 * document beside it. Every field is one of the CLI's own questions: an edit
 * is the answer, the server runs the CLI with it, and the form, the JSON and
 * the deck come back from there. Loaded on the first Calculation Setup. */
import * as M from "./model.js";
import { loadCss } from "../lazy/lazy_util.js";
import * as profile from "../profile.js";
import * as KE from "../kpath_editor.js";
import * as K from "../kpath.js";
import { createBZ } from "../bz_view.js";
import * as CF from "./charge.js";
import * as MOD from "./modules.js";
import * as TIER from "./section_tier.js";
import * as SFORM from "./schema_form.js";

const css = loadCss(import.meta.url, "../../css/setup.css");
let S = null, U = null;               // the shell API and its UI helpers (esc, icon, toast, dialog)
let root = null, subject = null, schema = null, lastRender = "";
const states = new Map();             // doc id -> setup state
const timers = new Map();
let running = null;                   // {docId, task} of the run in flight
const AUTO_MS = 600;
// CRYSTAL's Advanced rows (rounds 69 Q1 and 70; FIX-W20 T1): a setting the CLI asks in its main flow stays Basic
// (SCF max cycles, Fermi smearing and its width by round 69 Q1; the DFT grid, NUMDERIV, the BAND and DOSS rows); a
// setting it asks only past its advanced gate or after a Custom choice is Advanced: FMIXING, PPAN and the SCF
// records (mace convert's "use these default advanced settings?", opt2d12's "modify settings"), Symmetry handling
// (round 70 Q2; the symmetry gate), TRANSPORT's own spacing and NEWK IS and ORBITALS' custom IS. Layout only: the
// CLI and the deck are untouched. Charged system and Spin-orbit coupling (no CLI question) have their own lists.
const CRYSTAL_ADVANCED = new Set(["fmixing", "ppan", "scf_method", "levshift", "levshift_values", "spinlock",
  "symmetry", "transport_k_spacing", "transport_is", "orbitals_is", "guessp_restart", "dispersion_form", "gcp", "fixed_atoms",
  // the rows for the CLI's own questions past a gate or a non-default answer (CRY-SET1a; setup.py CLI_ROWS, tier "adv")
  "scf_direct", "histdiis", "histdiis_size", "memory_sizes", "biposize", "exchsize", "maxtradius_set", "maxtradius",
  "atom_writing", "validate_symmetry", "trigonal_axes", "nonstandard_setting", "cif_setting", "origin_choice", "rejoin_margin",
  "low_dim_symmetry", "point_group", "rod_group", "freq_rod_group", "freq_modes",
  "ir_spectrum",
  "raman_spectrum", "spectral_range", "freq_min", "freq_max", "spectrum_step", "broadening", "fwhm", "ramanexp",
  "laser_wavelength", "raman_temperature", "temperature_range", "temperature_points", "temperature_min",
  "temperature_max", "supercell_custom", "supercell_n1", "supercell_n2", "supercell_n3", "supercell_method",
  "expansion_x", "expansion_y", "expansion_z", "interphess", "interphess_l1", "interphess_l2", "interphess_l3",
  "interphess_print", "polar", "phonon_bands", "phonon_points", "phonon_path_method", "phonon_band_path",
  "phonon_path_format", "phonon_crystal_system", "phonon_path_template", "phonon_mixed_segments", "phonon_k_density",
  "phonon_shrink", "phonon_segment_points", "phonon_dos", "phonon_dos_type", "phonon_dos_max", "phonon_dos_bins",
  "phonon_dos_projected", "ins", "ins_max", "ins_bins", "spectrum_bins", "ins_weighting", "ins_type", "raman",
  "relocal", "cphf_maxcycle", "cphf_tolerance", "thermo", "atom_projected_modes", "zero_point_energy",
  "mode_tracking", "freq_restart", "checkpoint_interval", "parallel_displacements", "eckart", "anharmonic",
  "anharm_symmetry", "anharm_grid", "isotopes", "freq_print", "mode_following", "freq_symmetry", "transport_t_min",
  "transport_t_max", "transport_t_step", "transport_mu_options", "transport_mu_lo", "transport_mu_hi",
  "transport_mu_step", "transport_e_min", "transport_e_max", "transport_e_step", "transport_tau",
  "transport_smearing", "transport_smear_width", "transport_smear_type", "nonperiodic_range", "nonperiodic_scale",
  "bipolar_tolerance", "potential_mode", "derivative_order", "charge_density",
  // COOP's range, points and NPOL (its quantity and interactions are Basic)
  "coop_range", "coop_first_band", "coop_last_band", "coop_window_lo", "coop_window_hi", "coop_points", "coop_npol",
  // XFAC's cell, B, density and XRDSPEC (its reflections and wavelength are Basic)
  "xfac_cell", "xfac_b", "xfac_density", "xfac_xrdspec",
  // SPOLBP's NEWK mesh (its reference is Basic)
  "spolbp_mesh", "spolbp_newk"]);
const TIER_CODE = "crystal";
// the codes Setup can show (setup/codes, asked once per document path): the default alone unless the development fakes
// are registered, and then nothing here changes; every code's form is drawn by schema_form.js (CRYSTAL's too, UXR2-SF2)
let codes = null, codesAsked = false, codesFor = "", SF = SFORM, CS = null;

export async function init(shell, ui) {
  S = shell; U = ui;
  await css;
  if (!schema) {
    try { schema = await S.setupSchema(); } catch (e) { schema = { calc_types: {}, functional_categories: [], basis_coverage: {} }; }
  }
  return api;
}

const esc = (s) => U.esc(s);
const icon = (n, c) => U.icon(n, c);
const draftKey = (d) => `mace.gui.setup.${S.dirHash()}.${d.path && !d.untitled ? d.path : "doc" + d.id}`;
const follow = (st) => st && (st.mode === "opt2d12" || st.mode === "opt2d3");
/** convert and opt2d12 take the charged-system switches; opt2d3 takes none */
const chargeable = (st) => !!st && (schema.charge_modes || []).includes(st.mode);
const chargeFlags = (st) => (chargeable(st) && st.flags && Object.keys(st.flags).length ? { ...st.flags } : null);

/* ---------------------------------------------------------------- the subject document */
/** The document Setup is about: the active one, or the one a Deck document was previewed from. */
function subjectDoc() {
  const a = S.activeDoc();
  if (a && a.setupFor) return S.docById(a.setupFor) || null;
  return a;
}

function info(d) {
  return { dirty: S.isDirty(d), frame: S.frameInfo(d) };
}

function stateFor(d) {
  if (!d) return null;
  let st = states.get(d.id);
  if (st) return st;
  const mo = M.modeOf(d, info(d));
  if (!mo.mode) return null;
  try { st = M.fromDraft(JSON.parse(localStorage.getItem(draftKey(d)) || "null")); } catch (e) { st = null; }
  const ct = schema.calc_types || {};
  if (!st || (mo.mode === "cif2d12" && st.mode !== "cif2d12") || (mo.mode === "follow" && st.mode === "cif2d12")
      || (mo.deck && st.mode === "opt2d3") || (MOD.isModule(st.calc) && (mo.mode !== "follow" || mo.deck))) {
    const mode = mo.mode === "follow" ? "opt2d12" : "cif2d12";
    st = M.newState(mode, (schema.default_calc || {})[mode] || (ct[mode] || ["OPT"])[0]);
  }
  st.code = codeDraft(d);             // another code than the default: {name, calc_type, method, ensemble, values}
  // another code's finished run: its own code's follow-up pane (mace convert --code <code> <run>)
  if (mo.mode === "code-follow" && !st.code) st.code = { name: mo.code, calc_type: null, method: null, ensemble: null, values: {}, form: null, error: null };
  states.set(d.id, st);
  return st;
}

function persist(d, st) {
  try { localStorage.setItem(draftKey(d), JSON.stringify(M.toDraft(st))); } catch (e) { /* full or private */ }
  S.historyChanged();
}

/** The geometry the CLI reads must be the one on screen (plan B4): an edited
 * .out or a run's earlier frame asks which one the deck uses. */
function guardFor(d, st) {
  if (!follow(st)) return null;
  const fi = S.frameInfo(d);
  const dirty = S.isDirty(d);
  if (!dirty && !(fi && fi.frame < fi.n - 1)) return null;
  if (st.guard === "parent" && st.guardFor === guardSig(d)) return null;
  const name = (d.path || d.title).split("/").pop();
  return { dirty, text: dirty ? `${st.mode} uses the final geometry in ${name}, not your edits`
    : `${st.mode} uses the final geometry in ${name}, not frame ${fi.frame + 1} of ${fi.n}` };
}
const guardSig = (d) => { const fi = S.frameInfo(d); return `${S.isDirty(d) ? S.editRev(d) : "clean"}:${fi ? fi.frame : -1}`; };

async function sourceFor(d, st) {
  const mo = M.modeOf(d, info(d));
  if (mo.mode === "follow" || (mo.source === "path" && d.path)) return { source: { path: d.path } };
  const src = await S.sourceOf(d);
  return { source: src, name: (d.saveName || d.title || "structure").replace(/\.[A-Za-z0-9]+$/, "").replace(/[^A-Za-z0-9_.-]+/g, "_") };
}

/* ---------------------------------------------------------------- runs */
function schedule(d, preview = null, delay = null) {
  const st = stateFor(d);
  if (!st) return;
  // 4-7 and Phonopy write their decks with their own command (modules.js): nothing to ask opt2d12
  if (MOD.isModule(st.calc)) { clearTimeout(timers.get(d.id)); st.pendingRun = false; render(); return; }
  const auto = S.setting("setupAutoPreview") !== false;
  const want = preview === null ? auto : preview;
  st.stale = true;
  st.pendingRun = true;
  clearTimeout(timers.get(d.id));
  timers.set(d.id, setTimeout(() => { st.pendingRun = false; run(d, want); }, delay === null ? (want ? AUTO_MS : 120) : delay));
  render();
}

async function run(d, preview) {
  const st = stateFor(d);
  if (!st || guardFor(d, st) || MOD.isModule(st.calc) || nonDefaultCode(st)) return null;
  const { source, name } = await sourceFor(d, st);
  const body = M.request(st, source, d.id, preview);
  if (name) body.name = name;
  // Settings' Functional and Basis set (this session > the folder's mace-folder.toml > yours): the
  // CLI's defaults for a deck without a parent (a follow-up keeps its parent's)
  if (st.mode !== "opt2d3") body.defaults = { functional: S.setting("functional") || "", basis_set: S.setting("basisSet") || "", rejoin: S.setting("rejoin") || "", rejoin_margin: String(S.setting("rejoinMargin") ?? "") };
  // where each of those defaults comes from (A.1 (h)): the server writes "Default X · this folder" on its row
  const ds = st.mode === "cif2d12" ? defaultSources() : null;
  if (ds) body.default_sources = ds;
  // the charged-system switches (Charged system, or the defect builder's charge hint), as the CLI takes them
  if (chargeFlags(st)) body.flags = chargeFlags(st);
  const mine = { docId: d.id, t: performance.now(), preview };
  running = mine;
  st.busy = { progress: 0.02, message: "Starting" };
  render();
  performance.mark("setup:run:start");
  try {
    const r = await S.apiTask("setup/run", body, (t) => {
      if (running !== mine) return;
      st.busy = { progress: t.progress || 0, message: t.message || "", id: t.id };
      paintFooter();
    });
    if (running === mine) running = null;
    if (!r || r.canceled) return null;
    st.busy = null;
    if (MOD.isModule(st.calc)) return null;         // 4-7 or Phonopy was picked meanwhile: no opt2d12 deck
    st.result = r;
    st.pendingKeys = null;
    // an answer this calculation's menu does not list (SP's Loose SCF tolerances kept for a FREQ): the server left it
    // out, and so does the pane, with the toast a change of calculation type gives
    const gone = (r.dropped_answers || []).filter((g) => g.id in st.answers);
    if (gone.length) {
      for (const g of gone) delete st.answers[g.id];
      S.toast(`Reset for ${calcText(st.calc)}: ${gone.map((g) => `${g.label} (${g.value} is not offered here)`).join(", ")}.`, "info");
    }
    st.jsonText = r.json_text;
    st.error = null;
    if (st.pos >= 0 && st.history[st.pos]) st.history[st.pos].jsonText = r.json_text;
    if (preview) { st.previewSha = r.json_sha256; st.stale = false; S.setupDeck(d, r, mine.explicit); }
    else st.stale = st.previewSha !== r.json_sha256;
    problems(d, r);
    persist(d, st);
    performance.mark("setup:run:end");
    if (S.setting("runPreflightOnPreview") && preview && r.deck) S.run("calc.preflight");
    return r;
  } catch (e) {
    if (running === mine) running = null;
    if (e.state === "canceled") return null;        // superseded by a newer edit
    st.busy = null;
    st.error = e.message;
    S.clearProblems(d.id, "Setup");
    S.problem({ severity: "error", source: "Setup", doc: d.id, message: e.message });
    return null;
  } finally {
    render();
  }
}

function problems(d, r) {
  S.clearProblems(d.id, "Setup");
  for (const p of r.problems || []) {
    let action = p.field ? { label: "Show", run: () => focusField(p.field) } : null;
    // plan T13: a P1 CIF spglib finds more symmetry in: the symmetrized Save As, never a silent change
    if (p.action_id === "save_symmetrized") action = { label: "Save Symmetrized Copy…", run: () => S.run("file.saveAs", { preset: { cifMode: "symmetrized" } }) };
    S.problem({ ...p, source: "Setup", doc: d.id, action });
  }
  if (r.coverage_warning) S.problem({ severity: "warning", source: "Setup", doc: d.id, message: r.coverage_warning });
  // an FF/ML pre-optimized geometry with a non-OPT calculation: a warning only, the deck is unchanged
  if (r.preopt_warning) S.problem({ severity: "warning", source: "Setup", doc: d.id, message: r.preopt_warning });
}

/* ---------------------------------------------------------------- edits */
function edit(d, field, value, mergeKey = null) {
  const st = stateFor(d);
  // a Method type change drops the functional (CRT-UX M8): the server's default inside the new type applies
  if (field.id === "method" && String(st.answers.method ?? field.value) !== String(value)) delete st.answers.functional;
  const label = M.applyEdit(st, field, value);
  M.record(st, label, mergeKey);
  persist(d, st);
  schedule(d, null, field.kind === "value" ? AUTO_MS : null);
}

function bulk(d, label, fn, toastText) {
  const st = stateFor(d);
  const before = M.snapshot(st, "");
  fn(st);
  M.record(st, label);
  persist(d, st);
  schedule(d);
  if (toastText) S.toast(toastText, "info", { label: "Undo", run: () => { api.undo(); } });
  return before;
}

/** The Settings sources of the defaults a new deck takes from Settings (this folder's mace-folder.toml, yours, this
 * session), as setup/run's default_sources; null when none is set there. */
const SETTING_OF = { functional: "functional", basis_set: "basisSet", rejoin: "rejoin", rejoin_margin: "rejoinMargin" };
function defaultSources() {
  if (!S.settingSource) return null;
  const out = {};
  for (const [id, sk] of Object.entries(SETTING_OF)) {
    const v = S.setting(sk);
    if (v === undefined || v === null || v === "") continue;
    const where = S.settingSource(sk);
    if (["folder", "user", "session"].includes(where)) out[id] = where;
  }
  return Object.keys(out).length ? out : null;
}

/* ---------------------------------------------------------------- CRYSTAL's rows (UXR2-SF2 A.1)
 * The run's form document (result.optionform, setup.py to_optionform: one field per row of result.form, the Charged
 * system switches and the Spin-orbit coupling keys) drawn by schema_form.js, as every other code's form: 1 Structure
 * holds its Structure section, 2 Settings the rest (the calculation is the grid of buttons, not a row). A change goes
 * back into the answers, patches and flags the legacy rows wrote (model.js applyValues), so what is posted and the
 * deck it previews stay what they were. */
const STRUCTURE_SEC = "structure";
function cryForm(d, st, host, part) {
  const r = st.result, doc = r && r.optionform;
  if (!doc || !Array.isArray(doc.fields)) return false;
  const mine = (f) => f.key !== "calc_type" && (f.section === STRUCTURE_SEC) === (part === "structure");
  // the tiers CRYSTAL's rows had (CRYSTAL_ADVANCED: the CLI's flow, round 69 T1/T4) beside the document's own
  const fields = doc.fields.filter(mine).map((f) => (CRYSTAL_ADVANCED.has(f.key) && !f.advanced ? { ...f, advanced: true } : f));
  const used = new Set(fields.map((f) => f.section));
  // a section with nothing to set here keeps its note (Spin-orbit coupling outside a single point)
  const sections = (doc.sections || []).filter((s) => used.has(s.id) || (part !== "structure" && s.note));
  if (!fields.length && !sections.length) return false;
  mapFolds(doc.sections || []);
  const values = M.valuesOf(r, st.answers, st.patches, st.flags, !!st.chargeOn);
  SF.render(host, { ...doc, fields, sections }, values, (next) => cryChange(d, st, next),
    { tiers: true, numbers: true, unitsAfter: true, defaultLine: "all", tierKey: TIER_CODE,
      // SPOLBP's Reference structure: Choose… offers the outputs the server lists (U-027: a wavefunction beside them)
      files: (key) => (key === "spolbp_reference" ? r.reference_candidates || [] : null) });
  host.addEventListener("input", (e) => cryInput(d, st, e));
  host.addEventListener("change", (e) => { const t = e.target; if (t && t.dataset && t.dataset.charge) chargeChange(d, st, t); });
  if (part !== "structure") foldSections(host, TIER_CODE);
  decorate(d, st, host);
  return true;
}

/** A change in CRYSTAL's form: the keys whose value differs from what the state holds, written back as the legacy rows
 * did (one history entry, one CLI run); the Charged system switch alone posts nothing. A value typed in a text field
 * was taken while typing (cryInput), so its change event finds nothing new. */
function cryChange(d, st, next) {
  const r = st.result;
  if (!r) return;
  const was = M.valuesOf(r, st.answers, st.patches, st.flags, !!st.chargeOn);
  const doc = r.optionform || { fields: [] };
  const grayed = new Set(doc.fields.filter((f) => typeof f.grayed === "string").map((f) => f.key));
  const keys = [...new Set([...Object.keys(was), ...Object.keys(next)])]
    .filter((k) => !grayed.has(k) && JSON.stringify(was[k]) !== JSON.stringify(next[k]));
  if (!keys.length) return;
  const changed = Object.fromEntries(keys.map((k) => [k, next[k]]));
  // option 3 of the basis set (your own folder): the folder is picked first, the list keeps its value until then
  const basis = (r.form || []).find((f) => f.id === "basis_set");
  if ("basis_set" in changed && basis && (basis.options || []).some((o) => o.custom && o.head === changed.basis_set && o.head !== basis.value)) {
    pickBasisFolder(d, st, basis);
    render();
    return;
  }
  // a Method type change drops the functional (CRT-UX M8): the server's default inside the new type applies
  const method = (r.form || []).find((f) => f.id === "method");
  if ("method" in changed && method && String(st.answers.method ?? method.value) !== String(changed.method)) delete st.answers.functional;
  const labels = M.applyValues(st, r, changed, CF.withValue);
  if (!labels.length) { render(); return; }               // Charged system turned on: its switches show, nothing posted
  st.pendingKeys = new Set(keys);
  M.record(st, labels.join("; "));
  persist(d, st);
  schedule(d);
}

/** Magnetic order's actions under its rows (setup/magnetic.js, MAG-SPEC §4.4), one entry of the form's history each:
 * "Flip selected" (and its command) multiplies the starting moment of each selected magnetic atom by −1, after the
 * warning of a row whose equivalent atoms the selection splits; "Edit as Custom" sets Custom with the pattern shown
 * now, one row per magnetic atom, when that pattern sits on the opened cell. */
const NOT_ON_CELL = "This ordering needs a larger cell than the open structure, so it cannot be edited as Custom here.";
async function magneticAction(d, st, { kind }) {
  const r = st && st.result, rowOf = (id) => r && (r.form || []).find((x) => x.id === id);
  const moments = rowOf("magnetic.moments"), order = rowOf("magnetic.order");
  const field = r && r.optionform && (r.optionform.fields || []).find((x) => x.key === "magnetic.moments");
  if (!moments || !order || !field) return;
  const mag = await import("./magnetic.js");
  if (kind === "custom") {
    const p = mag.currentPattern(d), s = S.structureOf(d);
    const SP = await import("../viewport/spin_pattern.js");
    const on = p && s ? SP.onAtoms(p, s) : null;
    if (!on || !on.length) { S.toast(NOT_ON_CELL, "info"); return; }
    // each magnetic atom's starting moment (the sites of the answer the pattern came from) with the pattern's sign
    const size = new Map();
    for (const row of p.sizes || []) for (const a of row.atoms) size.set(a, row.moment);
    const map = Object.fromEntries(on.map(([i, sign]) => [String(i + 1), sign * (size.get(i + 1) || 1)]));
    M.applyEdit(st, order, "custom");
    // Custom sets its moments on this cell or a supercell: a searched cell goes (form.py cell_under_custom)
    const cell = rowOf("magnetic.cell");
    if (cell && ["2x", "4x"].includes(String(st.answers["magnetic.cell"]))) M.applyEdit(st, cell, null);
    M.applyEdit(st, moments, map);
    M.record(st, `Edit as Custom: ${p.id}`);
    persist(d, st);
    schedule(d);
    return;
  }
  const values = M.valuesOf(r, st.answers, st.patches, st.flags, !!st.chargeOn);
  const now = values["magnetic.moments"] || (field.default && field.default.value) || {};
  const answer = mag.answerNow(), atoms = mag.selected();
  let plan = mag.flipPlan(now, atoms, answer);
  if (plan.state === "none") { S.toast(plan.reason, "info"); return; }
  if (plan.state === "split") {
    const t = field.texts || {};
    const body = String(t.T2 || "").replace("{G}", plan.G).replace("{n}", String(plan.n)).replace("{El}", plan.element);
    const ok = await S.confirm({ title: "Flip Spin of Selected Atoms", body, yes: t.T2_button || "Set separately", no: "Cancel" });
    if (!ok) return;
    plan = mag.flipPlan(now, atoms, answer, { split: true });
  }
  M.applyEdit(st, moments, plan.next);
  M.record(st, `Flip spin: ${plan.names.join(", ")}`);
  persist(d, st);
  schedule(d);
}

/** A Starting spins select (--atomspin, drawn by charge.js under the Charged system section): given, changed or
 * removed (one history entry, one CLI run). */
function chargeChange(d, st, t) {
  const def = (schema.charge_flags || []).find((x) => x.id === t.dataset.charge);
  if (!def) return;
  const v = CF.valueOf(def, t);
  if (JSON.stringify(v ?? "") === JSON.stringify((st.flags || {})[def.id] ?? "")) return;
  const said = v !== undefined && typeof v === "object" ? CF.argsText([def], { [def.id]: v }) : `${def.switch} ${v}`;
  bulk(d, v === undefined ? `${def.switch} removed` : said, (s) => { s.flags = CF.withValue(s.flags, def.id, v); });
}

/** Typing in a row's text field (an answer or a settings-file row): one history entry per field within 1 s, one CLI
 * run 600 ms after the last key, as the legacy rows ran it. */
function cryInput(d, st, e) {
  const t = e.target, x = t && t.closest && t.closest(".sf-field");
  if (!x || t.tagName !== "INPUT" || t.type === "checkbox" || t.disabled || !t.hasAttribute("data-part")) return;
  const row = st.result && (st.result.form || []).find((f) => f.id === x.dataset.key);
  if (!row) return;
  const v = t.value.trim();
  const label = M.applyEdit(st, row, v === "" ? null : v);
  M.record(st, label, `field:${row.id}`);
  persist(d, st);
  x.classList.add("pending");
  st.pendingKeys = new Set([...(st.pendingKeys || []), row.id]);
  st.stale = true;
  st.pendingRun = true;
  clearTimeout(timers.get(d.id));
  timers.set(d.id, setTimeout(() => { st.pendingRun = false; run(d, S.setting("setupAutoPreview") !== false); }, AUTO_MS));
  paintFooter();
}

/** The pane's own lines on the drawn rows: a row waiting for its run (.pending, A.1 (a)), the CLI's question as the
 * label's tooltip (f), the help line, the field's note and the deck's mesh, the basis set's element coverage and its Choose… (d), the
 * k-point mesh's automatic mesh as its placeholder, and the SOC section's metal warning, "Use <smear>" and the CLI's
 * SOC notes. */
function decorate(d, st, host) {
  const r = st.result, doc = r.optionform, rowOf = (id) => (r.form || []).find((f) => f.id === id);
  const at = (key) => host.querySelector(`.sf-field[data-key="${CSS.escape(key)}"]`);
  for (const k of st.pendingKeys || []) { const x = at(k); if (x) x.classList.add("pending"); }
  // a section's note over its rows (the Charged system's, U-014 a): the renderer draws one only in an empty section
  for (const sec of doc.sections || []) {
    const h = sec.note && host.querySelector(`.sf-sec[data-sec="${CSS.escape(sec.id)}"]:not(.sf-sec-note) > .sf-sec-h`);
    if (h) h.insertAdjacentHTML("afterend", `<p class="sf-meta sf-note">${esc(sec.note)}</p>`);
  }
  for (const f of doc.fields) {
    const x = at(f.key);
    if (!x) continue;
    const row = rowOf(f.key), lab = x.querySelector(":scope > label");
    if (row && row.question && lab) {
      const q = `Asked by ${M.MODES[st.mode]}: ${row.question.replace(/\s*\[[^\]]*\]\s*:?\s*$|\s*\(default[^)]*\)\s*:?\s*$|:\s*$/, "")}`;
      lab.title = lab.title ? `${lab.title} · ${q}` : q;
    }
    // the help line stays in sight under the default line, as CRYSTAL's rows had it (the renderer's label title too)
    const meta = x.querySelector(":scope > .sf-meta");
    // a charged-system switch's command-line flag is in the label's tooltip only (U-014 c)
    const seen = f.help && f.key.startsWith("charge.") ? f.help.split(" · Command line: ")[0] : f.help;
    if (seen && !f.grayed) (meta || lab).insertAdjacentHTML("afterend", `<p class="sf-meta sf-fnote sf-help">${esc(seen)}</p>`);
    const note = [f.note, f.key === "k_mesh" && st.mode === "cif2d12" && r.shrink ? `The deck: SHRINK ${r.shrink}` : ""].filter(Boolean).join(". ");
    if (note) x.insertAdjacentHTML("beforeend", `<p class="sf-meta sf-fnote">${esc(note)}</p>`);
    if (f.key === "k_mesh" && row && row.auto_mesh) { const i = x.querySelector(".sf-ctl input"); if (i) i.placeholder = row.auto_mesh; }
    if (f.key === "basis_set" && row) x.querySelector(".sf-ctl").insertAdjacentHTML("beforeend", coverage(d, row) + basisChoose(row));
  }
  const soc = r.soc || {}, sc = schema.soc || {};
  const smear = at("smear");
  if (smear && !smear.hidden) {
    const v = M.socValue(st, soc.base || {}, "smear"), sug = sc.metal_smear;
    if (sug !== undefined && String(v) !== String(sug)) {
      smear.querySelector(".sf-ctl").insertAdjacentHTML("beforeend",
        `<button type="button" class="tb-btn-text sm${soc.metal ? " primary" : ""}" data-soc-use="smear">Use ${esc(sug)}</button>`);
    }
    // the CLI's evidence that the parent is a metal (opt2d12 reads the .out): SMEAR is suggested more strongly
    if (soc.metal) smear.insertAdjacentHTML("beforebegin", `<p class="su-warnline su-soc-metal" id="su-soc-metal">${icon("triangle-alert")}<span>The parent looks metallic: ${esc(soc.metal)}</span></p>`);
  }
  // Starting spins (--atomspin, one list per element or CIF site) stay charge.js's rows, under the Charged system section
  const csec = host.querySelector('.sf-sec[data-sec="charged"]');
  const spins = csec ? (schema.charge_flags || []).filter((x) => x.id === "atomspin" && (!x.modes || x.modes.includes(st.mode))) : [];
  if (spins.length) csec.insertAdjacentHTML("beforeend", `<div class="su-rows su-charge">${CF.rowsHtml(spins, st.flags, { esc, prefix: "su-cf", sites: r.site_labels })}</div>`);
  const notes = socNotes(st, r, soc);
  const sec = host.querySelector(`.sf-sec[data-sec="soc"]`);
  if (notes && sec) sec.appendChild(notes);
}

/** CRYSTAL's sections were remembered shut by their names ("Method"); they fold by "crystal|<section id>" now, as
 * another code's: a stored name of a section of this form is taken over (once: the name is dropped). */
function mapFolds(sections) {
  const shut = new Set(profile.ui("setupCollapsed", []) || []);
  let moved = false;
  for (const s of sections) {
    if (!shut.has(s.label)) continue;
    shut.delete(s.label);
    shut.add(`${TIER_CODE}|${s.id}`);
    moved = true;
  }
  if (moved) profile.setUi("setupCollapsed", [...shut]);
}

/* ---------------------------------------------------------------- render */
function el(html) { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; }

function render() {
  if (!root || !root.isConnected) return;
  subject = subjectDoc();
  const d = subject;
  const st = stateFor(d);
  // with the document's CIF, setup/codes runs each other code's dimensionality check on its structure (a code that
  // cannot set it up is offered:false with its reason and caption); asked again when the document changes
  const cpath = (d && codePath(d)) || "";
  if (!codesAsked || codesFor !== cpath) {
    codesAsked = true; codesFor = cpath;
    S.api(cpath ? `setup/codes?path=${encodeURIComponent(cpath)}` : "setup/codes")
      .then((r) => { if (codesFor !== cpath) return; const again = !codes || JSON.stringify(codes) !== JSON.stringify(r); codes = r; if (r.codes.length > 1 && again) render(); }, () => {});
  }
  if (codes && codes.codes.length > 1) applyPending(d, st);
  const many = !!(st && codes && codes.codes.length > 1);
  const other = many && st.code && st.code.name !== codes.default ? st.code : null;
  // the default code after another code's finished run: what mace next offers there (setup/codes' kinds)
  const cross = many && !other && codes.parent && codes.parent !== codes.default ? codeRowOf(codes.default) : null;
  const focus = rememberFocus();
  root.innerHTML = "";
  // Expand all / Collapse all once the form has its sections (View › Inspector Sections has the keys)
  const allBtn = (act, cmd, ic, label) => `<button type="button" class="icon-btn sm" data-act="${act}" data-tip="${label}" data-tip-cmd="${cmd}" aria-label="${label}">${icon(ic)}</button>`;
  const acts = st && (other ? other.form : st.result) ? `<span class="su-head-acts" role="group" aria-label="Setup sections">${allBtn("expandAll", "view.expandSections", "chevrons-up-down", "Expand All Sections")}` +
    `${allBtn("collapseAll", "view.collapseSections", "chevrons-down-up", "Collapse All Sections")}</span>` : "";
  const mod = st && !other && MOD.isModule(st.calc) ? MOD.MODULES[st.calc] : null;
  // another code: its name and the CLI command its pane runs, as CRYSTAL's "<mode> · mace convert"
  const chip = other ? `${esc(codeLabel(other.name))} · mace convert` : cross ? `${esc(codeLabel(codes.default))} · mace next`
    : mod ? esc(mod.cmd) : st ? `${esc(st.mode)} · ${esc(M.MODES[st.mode])}` : "";
  root.appendChild(el(`<header class="su-head"><h2 class="su-title">Calculation Setup</h2>${st ? `<span class="su-chip" title="${other ? "The code this calculation is for" : "The CLI command that makes this deck"}">${chip}</span>` : ""}${mod ? "" : acts}</header>`));
  const body = el(`<div class="su-body"></div>`);
  root.appendChild(body);
  if (many) { body.appendChild(codeRow(d, st)); fitCode(body); }
  // the Code row's hook (code_switch.js codeRowExtra: What This Build Runs…), drawn again with the row on each change
  if (many) { const x = body.querySelector("#su-code-row > .code-row-extra"), c = body.querySelector("#su-code-name").value, p = codePath(d) || ""; import("./code_switch.js").then((m) => m.codeRowExtra(x, c, { path: p, api: (u) => S.api(u) }), () => {}); }
  if (other) {
    // another code's pane (code_switch.js: its form, command and launch) in place of steps 1-3 and the footer
    if (other.error) body.appendChild(el(`<p class="su-warnline" role="alert">${icon("triangle-alert")}<span>${esc(other.error)}</span></p>`));
    if (!CS) {
      body.appendChild(el(`<p class="su-note"><span>Loading the form…</span></p>`));
      import("./code_switch.js").then((m) => { CS = m; render(); }, (e) => { other.error = e.message; render(); });
    } else {
      const path = codePath(d);
      if (other.form && other.formPath !== path) askForm(d, st);     // saved or edited since: the form again
      CS.pane(body, d, other, { S, esc, icon, el, path, src: codeSrc(d), groups: (schema.calc_groups && schema.calc_groups.groups) || [],
        form: (host, part) => codeForm(d, st, host, part), ask: () => askForm(d, st), pick: (axis, v) => codeAxis(d, st, axis, v), render,
        foot: (bar) => root.appendChild(bar), next: (codeRowOf(other.name) || {}).kinds || null });
    }
    restoreFocus(focus);
    lastRender = performance.now();
    return;
  }
  if (cross) {
    // its kinds (grayed with mace next's reasons), the hand-off rows and the deck mace next writes (code_switch.js
    // nextPane: setup/next/form and setup/next/write, F456-207)
    if (!CS) {
      body.appendChild(el(`<p class="su-note"><span>Loading the form…</span></p>`));
      import("./code_switch.js").then((m) => { CS = m; render(); }, () => {});
    } else {
      CS.nextPane(body, st, cross, { S, esc, icon, el, d, path: codePath(d), src: codeSrc(d), groups: (schema.calc_groups && schema.calc_groups.groups) || [],
        run: codes.run, parent: codeLabel(codes.parent), text: calcText, render, foot: (bar) => root.appendChild(bar) });
    }
    restoreFocus(focus);
    lastRender = performance.now();
    return;
  }
  body.appendChild(step1(d, st));
  if (mod) {
    // 4 ELASTIC ... 7 CPHF and Phonopy: their own form and command (modules.js), no opt2d12 footer
    const f = MOD.formFor(S, U, d, st.calc);
    const s2 = el(`<section class="su-step" aria-label="Settings"><h3 id="su-s2"><span class="num">2</span>Settings</h3></section>`);
    s2.insertAdjacentHTML("beforeend", calcSegment(d, st));
    s2.appendChild(f.settings);
    body.appendChild(s2);
    body.appendChild(f.write);
  } else if (st) {
    body.appendChild(step2(d, st));
    body.appendChild(step3(d, st));
    root.appendChild(footer(d, st));
    SF.fitLists(body);                    // CRYSTAL's form lists, measured once they are in the page
  }
  restoreFocus(focus);
  lastRender = performance.now();
}

/* A re-render keeps the focused control focused (by id, or by what it is: a calc
 * button, an action, a section head), so keys like Mod+Z keep reaching the panel. */
const FOCUS_KEYS = ["data-calc", "data-act", "data-hist", "data-soc-use"];
function rememberFocus() {
  const a = document.activeElement;
  const scroll = root.querySelector(".su-body") ? root.querySelector(".su-body").scrollTop : 0;
  if (!a || !root.contains(a)) return { scroll, none: true };
  // the Code row's "What this build runs…": drawn after the row (code_switch.js codeRowExtra), which gives it the
  // focus back; never the chosen calculation in its place
  if (a.classList.contains("code-feat-btn")) return { scroll, none: true };
  const attr = FOCUS_KEYS.find((k) => a.hasAttribute(k));
  const sec = a.classList.contains("su-sec-h") ? a.closest(".su-sec").dataset.sec : null;
  return { id: a.id, start: a.selectionStart, end: a.selectionEnd, scroll,
    sel: attr ? `[${attr}="${CSS.escape(a.getAttribute(attr))}"]` : sec ? `.su-sec[data-sec="${CSS.escape(sec)}"] .su-sec-h` : null };
}
function restoreFocus(f) {
  const b = root.querySelector(".su-body");
  if (!f) return;
  if (b) b.scrollTop = f.scroll;
  if (f.none) return;
  const e = (f.id && document.getElementById(f.id)) || (f.sel && root.querySelector(f.sel)) || root.querySelector(".su-calc [aria-checked=true]");
  if (e) { e.focus({ preventScroll: true }); if (f.start !== undefined && e.setSelectionRange) try { e.setSelectionRange(f.start, f.end); } catch (x) { /* not text */ } }
}

/* ---------------------------------------------------------------- another code (setup/codes, setup/form) */
const codeLabel = (name) => ((codes && codes.codes.find((c) => c.name === name)) || {}).label || name;
const codeRowOf = (name) => (codes && codes.codes.find((c) => c.name === name)) || null;
/** mace next offers `kind` of code `name` after the document's run (setup/codes' kinds; true without a run) */
const nextOk = (name, kind) => {
  const k = ((codeRowOf(name) || {}).kinds || []).find((x) => x.kind === kind);
  return !k || k.offered;
};
const codeKey = (d) => `${draftKey(d)}.code`;

/** The code a document's Setup was left on (this browser only, beside its draft); null for the default. */
function codeDraft(d) {
  try {
    const c = JSON.parse(localStorage.getItem(codeKey(d)) || "null");  // ls-key: mace.gui.setup.
    if (!c || typeof c.name !== "string") return null;
    return { name: c.name, calc_type: c.calc_type || null, method: c.method || null, ensemble: c.ensemble || null,
      values: c.values && typeof c.values === "object" ? c.values : {}, form: null, error: null, switched: c.switched === true };
  } catch (e) { return null; }
}

// `switched` is kept with the draft: a document closed before the first answer after a Code pick reopens with the
// previous code's carried values, and that answer (its first after the reopen) drops what this code does not offer
function saveCode(d, st) {
  try {
    const c = st.code;
    if (!c) localStorage.removeItem(codeKey(d));  // ls-key: mace.gui.setup.
    else localStorage.setItem(codeKey(d), JSON.stringify({ name: c.name, calc_type: c.calc_type, method: c.method, ensemble: c.ensemble, values: c.values, switched: !!c.switched }));  // ls-key: mace.gui.setup.
  } catch (e) { /* full or private */ }
}

/** The Code row (only when setup/codes lists more than one code): one select, the default first (a finished run's
 * own code first, named as mace next names it, " (the parent's code)"); with the rows'
 * `category_label` (UX-5) one optgroup per category in the listed order, each code by its product name and its scope
 * (` · periodic` / ` · molecular`; a code with both shows neither); no numbers (README rule 10). A code that cannot
 * run here is disabled with its caption, the full reason as its title. */
function codeRow(d, st) {
  const cur = st.code ? st.code.name : codes.default;
  const top = codes.parent || codes.default;
  const list = [...codes.codes].sort((a, b) => (b.name === top) - (a.name === top));
  const why = (c) => (!c.offered ? c.reason : c.name !== codes.default && c.schema !== "optionspec" ? `${c.label} keeps its own Setup` : "");
  const scope = (c) => {
    const s = Array.isArray(c.scope) ? c.scope : c.scope ? [c.scope] : [];
    return s.length === 1 ? ` · ${s[0]}` : "";
  };
  const opt = (c) => {
    const reason = why(c), label = (c.product_name || c.label || c.name) + scope(c) + (c.parent ? codes.parent_tag || "" : "");
    return `<option value="${esc(c.name)}"${c.name === cur ? " selected" : ""}${reason ? ` disabled title="${esc(reason)}"` : ""}>${esc(reason ? `${label} (${c.short || reason})` : label)}</option>`;
  };
  let items;
  if (list.some((c) => c.category_label)) {
    const cats = [];
    for (const c of list) { const k = c.category_label || ""; if (!cats.includes(k)) cats.push(k); }
    items = cats.map((k) => {
      const inner = list.filter((c) => (c.category_label || "") === k).map(opt).join("");
      return k ? `<optgroup label="${esc(k)}">${inner}</optgroup>` : inner;
    }).join("");
  } else items = list.map(opt).join("");
  return el(`<section class="su-step su-code" aria-label="Code"><div class="su-code-row" id="su-code-row"><label for="su-code-name">Code</label><select id="su-code-name" data-code="name">${items}</select><span class="code-row-extra"></span></div></section>`);
}

/** The Code select drawn whole (as schema_form.js's lists): when its longest entry is wider than the control column,
 * the select goes under its label at the row's full width ("sf-wide"), measured in its own font; again on a resize. */
let fitCtx = null, fitWidth = -1;
function fitCode(body) {
  const row = body.querySelector(".su-code-row"), s = row && row.querySelector("select");
  if (!s || !s.options.length) return;
  requestAnimationFrame(() => {
    if (!row.isConnected) return;
    fitCtx = fitCtx || document.createElement("canvas").getContext("2d");
    const cs = getComputedStyle(s);
    fitCtx.font = cs.font;
    const pad = 28 + ["paddingLeft", "paddingRight", "borderLeftWidth", "borderRightWidth"].reduce((t, k) => t + (parseFloat(cs[k]) || 0), 0);
    const need = Math.max(...[...s.options].map((o) => fitCtx.measureText(o.text).width)) + pad;
    const label = row.classList.contains("sf-wide") ? 140 : ((row.querySelector("label") || {}).offsetWidth || 132) + 8;
    row.classList.toggle("sf-wide", need > row.clientWidth - label + 1);
  });
  if (fitWidth < 0 && typeof ResizeObserver === "function") {
    fitWidth = root.clientWidth;
    new ResizeObserver(() => { if (root.isConnected && root.clientWidth !== fitWidth) { fitWidth = root.clientWidth; const b = root.querySelector(".su-body"); if (b) fitCode(b); } }).observe(root);
  }
}

/** The file line of another code's 1 Structure (CRYSTAL's step 1 line). Its chip is the file's kind; a .log, which
 * only its content tells apart (a LAMMPS log and a CRYSTAL output share the suffix), is named by the code its file
 * details name: "LAMMPS log", never the role it opened as. */
function codeSrc(d) {
  if (!d) return null;
  const path = d.path || d.srcPath || "";
  const name = (path || d.title || "").split("/").pop(), dir = path.includes("/") ? path.slice(0, path.lastIndexOf("/") + 1) : "";
  const G = globalThis.MACE, det = (path && G && G.state && G.state.details && G.state.details[path]) || null;
  let kind = d.fileKind || "cif", chip = kind === "out" ? "out" : kind.toUpperCase();
  if (det && det.code && (kind === "log" || kind === "joblog")) {
    kind = "log";
    chip = `${codeLabel(det.code)} ${name.includes(".") ? name.slice(name.lastIndexOf(".") + 1).toLowerCase() : "log"}`;
  }
  return el(`<div class="su-src"><span class="kb ${esc(kind)}">${esc(chip)}</span>
    <span class="su-name" title="${esc(path || d.title)}">${esc(name)}</span><span class="muted">${esc(dir)}</span></div>`);
}


/** Another code's form: setup/form's answer drawn by schema_form.js into `host` (asked when missing); `part`:
 * "structure" (1 Structure) or "settings" (2 Settings). */
function codeForm(d, st, host, part) {
  const c = st.code;
  if (!c.form) {
    if (part === "structure") return;
    host.appendChild(el(`<p class="su-note"><span>${c.error ? "No form" : "Loading the form…"}</span></p>`));
    if (!c.error) askForm(d, st);
    return;
  }
  const f = CS.formPart(c.form, part);   // code_switch.js: the one form function (the Workflow dialog's too)
  if (!f) return;
  const s = S.structureOf(d) || {};
  const species = Array.isArray(s.symbols) ? [...new Set(s.symbols)] : null;
  SF.render(host, f, c.values, (values) => { c.values = values; saveCode(d, st); askForm(d, st); }, {
    species,
    // the force-field row posts the axis as the Code row's menus did (UX-4a §1.7); a display question is never recorded
    onAxis: (axis, value) => { if (!String(axis).startsWith("display:")) codeAxis(d, st, axis, value); },
  });
  if (part !== "structure") foldSections(host, c.name);
}

/** CRYSTAL's section header control on another code's sections (UX-4b §1.1): the title becomes a button with the
 * chevron that opens or shuts its section, remembered in the profile as CRYSTAL's are (ui.setupCollapsed, the entry
 * "<code>|<section id>"). schema_form.js redraws its host on some picks, so the control is put back after each draw. */
function foldSections(host, code) {
  const put = () => {
    const shut = new Set(profile.ui("setupCollapsed", []) || []);
    for (const sec of host.querySelectorAll(".sf-sec[data-sec]")) {
      const h4 = sec.querySelector(":scope > .sf-sec-h > h4");
      if (!h4 || h4.querySelector(".su-fold")) continue;
      const open = !shut.has(`${code}|${sec.dataset.sec}`);
      sec.classList.toggle("su-folded", !open);
      h4.innerHTML = `<button type="button" class="su-fold" aria-expanded="${open}">${icon("chevron-down")}<span>${esc(h4.textContent)}</span></button>`;
    }
  };
  put();
  new MutationObserver(put).observe(host, { childList: true });
  host.addEventListener("click", (e) => {
    const b = e.target.closest && e.target.closest(".su-fold");
    if (!b || !host.contains(b)) return;
    const sec = b.closest(".sf-sec"), open = sec.classList.contains("su-folded");
    // Alt- or Shift-click opens or shuts every section of the form the way this one goes, as CRYSTAL's headers do
    const all = e.altKey || e.shiftKey ? [...host.querySelectorAll(".sf-sec[data-sec]")].filter((x) => x.querySelector(".su-fold")) : [sec];
    const shut = new Set(profile.ui("setupCollapsed", []) || []);
    for (const x of all) {
      const k = `${code}|${x.dataset.sec}`;
      if (open) shut.delete(k); else shut.add(k);
      x.classList.toggle("su-folded", !open);
      x.querySelector(".su-fold").setAttribute("aria-expanded", String(open));
    }
    profile.setUi("setupCollapsed", [...shut]);
  });
}

/** A pick on an axis of another code (the calculation grid, the Ensemble list, the force-field row). */
function codeAxis(d, st, key, v) {
  if (!st.code) return;
  st.code[key] = v === "" ? null : v;
  if (key === "calc_type") st.code.ensemble = null;
  st.code.cmd = null;
  askForm(d, st);
  saveCode(d, st);
  render();
}

/** Setup with `code` picked for the document in front (UX-5's Calculation › Code ›): `S.run("calc.setup", {code})`
 * reaches this through the panel's API; a code the Code row would gray says why and changes nothing. */
let pendingCode = null;
export function openWithCode(code) {
  pendingCode = code;
  if (root && root.isConnected) render();
  return true;
}
function applyPending(d, st) {
  if (!pendingCode || !st || !codes) return;
  const name = pendingCode;
  pendingCode = null;
  const row = codes.codes.find((c) => c.name === name);
  if (!row) { S.toast(`No code ${name}`, "info"); return; }
  if (name !== codes.default && (!row.offered || row.schema !== "optionspec")) {
    S.toast(`${row.product_name || row.label}: ${row.offered ? `${row.label} keeps its own Setup` : row.reason}`, "info");
    return;
  }
  if ((st.code ? st.code.name : codes.default) === name) return;
  codePick(d, st, { dataset: { code: "name" }, value: name });
}

/** The document's CIF on disk when the pane may read it: Setup's own rule (model.js modeOf), so an edited or
 * unsaved structure, or another kind of file, sends none and the server answers its "Save the structure as a
 * CIF first" note; another code's finished run (or its input) sends its path (the follow-up's source), and so does
 * a CRYSTAL output (another code's source, and what setup/codes lists mace next's offers for). */
function codePath(d) {
  const mo = M.modeOf(d, info(d));
  if (mo.mode === "code-follow" || (mo.mode === "follow" && mo.out)) return mo.path;
  return mo.mode === "cif2d12" && mo.source === "path" && d.path ? d.path : null;
}

/** POST setup/form for the document's code, axes and values; the first offered calculation and ensemble are
 * taken when none is chosen yet (one more request), and the method mace convert writes without a method flag
 * (subject.default_method), once the calculation is known, else the first offered. */
function askForm(d, st) {
  const c = st.code, mine = (c.asked = (c.asked || 0) + 1);
  const pbc = (S.structureOf(d) || {}).pbc;
  // a CIF on disk: the server reads it (the detected dimensionality unless one is picked); else the open cell's
  const path = codePath(d);
  c.formPath = path;
  const selection = { code: c.name, calc_type: c.calc_type, method: c.method, ensemble: c.ensemble,
    dimensionality: c.dimensionality ?? (path ? null : Array.isArray(pbc) ? pbc.filter(Boolean).length : null) };
  S.api("setup/form", { body: { selection, values: c.values, host: "setup", path, qe_functional: S.setting("qeFunctional") || "", lammps_force_field: S.setting("lammpsForceField") || "", rejoin: S.setting("rejoin") || "", rejoin_margin: String(S.setting("rejoinMargin") ?? "") } }).then((r) => {
    // an answer for a document closed meanwhile writes nothing (its Setup draft could otherwise come back)
    if (st.code !== c || c.asked !== mine || states.get(d.id) !== st) return;
    c.form = r;
    c.error = null;
    const subj = r.subject || {}, axes = subj.axes || {};
    let again = false;
    if (c.switched) {
      // the first form after a Code pick: what the previous code had and this one does not offer is dropped, and
      // takes this code's default below (a method or calculation it does offer stays)
      c.switched = false;
      for (const key of ["calc_type", "method", "ensemble"]) {
        if (c[key] && !(axes[key] || []).some((x) => x.offered && x.value === c[key])) { c[key] = null; again = true; }
      }
    }
    // the calculation and the ensemble start on the first offered; no method axis is sent you did not set (UX-4b
    // §1.1): the form resolves subject.default_method, the method mace convert writes without a method flag
    for (const key of ["calc_type", "ensemble"]) {
      if (c[key]) continue;
      const first = (axes[key] || []).find((x) => x.offered && (key !== "calc_type" || nextOk(c.name, x.value)));
      if (first) { c[key] = first.value; again = true; }
    }
    saveCode(d, st);
    if (again) askForm(d, st);
    render();
  }, (e) => {
    if (st.code !== c || c.asked !== mine || states.get(d.id) !== st) return;
    c.error = e.message;
    render();
  });
}

/** A pick in the Code row: the default code shows its own pane again (its state is kept); another code
 * keeps the calculation and method chosen so far when it offers them, else takes its own default (askForm). */
function codePick(d, st, t) {
  const key = t.dataset.code, v = t.value || null;
  if (key === "name") {
    const was = st.code;
    st.code = v === codes.default ? null : { name: v, calc_type: was ? was.calc_type : null, method: was ? was.method : null,
      ensemble: null, values: {}, form: null, error: null, switched: true };
  } else if (st.code) {
    codeAxis(d, st, key, v || "");
    return;
  }
  saveCode(d, st);
  render();
}

function step1(d, st) {
  const s = el(`<section class="su-step" aria-label="Structure"><h3 id="su-s1"><span class="num">1</span>Structure</h3></section>`);
  const mo = d ? M.modeOf(d, info(d)) : { mode: null };
  // nothing that holds a structure (the pane beside Workflows, Jobs or Batch): nothing to save, no button (U-013)
  if (!d || (!mo.mode && !S.structureOf(d))) {
    s.appendChild(el(`<div class="su-empty"><p>Open a structure, a finished output or an input to set up a calculation.</p></div>`));
    return s;
  }
  if (!mo.mode) {
    s.appendChild(el(`<div class="su-empty"><p>A new calculation needs this structure as a CIF. Save it as CIF?</p>
      <button class="tb-btn-text" data-act="saveAsCif">${icon("save")}<span>Save As CIF…</span></button></div>`));
    return s;
  }
  const name = (d.path || d.title || "").split("/").pop(), dir = d.path && d.path.includes("/") ? d.path.slice(0, d.path.lastIndexOf("/") + 1) : "";
  const kind = d.fileKind || "cif";
  const src = el(`<div class="su-src"><span class="kb ${esc(kind)}">${esc(kind === "out" ? "out" : kind.toUpperCase())}</span>
    <span class="su-name" title="${esc(d.path || d.title)}">${esc(name)}</span><span class="muted">${esc(dir)}</span></div>`);
  s.appendChild(src);
  if (follow(st)) s.appendChild(parentLine(d, st, name));
  const meta = (d.meta || (S.structureOf(d) || {}).doc_meta || {});
  const prov = meta.provenance && meta.provenance.label;
  if (prov) s.appendChild(el(`<p class="su-prov">${esc(prov)}</p>`));
  if (mo.source === "session") s.appendChild(el(`<p class="su-note">${icon("info")}<span>Not saved in the folder: the preview uses this structure as a CIF; Save asks to save it first.</span></p>`));
  // the folder's preset for this command (what `mace opt2d12` / `mace opt2d3` there use without --config-file):
  // Setup starts from the CLI's own defaults, and its command names its own file, so the preset is not used here
  const presetKey = `setup.${st.mode}_config`, preset = S.folderCli ? S.folderCli()[presetKey] : null;
  if (preset) {
    s.appendChild(el(`<p class="su-note su-preset">${icon("info")}<span>This folder's mace-folder.toml gives <code>mace ${esc(st.mode)}</code> the settings file ${esc(String(preset))} (<code>${esc(presetKey)}</code>). Calculation Setup does not start from it: it starts from the CLI's defaults, and the command it shows names its own file.</span></p>`));
  }
  const g = guardFor(d, st);
  if (g) {
    const box = el(`<div class="su-guard" role="alert">${icon("triangle-alert")}<div><p>${esc(g.text)}</p>
      <div class="su-guard-acts"><button class="tb-btn-text primary" data-act="guardParent">Use the Unedited Parent</button>
      <button class="tb-btn-text" data-act="guardCif">${st.mode === "opt2d3" ? "Save As CIF (for a new SCF run)" : "Save As CIF and Set Up a New Calculation"}</button></div>
      <p class="muted small">${st.mode === "opt2d3" ? "A properties run needs the parent's wavefunction, so it uses the geometry on disk." : "Save As CIF starts a new calculation (cif2d12); the parent's settings are not carried over."}</p></div></div>`);
    s.appendChild(box);
  } else if (st.guard === "parent") {
    s.appendChild(el(`<p class="su-note">${icon("info")}<span>Using the final geometry in ${esc(name)} (the parent's settings).</span></p>`));
  }
  const charge = meta.hints && meta.hints.charge;
  if (charge) {
    const on = st.flags && st.flags.net_charge === charge;
    s.appendChild(el(`<div class="su-hintline">${icon("zap")}<span>From the defect builder: net charge ${charge > 0 ? "+" : ""}${esc(charge)}</span>
      <button class="tb-btn-text" data-act="${on ? "chargeOff" : "chargeOn"}">${on ? "Applied · Undo" : "Apply"}</button></div>`));
  }
  // the Structure rows of the CLI's questions (Dimensionality, Symmetry handling) sit here, under the file (UX-4b §1.1),
  // with the section's Basic / Advanced switch on the step's header, as another code's Structure section
  if (st && st.result) {
    const host = el(`<div class="su-form su-form-structure"></div>`);
    if (cryForm(d, st, host, "structure")) { s.classList.add("su-cry-s1"); s.appendChild(host); }
  }
  return s;
}

/** Where a follow-up's values come from: its parent (.out or .d12), and what the CLI said about it. */
function parentLine(d, st, name) {
  const deck = M.parentKind(d) === "d12";
  const b = `<b class="mono">${esc(name)}</b>`;
  const what = deck ? `Geometry and settings from the parent deck ${b}`
    : st.mode === "opt2d3" ? `Geometry and wavefunction from the parent run ${b}`
      : `Geometry from the parent run ${b}, settings from its .d12`;
  const how = deck ? "mace opt2d12 --d12-file" : st.mode === "opt2d3" ? "mace opt2d3 -i" : "mace opt2d12 --out-file";
  const p = st.result && st.result.parent;
  const warn = p && p.warning ? `<p class="su-warnline su-parent-warn" role="note">${icon("triangle-alert")}<span>${esc(p.name)}: ${esc(p.warning)}. The deck is the CLI's (${esc(how)}).</span></p>` : "";
  // the rows the parent's values fill say so on their default line ("· parent deck", "· parent output")
  const src = (st.result && st.result.parent_source) || (deck ? "parent deck" : "parent output");
  return el(`<div class="su-parentbox"><p class="su-note su-parent">${icon("info")}<span>${what} (${esc(how)}); rows whose default reads “· ${esc(src)}” keep its values.</span></p>${warn}</div>`);
}

/** What Setup's gate (setup/model.js calcBlocked) reads of this document. */
const gateInfo = (d) => ({ ...info(d), ...S.runFacts(d) });

function calcSegment(d, st) {
  // follow-ups this parent cannot have (the server's parent_refusals: ORBITALS from a two-component run),
  // grayed out with the reason as their tooltip; kept across calculation changes (a change clears the result)
  if (st.result && st.result.parent && st.result.parent.refused) st.refused = st.result.parent.refused;
  // and every type this file cannot have at all (a property from a CIF, a module from a FREQ run): the
  // gate of Calculation › Regular / Properties Calculations, from the same table (setup/schema calc_groups)
  const groups = (schema.calc_groups && schema.calc_groups.groups) || [];
  const refused = {}, gi = gateInfo(d);
  for (const g of groups) for (const t of g.types) { const why = M.calcBlocked(schema.calc_groups, t.calc, d, gi); if (why) refused[t.calc] = why; }
  Object.assign(refused, st.refused || {});
  // the reason a screen reader reads: visually hidden text after the group, named by aria-describedby
  const whyId = (t) => `su-why-${t.replace(/[^A-Za-z0-9]/g, "_")}`;
  const why = Object.entries(refused).map(([t, r]) => `<span class="sr-only" id="${whyId(t)}">${esc(r)}</span>`).join("");
  // each group numbered as its CLI menu (opt2d12's 1-8, opt2d3's 1-7), the number before the name
  const btn = (t, prop) => `<button role="radio" aria-checked="${t.calc === st.calc}" data-calc="${esc(t.calc)}" class="${prop ? "prop" : ""}${refused[t.calc] ? " refused" : ""}"` +
    (t.n ? ` data-n="${t.n}"` : "") +
    (refused[t.calc] ? ` aria-disabled="true" title="${esc(refused[t.calc])}" aria-describedby="${whyId(t.calc)}"`
      : MOD.isModule(t.calc) ? ` title="${esc(MOD.MODULES[t.calc].title)}"` : ` title="${esc(t.label)}"`) +
    `>${esc(calcText(t.calc))}</button>`;
  // two groups as the Calculation menu has them, in rows of three equal segments: the runs (opt2d12, and
  // Phonopy's displaced supercells) above the properties of a run's wavefunction (opt2d3)
  const TITLE = { regular: "A new run from this file (mace convert or mace opt2d12; ELASTIC ... PHONOPY: mace opt2d12 --calc-type)",
    properties: "Properties from a finished run's wavefunction (mace opt2d3)" };
  const row = (types, g) => `<div class="su-calc-row" title="${esc(TITLE[g.key] || g.cli)}">${types.map((t) => btn(t, g.key === "properties")).join("")}</div>`;
  return `<div class="su-calc grouped" role="radiogroup" aria-label="Calculation type">` + groups.map((g) => {
    let html = `<div class="su-calc-cap" role="presentation" data-group="${esc(g.key)}">${esc(g.label)} <span>${esc(g.cli)}</span></div>`;
    for (let k = 0; k < g.types.length; k += 3) html += row(g.types.slice(k, k + 3), g);
    return html;
  }).join("") + "</div>" + why;
}

/** A calculation type's name on CRYSTAL's grid buttons (CHG+POT, a module's own label). */
const calcText = (c) => (c === "CHARGE+POTENTIAL" ? "CHG+POT" : MOD.isModule(c) ? MOD.MODULES[c].label : c);

/** Pick calculation type c: the CLI mode that writes it, the settings that still apply, one undo step. */
function choose(d, st, c) {
  const was = st.calc, mode0 = st.mode;
  st.calc = c;
  if (st.mode !== "cif2d12") st.mode = M.followMode(c, schema.calc_types);
  const mode1 = st.mode, dropped = [];
  // The answers are an answer script over the CLI's questions (gui/setup.py answer_rules): another mode starts
  // fresh. Otherwise a field's answer stays when the schema asks that field in this mode and calculation, and a
  // patch when its entry applies here and it is not a spin-orbit key (CRYSTAL23 refuses a spin-orbit
  // optimization); an Other questions answer (q:<question>) matches any prompt, so it goes. The calculation's
  // own answer (calc_type) is this click.
  if (mode1 !== mode0) { st.answers = {}; st.patches = {}; }
  else {
    const asks = (e) => !!e && (e.modes || []).includes(mode1) && (!e.calcs || e.calcs.includes(c));
    const answers = {}, patches = {};
    let other = 0, soc = false;
    for (const [k, v] of Object.entries(st.answers)) {
      if (k.startsWith("q:")) { other += 1; continue; }
      if (k === "calc_type") continue;
      // Magnetic order's rows (setup.py magnetic_fields, not in the schema) apply to every calculation of a new deck
      if (k.startsWith("magnetic.")) { answers[k] = v; continue; }
      const f = (schema.fields || []).find((x) => x.id === k);
      if (asks(f)) answers[k] = v; else dropped.push(f ? f.label : k);
    }
    for (const [k, v] of Object.entries(st.patches)) {
      const p = (schema.patch_fields || {})[k];
      if (p && p.kind === "soc") soc = true;
      else if (asks(p)) patches[k] = v;
      else dropped.push(p && p.label ? p.label : k);
    }
    if (soc) dropped.push("Spin-orbit coupling");
    if (other) dropped.push(`${other} answer${other === 1 ? "" : "s"} under Other questions`);
    st.answers = answers; st.patches = patches;
  }
  st.hand = null; st.result = null;
  M.record(st, `Calculation ${was} → ${c}`);
  persist(d, st);
  schedule(d, null, 0);
  if (dropped.length) {
    const more = dropped.length > 4 ? ` and ${dropped.length - 4} more` : "";
    S.toast(`Reset for ${calcText(c)}: ${dropped.slice(0, 4).join(", ")}${more}.`, "info", { label: "Undo", run: () => api.undo() });
  }
}

function step2(d, st) {
  const s = el(`<section class="su-step" aria-label="Settings"><h3 id="su-s2"><span class="num">2</span>Settings</h3></section>`);
  s.insertAdjacentHTML("beforeend", calcSegment(d, st));
  const r = st.result;
  const blocked = guardFor(d, st);
  if (!r) {
    s.appendChild(el(`<div class="su-loading" aria-live="polite"><span class="spinner"></span><span>${blocked ? "Choose which geometry the deck uses" : `Asking ${esc(M.MODES[st.mode])} for its defaults…`}</span></div>`));
    return s;
  }
  if (r.save_blocked) {
    s.appendChild(el(`<div class="su-refused" role="alert">${icon("circle-alert")}<p>${esc(r.save_blocked)}</p></div>`));
  }
  // a run with no form (a hand-written settings file) shows the deck's k-point mesh read-only; with a form, the
  // k-point mesh row says it (decorate)
  if (st.mode === "cif2d12" && r.shrink && !(r.form || []).some((f) => f.id === "k_mesh")) {
    s.appendChild(el(`<div class="su-ro"><span class="su-ro-l">k-point mesh</span><span class="su-ro-v mono">SHRINK ${esc(r.shrink)}</span>
      <span class="su-ro-h">the deck's mesh: the settings file's k_points_for_all_files, else auto from the cell</span></div>`));
  }
  const host = el(`<div class="su-form su-cry-form"></div>`);
  s.appendChild(host);
  cryForm(d, st, host, "settings");
  if (st.mode === "opt2d3" && schema.static_kpath && (r.form || []).some((f) => f.section === "BAND")) s.appendChild(staticKpathRow(st));
  const collapsed = new Set(profile.ui("setupCollapsed", []) || []);
  if (st.mode === "opt2d3" && st.calc === "BAND" && r.kpath) s.appendChild(kpathSection(d, st, r.kpath, collapsed));
  s.appendChild(advanced(d, st));
  return s;
}

/** --static-kpath: SeeK-path's path is the default; this writes the space group's static table path instead
 * (the CLI's own refusal, without the seekpath package, names this switch). */
function staticKpathRow(st) {
  const sk = schema.static_kpath, on = !!(st.flags && st.flags.static_kpath);
  return el(`<div class="su-row${on ? " changed" : ""}" data-static-row="1">
    <label for="su-static-kpath" class="su-l" id="su-static-kpath-l">${esc(sk.label)}</label>
    <div class="su-ctl"><span class="su-switch"><input type="checkbox" role="switch" id="su-static-kpath" data-static="1" aria-checked="${on}"
      aria-labelledby="su-static-kpath-l" aria-describedby="su-static-kpath-h"${on ? " checked" : ""}><span aria-hidden="true">${on ? "Yes" : "No"}</span></span></div>
    <div class="su-meta"><code class="cf-switch">${esc(sk.switch)}</code></div>${helpLine("su-static-kpath-h", sk.hint)}</div>`);
}

/** The k-path to compute (opt2d3 BAND): the editor of the band plot, on the path the deck computes.
 * An edit is the band_path key of the settings file (what opt2d3's own prompt writes). */
function kpathSection(d, st, kp, collapsed) {
  const open = !collapsed.has("k-path");
  const edited = "band_path" in st.patches;
  const sec = el(`<div class="su-sec${open ? "" : " collapsed"}" data-sec="k-path">
    <button class="su-sec-h" aria-expanded="${open}">${icon("chevron-down")}<span>k-path</span>
    <span class="su-count">${edited ? "edited" : ""}</span></button><div class="su-rows su-kpath"></div></div>`);
  if (!st.bz || st.bzFor !== d.path) {
    if (st.bz) st.bz.destroy();
    st.bzFor = d.path;
    st.bz = createBZ({ api: S.api, path: d.path, pickable: true, onHover: (i) => KE.hoverFromBZ("setup", i),
      onSelect: (i) => KE.selectFromBZ("setup", i), onPick: (lab, p) => KE.pickFromBZ("setup", lab, p) });
  }
  KE.render(sec.querySelector(".su-kpath"), { id: "setup", mode: "calc", heading: false, computed: kp.computed, dimensionality: kp.dimensionality || 3, bz: open ? st.bz : null, segs: edited ? st.patches.band_path : null,
    icon, serverErrors: edited ? kp.errors : [], serverWarnings: edited ? kp.warnings : [],
    onChange: (segs, label) => {
      const before = M.snapshot(st, "");
      // points of the computed path by label, as opt2d3's prompt saves them (the file then fits any
      // material an automatic path fits); points you added keep their coordinates
      const known = K.points(kp.computed);
      const strip = (g) => Object.fromEntries(Object.entries(g).filter(([k, v]) => !(k.startsWith("k_") && known[K.canonical(g[k.slice(2)])]
        && known[K.canonical(g[k.slice(2)])].every((x, n) => Math.abs(x - v[n]) < 1e-6))));
      if (segs) st.patches.band_path = segs.map(strip); else delete st.patches.band_path;
      M.record(st, label);
      persist(d, st);
      schedule(d);
      return before;
    } });
  return sec;
}

/** The CLI's SOC warnings and refusal (problems on field "soc"), and its "SOC deck:" lines, verbatim. */
function socNotes(st, r, soc) {
  const probs = (r.problems || []).filter((p) => p.field === "soc");
  const changes = soc.changes || [];
  if (!probs.length && !changes.length) return null;
  const box = el(`<div class="su-soc-notes" id="su-soc-notes"></div>`);
  for (const p of probs) {
    box.appendChild(p.severity === "error"
      ? el(`<div class="su-refused su-soc-refusal">${icon("circle-alert")}<p>${esc(p.message)}</p></div>`)
      : el(`<p class="su-warnline su-soc-warn">${icon("triangle-alert")}<span>${esc(p.message)}</span></p>`));
  }
  if (changes.length) {
    box.appendChild(el(`<div class="su-soc-changes"><h4 id="su-soc-changes-h">What the CLI changed</h4>
      <ul class="mono" aria-labelledby="su-soc-changes-h">${changes.map((c) => `<li>${esc(c)}</li>`).join("")}</ul></div>`));
  }
  return box;
}

/** A row's help line under its default line, the width of the control (QE's .sf-meta; .su-ro-h places it in the
 * control's column); kept empty and hidden when there is nothing to say, so aria-describedby always names it. */
function helpLine(hid, text) {
  return `<span class="su-h su-ro-h sf-meta" id="${hid}"${text ? "" : " hidden"}>${esc(text || "")}</span>`;
}

/** Choose… beside the basis set when it is a folder of your own (option 3): another folder of the served folder. */
function basisChoose(f) {
  const o = (f.options || []).find((x) => x.custom);
  return o && o.head === f.value ? `<button type="button" class="tb-btn-text sm" data-act="basisPick" aria-label="Choose another basis folder">Choose…</button>` : "";
}

/** The basis set's element coverage (the CLI's own tables): "def2-mSVP has no Pb". */
function coverage(d, f) {
  const s = S.structureOf(d);
  const cov = (schema.basis_coverage || {})[f.value];
  if (!s || !cov) return "";
  const missing = [...new Set(s.numbers.map((z) => z % 100 || z))].filter((z) => !cov.includes(z));
  if (!missing.length) return `<span class="su-cover ok" title="${esc(f.value)} covers every element here">${icon("check")}</span>`;
  const names = missing.map((z) => (s.symbols[s.numbers.findIndex((n) => (n % 100 || n) === z)] || z)).join(", ");
  return `<span class="su-cover bad" title="${esc(f.value)} has no ${esc(names)}" role="img" aria-label="${esc(f.value)} has no ${esc(names)}">${icon("triangle-alert")}</span>`;
}

function advanced(d, st) {
  const r = st.result;
  const open = !!st.advancedOpen;
  const sec = el(`<div class="su-sec${open ? "" : " collapsed"}" data-sec="Advanced">
    <button class="su-sec-h" aria-expanded="${open}">${icon("chevron-down")}<span>Options file (JSON)</span>
    <span class="su-count">${st.hand !== null ? "hand-edited" : ""}</span></button><div class="su-rows"></div></div>`);
  const host = sec.querySelector(".su-rows");
  if (open) {
    host.appendChild(el(`<p class="su-h">The file the CLI saved (${esc(r && r.json_rel || "")}). Edit it by hand to set what the form has no field for; it is sent as you wrote it.</p>`));
    const ta = el(`<textarea id="su-json" class="mono" spellcheck="false" rows="14" aria-label="Settings JSON"></textarea>`);
    ta.value = st.hand !== null ? st.hand : (st.jsonText || "");
    host.appendChild(ta);
    host.appendChild(el(`<div class="su-json-acts"><button class="tb-btn-text" data-act="applyJson">Use This JSON</button>
      <span class="su-json-state muted small" id="su-json-state">${st.hand !== null ? "Hand-edited: the form's changes replace it" : "As the CLI saved it"}</span></div>`));
    if (r && r.defaults_json && r.json_text && r.defaults_json !== r.json_text) {
      const dl = M.diffLines(r.defaults_json, r.json_text).filter((x) => x.op !== " ");
      host.appendChild(el(`<details class="su-diff"><summary>${dl.length} line${dl.length === 1 ? "" : "s"} differ from the ${st.mode === "opt2d12" ? "parent's" : "defaults'"} file</summary>
        <pre class="mono">${dl.map((x) => `<span class="${x.op === "+" ? "add" : "del"}">${esc(x.op + " " + x.text)}</span>`).join("\n")}</pre></details>`));
    }
  }
  return sec;
}

function step3(d, st) {
  const r = st.result;
  const open = !!st.saveOpen || !!st.saved;
  // "3 Save" as every code's pane (REV-b nit 40); the step also saves the JSON for the CLI, which its help says
  const s = el(`<section class="su-step${open ? "" : " folded"}" aria-label="Save"><h3 id="su-s3" title="Write Input writes the deck and the JSON for the CLI; Save Settings JSON… the JSON only"><span class="num">3</span>Save</h3></section>`);
  if (!open) return s;
  s.appendChild(el(`<p class="su-h">Write Input writes the deck and the JSON for the CLI (the command below reads it); Save Settings JSON… saves the JSON only.</p>`));
  const mo = M.modeOf(d, info(d));
  if (mo.source === "session") {
    s.appendChild(el(`<div class="su-empty"><p>Save the structure as CIF first: the command reads a file in the folder.</p>
      <button class="tb-btn-text primary" data-act="saveAsCif">${icon("save")}<span>Save As CIF…</span></button></div>`));
    return s;
  }
  if (r && r.save_blocked) { s.appendChild(el(`<p class="su-note">${icon("info")}<span>${esc(r.save_blocked)}</span></p>`)); return s; }
  const layout = st.layout || (st.mode === "cif2d12" ? "own" : "beside");
  const others = st.mode === "cif2d12" ? S.cifCount(d.path) - 1 : 0;
  // another structure's files hold setup/<stem>/ (the server's own_folder): what Save writes there carries that
  // folder's name (setup/NiO_B/ -> NiO_B), the settings file and the deck the command writes alike
  const srcStem = d.path.split("/").pop().replace(/\.cif$/i, "");
  const ownRun = st.mode === "cif2d12" && r && r.own_folder ? r.own_folder.replace(/\/+$/, "").split("/").pop() : null;
  if (st.mode === "cif2d12") {
    const dir = d.path.includes("/") ? d.path.slice(0, d.path.lastIndexOf("/") + 1) : "./";
    const stem = d.path.split("/").pop().replace(/\.cif$/i, "");
    // the folder it will write: setup/<stem>/, or this CIF's own when that one holds another CIF's files (the server's)
    const own = (r && r.own_folder) || `setup/${stem}/`;
    // the target before anything is written (U-015): each place names where the files go
    s.appendChild(el(`<div class="su-layout" role="radiogroup" aria-label="Where the settings go">
      <label class="su-radio"><input type="radio" name="su-layout" value="own"${layout === "own" ? " checked" : ""}><span><b>Own folder: ${esc(own)}</b><br><span class="muted small">a copy of the CIF and its settings</span></span></label>
      <label class="su-radio"><input type="radio" name="su-layout" value="inplace"${layout === "inplace" ? " checked" : ""}><span><b>In place: beside ${esc(d.path.split("/").pop())}</b>${others > 0 ? `<br><span class="muted small">converts all ${others + 1} CIFs in ${esc(dir)}</span>` : ""}</span></label></div>`));
  } else {
    // a follow-up of a run has no choice: its files are written beside its parent
    s.appendChild(el(`<p class="su-target">${icon("folder")}<span>Files go beside ${esc(d.path.split("/").pop())}</span></p>`));
  }
  const def = st.mode === "cif2d12" ? `${(layout === "own" && ownRun) || srcStem}_options.json`
    : st.mode === "opt2d12" ? `${d.path.split("/").pop().replace(/\.[^.]+$/, "")}_${st.calc}_options.json`
      : `${d.path.split("/").pop().replace(/\.[^.]+$/, "")}_${st.calc.replace("+", "_")}_d3.json`;
  const pref = S.setting("optionsFileName");
  // the file name: its label, then the field at the row's width (U-036 b)
  s.appendChild(el(`<div class="su-saverow"><label for="su-name" class="su-l">File</label><input id="su-name" class="mono" value="${esc(st.saveName || (pref && pref !== "gui_options.json" ? pref : def))}" spellcheck="false"></div>`));
  // Save Settings JSON… writes the settings file only; the decks are the footer's Write Input (it runs the command)
  s.appendChild(el(`<div class="su-saveacts"><button class="tb-btn-text" data-act="save"${!r || !r.json_text ? " disabled" : ""}>${icon("save")}<span>Save Settings JSON…</span><kbd>${esc(S.shortcut("calc.saveJson"))}</kbd></button>
    <label class="su-check"><input type="checkbox" id="su-over"${st.overwrite ? " checked" : ""}> Overwrite</label></div>`));
  if (f9Live(st)) {
    // the run is still going: its .f9 is copied when it ends (PLAN_analysis C18.7); Write Input waits (paintFooter)
    s.appendChild(el(`<p class="su-warnline">${icon("triangle-alert")}<span>${esc(F9_LIVE)}</span></p>`));
  }
  if (st.saved) {
    const sv = st.saved;
    const ownDeck = ownRun && sv.layout === "own" && r.deck_name && r.deck_name.startsWith(srcStem + "_");
    const deck = ownDeck ? ownRun + r.deck_name.slice(srcStem.length) : r && r.deck_name;
    s.appendChild(el(`<div class="su-saved" role="status">${icon("circle-check")}<div class="su-saved-b">
      <div class="su-saved-path"><span class="mono">${esc(sv.json)}</span>${sv.stale ? '<span class="su-badge changed">settings changed since</span>' : ""}</div>
      ${sv.line ? `<div class="muted small" data-part="own-line">${esc(sv.line)}</div>` : ""}
      <div class="su-cmd"><code class="mono" id="su-cmd">${esc(sv.command)}</code><button class="icon-btn sm" data-act="copyCmd" aria-label="Copy command">${icon("copy")}</button></div>
      ${sv.written && sv.written.length ? `<div class="muted small">Wrote ${sv.written.map(esc).join(", ")}</div>` : ""}
      ${st.mode === "opt2d3" && r && r.f9 && sv.written && sv.written.some((x) => /\.d3$/.test(x)) ? `<div class="muted small">Copied ${esc(r.f9.name)} (${esc(mb(r.f9.bytes))}) to ${esc(sv.written.find((x) => /\.d3$/.test(x)).replace(/\.d3$/, ".f9"))}</div>` : ""}
      ${sv.backups && sv.backups.length ? `<div class="muted small">Kept the old ${sv.backups.length === 1 ? "deck" : "decks"} as ${sv.backups.map(esc).join(", ")}</div>` : ""}
      ${sv.warning ? `<div class="su-warnline">${icon("triangle-alert")}<span>${esc(sv.warning)}</span></div>` : ""}
      <div class="muted small">then: <code class="mono">mace submit ${esc((sv.written && sv.written[0]) || deck || "<deck>")}</code></div>
      <div class="su-saved-acts"><button class="tb-btn-text" data-act="reveal">${icon("files")}<span>Reveal in Explorer</span></button>${
        sv.written && sv.written.some((x) => /\.(d12|d3)$/.test(x)) ? `<button class="tb-btn-text" data-act="submitDecks">${icon("play")}<span>Submit…</span></button>` : ""}</div></div></div>`));
  }
  return s;
}

function mb(n) { return n >= 2 ** 20 ? `${(n / 2 ** 20).toFixed(0)} MB` : n >= 1024 ? `${(n / 1024).toFixed(0)} KB` : `${n} B`; }

/* The footer in two rows (FIX-W20 D ruling (3)): the launch row (Preview, Write Input, Run on This Node…, Submit…,
 * every code's row and order, round 70 Q3 a), then the state line with Batch Prepare + Submit… and Live at its end;
 * in a narrow inspector the shortcut is the Preview button's tooltip, not a key cap (setup.css). The one footer of
 * every code (schema_form.js launchFooter, U-022): another code's pane draws it with its own actions. */
function footer(d, st) {
  const f = el(SF.launchFooter({ hooks: SF.FOOT_CRYSTAL, live: S.setting("setupAutoPreview") !== false, acts: [
    { id: "preview", label: "Preview", icon: "file-text", primary: true, kbd: S.shortcut("calc.preview"), attrs: ' data-cmd-hint="calc.preview"' },
    { id: "writeNow", label: "Write Input", icon: "save", title: WRITE_TIP },
    { id: "runNow", label: "Run on This Node…", icon: "terminal", title: RUN_TIP },
    { id: "submitNow", label: "Submit…", icon: "play", title: SUBMIT_TIP },
    { id: "batchNow", label: "Batch Prepare + Submit…", icon: "list-checks", then: true, title: BATCH_TIP }] }, icon));
  setTimeout(paintFooter, 0);
  return f;
}

/** The last preview of these settings wrote no deck (the CLI refused, e.g. a SOC deck it does not write): the footer
 * and the SOC section's box say the same thing (FIX-W20 D ruling (3)). */
const noDeck = (st) => !!(st && st.result && st.result.json_sha256 && st.previewSha === st.result.json_sha256 && !st.stale && !st.result.deck);

const NEED_REFERENCE = "Choose the reference structure's output first";
const WRITE_TIP = "Write this deck now: the settings file and the deck, in the folder";
const RUN_TIP = "Write this deck, then open Run on This Node on it (mace run, previewed first): you confirm there before anything runs";
const SUBMIT_TIP = "Write this deck, then open Submit on it: you confirm there before anything is submitted";
const BATCH_TIP = "Batch Setup on this folder: these settings for every file like this one, written, then Submit";
// the reasons the footer's buttons are grayed while there is no deck to write yet
const WAIT_PREVIEW = "Wait for the deck preview to finish.";
const PREVIEW_FAILED = "The deck preview failed: its reason is on the line below.";
const NO_DECK_YET = "There is no deck to write yet.";
/** A properties parent still running: its wavefunction is copied when it ends, so Write Input waits (C18.7). */
const F9_LIVE = "The run is still going; its wavefunction (.f9) is copied when the run ends.";
const f9Live = (st) => !!(st && st.mode === "opt2d3" && st.result && st.result.f9 && st.result.f9.live);

function paintFooter() {
  const box = root && root.querySelector("#su-state");
  if (!box) return;
  const d = subject, st = stateFor(d);
  if (!st) { box.innerHTML = ""; return; }
  const g = guardFor(d, st);
  const pv = root.querySelector('[data-act="preview"]'), sv = root.querySelector('[data-act="writeNow"]');
  const GEOMETRY = "Choose which geometry the deck uses";
  // a grayed button's reason is its tooltip and its description (SF.grayWhy); an enabled one keeps its own tooltip
  const set = (b, off, why, title) => { if (b) { b.disabled = off; SF.grayWhy(b, off ? why : "", title); } };
  // why the deck is not there to write, run or submit yet: the preview at work, or one that failed
  const waiting = st.busy ? WAIT_PREVIEW : !st.result ? (st.error ? PREVIEW_FAILED : WAIT_PREVIEW) : "";
  set(pv, !!g, GEOMETRY, `Preview the deck (${S.shortcut("calc.preview")})`);
  // SPOLBP before its reference is chosen (U-027): nothing to write yet, and Write Input says what to do first
  const need = st.result && st.result.needs_input === "reference" ? NEED_REFERENCE : "";
  if (sv) {
    const off = !!g || !st.result || !!(st.result && st.result.save_blocked) || f9Live(st);
    set(sv, off, g ? GEOMETRY : need || (st.result && st.result.save_blocked) || (f9Live(st) ? F9_LIVE : waiting), WRITE_TIP);
  }
  const sn = root.querySelector('[data-act="submitNow"]'), bn = root.querySelector('[data-act="batchNow"]');
  const rn = root.querySelector('[data-act="runNow"]');
  for (const b of [sn, rn]) {
    if (!b) continue;
    const off = !!g || !st.result || !st.result.json_text || !!st.result.save_blocked || !!st.busy;
    set(b, off, g ? GEOMETRY : waiting || (st.result && st.result.save_blocked) || NO_DECK_YET, b === sn ? SUBMIT_TIP : RUN_TIP);
  }
  if (bn) set(bn, !!g || !st.result || !!st.busy, g ? GEOMETRY : waiting, BATCH_TIP);
  let html;
  if (g) html = `<span class="warn">${icon("triangle-alert")}Choose which geometry the deck uses</span>`;
  else if (st.busy) {
    const pct = Math.round((st.busy.progress || 0) * 100);
    html = `<span class="spinner sm"></span><span class="su-busy-t">${esc(st.busy.message || "Running")}</span>` +
      `<span class="st-task-bar" role="progressbar" aria-label="Deck preview" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100"><span style="width:${pct}%"></span></span>` +
      (st.busy.id ? `<button class="su-cancel" data-act="cancel">Cancel</button>` : "");
  } else if (st.error) html = `<span class="bad" title="${esc(st.error)}">${icon("circle-alert")}${esc(st.error.split("\n")[0].length > 160 ? `${st.error.split("\n")[0].slice(0, 159)}…` : st.error.split("\n")[0])}</span>`;   // U7-EH-3: the whole error is the tooltip
  else if (need) html = `<span>${icon("info")}No deck yet</span>`;
  // a deck that was written but may not be saved yet (Magnetic order: "Tick at least one ordering.", no ordering fits
  // this cell): what Write Input waits for; no deck: the CLI refused, its reason is the button's title and Problems
  else if (st.result && st.result.save_blocked && st.result.deck) html = `<span class="warn" title="${esc(st.result.save_blocked)}">${icon("info")}${esc(st.result.save_blocked)}</span>`;
  else if (st.result && (st.result.save_blocked || noDeck(st))) {
    // the CLI's reason after it (its last line, as Problems shows it), whole in the tooltip
    const why = String(st.result.save_blocked || st.result.refused_line || st.result.refused || "").trim().split("\n").pop().trim()
      .replace(/^\[(?:ERROR|WARN|WARNING)\]\s*/, "");          // the plain terminal's tag is not the sentence
    const text = why ? `The CLI wrote no deck: ${why}` : "The CLI wrote no deck";
    html = `<span class="bad" title="${esc(text)}">${icon("circle-alert")}${esc(text)}</span>`;
  }
  else if (st.result && st.previewSha === st.result.json_sha256 && !st.stale) html = `<span class="ok">${icon("circle-check")}Deck matches these settings</span>`;
  else if (st.result) html = `<span class="warn">${icon("circle-dot")}Preview is out of date</span>`;
  else html = "";
  box.innerHTML = html;
}

/* ---------------------------------------------------------------- events */
/* A section's open or shut state, as remembered in the profile (ui.setupCollapsed):
 * "Other questions" starts shut, so it is remembered when open (__other_open). */
function rememberSection(c, name, open) {
  if (name === CF.SECTION) { if (open) { c.add("__charge_open"); c.delete(name); } else { c.delete("__charge_open"); c.add(name); } return; }
  if (name === "Other questions") { if (open) { c.add("__other_open"); c.delete(name); } else c.delete("__other_open"); }
  else if (open) c.delete(name); else c.add(name);
}

function onClick(e) {
  const d = subject, st = stateFor(d);
  const t = e.target;
  // a section's Basic / Advanced switch, or its "N more in Advanced" (the state is the profile's ui.setupTier)
  const tierBtn = t.closest(".su-tier [data-su-tier], [data-su-more]");
  if (tierBtn && !tierBtn.closest(".su-form, .sf-form")) {
    // the segment names its section; a "N more in Advanced" row is inside it (step 1's Structure rows too)
    const seg = tierBtn.closest("[data-su-tier-sec]"), box = tierBtn.closest(".su-sec, .su-s1-rows");
    const name = seg ? seg.dataset.suTierSec : box && box.dataset.sec;
    if (name) { TIER.setTier(TIER_CODE, name, tierBtn.matches("[data-su-more]") ? "advanced" : tierBtn.dataset.suTier); render(); }
    return;
  }
  const sec = t.closest(".su-sec-h");
  if (sec) {
    const box = sec.closest(".su-sec"), name = box.dataset.sec;
    const nowOpen = box.classList.contains("collapsed");
    // Alt- or Shift-click opens or shuts every section the way this one goes
    if (e.altKey || e.shiftKey) { api.setAllSections(nowOpen); return; }
    if (name === "Advanced") { st.advancedOpen = !st.advancedOpen; render(); return; }
    const c = new Set(profile.ui("setupCollapsed", []) || []);
    rememberSection(c, name, nowOpen);
    profile.setUi("setupCollapsed", [...c]);
    box.classList.toggle("collapsed", !nowOpen);
    sec.setAttribute("aria-expanded", String(nowOpen));
    return;
  }
  const calc = t.closest("[data-calc]");
  if (calc && st) {
    const c = calc.dataset.calc;
    if (c === st.calc || calc.getAttribute("aria-disabled") === "true") return;
    // the chosen cell takes the focus (a click does not focus a button in every browser): each re-render keeps it
    // there, and no ring is left on the cell chosen before (U-021)
    calc.focus({ preventScroll: true });
    choose(d, st, c);
    return;
  }
  const socUse = t.closest("[data-soc-use]");
  if (socUse && st && st.result) {
    const base = (st.result.soc || {}).base || {};
    const was = M.socValue(st, base, "smear");
    M.socSet(st, base, "smear", schema.soc.metal_smear);
    M.record(st, `SMEAR ${was ?? "none"} → ${schema.soc.metal_smear}`);
    persist(d, st);
    schedule(d);
    return;
  }
  const act = t.closest("[data-act]");
  if (!act) return;
  const a = act.dataset.act;
  if (a === "expandAll" || a === "collapseAll") api.setAllSections(a === "expandAll");
  else if (a === "preview") api.preview(true);
  else if (a === "cancel" && st.busy && st.busy.id) S.cancelTask(st.busy.id);
  else if (a === "saveOpen") { st.saveOpen = true; render(); const n = root.querySelector("#su-name"); if (n) n.focus(); }
  else if (a === "save") api.save();
  else if (a === "copyCmd") api.copyCli();
  else if (a === "reveal" && st.saved) S.reveal(st.saved.json);
  else if (a === "submitDecks" && st.saved) S.run("calc.submit", { paths: (st.saved.written || []).filter((x) => /\.(d12|d3)$/.test(x)) });
  else if (a === "submitNow") api.submitDeck();
  else if (a === "runNow") api.submitDeck("calc.runHere");
  else if (a === "writeNow") api.writeDeck();
  else if (a === "batchNow") api.batchFrom();
  else if (a === "basisPick" && st && st.result) { const f = (st.result.form || []).find((x) => x.id === "basis_set"); if (f) pickBasisFolder(d, st, f); }
  else if (a === "guardParent") { st.guard = "parent"; st.guardFor = guardSig(d); S.showParentGeometry(d); persist(d, st); render(); schedule(d, null, 0); }
  else if (a === "guardCif" || a === "saveAsCif") S.saveAsCifForSetup(d);
  else if (a === "applyJson") {
    const ta = root.querySelector("#su-json");
    try { JSON.parse(ta.value); } catch (x) { S.toast(`Not valid JSON: ${x.message}`, "error"); return; }
    bulk(d, "Edit the settings file by hand", (s) => { s.hand = ta.value; });
  } else if (a === "chargeOn" || a === "chargeOff") {
    const meta = d.meta || (S.structureOf(d) || {}).doc_meta || {};
    bulk(d, a === "chargeOn" ? `Net charge ${meta.hints.charge}` : "Net charge from the defect builder removed",
      (s) => { s.flags = CF.withValue(s.flags, "net_charge", a === "chargeOn" ? meta.hints.charge : undefined); },
      a === "chargeOn" ? `Applied the net charge ${meta.hints.charge}` : null);
  } else if (act.dataset.cmd) S.run(act.dataset.cmd);
}

function onChange(e) {
  const d = subject, st = stateFor(d);
  const t = e.target;
  if (t.dataset && t.dataset.code && st && codes) { codePick(d, st, t); return; }
  if (t.closest && t.closest(".su-form")) return;      // the generic form reports its own changes
  if (t.id === "su-auto") { S.set("setupAutoPreview", t.checked); if (t.checked && st && st.stale) schedule(d, true, 0); return; }
  if (t.name === "su-layout") { st.layout = t.value; persist(d, st); render(); return; }
  if (t.id === "su-name") { st.saveName = t.value.trim(); return; }
  if (t.id === "su-over") { st.overwrite = t.checked; return; }
  if (t.dataset && t.dataset.static && st) {
    bulk(d, t.checked ? `${schema.static_kpath.switch} on` : `${schema.static_kpath.switch} off`, (s) => {
      s.flags = { ...(s.flags || {}) };
      if (t.checked) s.flags.static_kpath = true; else delete s.flags.static_kpath;
    });
    return;
  }
}

/** Q5 (a): option 3 of the basis set, your own basis folder. The palette's pick list (as schema_form.js's Choose…)
 * over the served folder's folders that hold numbered basis files (setup/run's basis_folders, listed by the server
 * inside the served folder only); the pick is the answer, "<folder>/", which the server hands to the CLI as its
 * custom folder. */
function pickBasisFolder(d, st, f) {
  const folders = (st.result && st.result.basis_folders) || [];
  const cur = f.id in st.answers ? String(st.answers[f.id]) : "";
  import("../palette.js").then((P) => P.openPick({ title: "Choose a basis folder",
    placeholder: folders.length ? "A folder inside the served folder (elsewhere: copy it here or use mace convert)"
      : "No folder with numbered basis files in the served folder: copy one here or use mace convert",
    items: folders.map((x) => ({ label: x, current: x === cur, run: () => edit(d, f, x) })) }));
}

function onKey(e) {
  const mod = e.ctrlKey || e.metaKey;
  const inText = ["INPUT", "TEXTAREA"].includes(e.target.tagName) && !["checkbox", "radio"].includes(e.target.type);
  if (mod && !e.altKey && e.key.toLowerCase() === "z" && !inText) {
    e.preventDefault(); e.stopPropagation();
    if (e.target.closest && e.target.closest(".su-kpath")) KE.keepFocus("setup");
    if (e.shiftKey) api.redo(); else api.undo();
  } else if (e.key === "Escape" && !e.defaultPrevented) {
    S.focusRegion("viewport");
  } else if (e.target.matches && e.target.matches("[data-calc]") && ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(e.key)) {
    // the calculation types: one radio group, arrows move along it (Enter or Space picks, as a click: each pick is a CLI run)
    const all = [...root.querySelectorAll("[data-calc]")], i = all.indexOf(e.target);
    const j = e.key === "Home" ? 0 : e.key === "End" ? all.length - 1 : i + (["ArrowLeft", "ArrowUp"].includes(e.key) ? -1 : 1);
    if (all[(j + all.length) % all.length]) { e.preventDefault(); all[(j + all.length) % all.length].focus(); }
  }
}

function focusField(id) {
  if (!root) return;
  // the Spin-orbit ECP's problems name its route ("route"): its list
  const key = id === "route" ? "soc_ecp" : id;
  let r = root.querySelector(`.sf-field[data-key="${CSS.escape(key)}"]`);
  // a problem on Spin-orbit coupling where the section has no field (its note): the section
  const box = r ? r.closest(".sf-sec") : key === "soc" || (schema.soc && (schema.soc.keys || []).includes(key)) ? root.querySelector('.sf-sec[data-sec="soc"]') : null;
  if (!box) return;
  if (box.classList.contains("su-folded")) { const b = box.querySelector(".su-fold"); if (b) b.click(); }
  if (r && r.offsetParent === null && box.dataset.suTier === "basic" && r.matches('[data-sf-tier="advanced"]')) {
    // an Advanced row a problem names: its section shows Advanced first
    TIER.setTier(TIER_CODE, box.dataset.sec, "advanced");
    render();
    r = root.querySelector(`.sf-field[data-key="${CSS.escape(key)}"]`);
    if (!r) return;
  }
  (r || box).scrollIntoView({ block: "nearest" });
  const c = r ? r.querySelector("[data-part]") : box.querySelector("button, input:not([disabled])");
  if (c) c.focus();
}

/** Preview, Save, Submit and Batch are opt2d12's: 4-7 and Phonopy write with their own button. */
function moduleOnly(st) {
  if (!st || !MOD.isModule(st.calc)) return false;
  const m = MOD.MODULES[st.calc];
  S.toast(`${m.label} writes its ${st.calc === "PHONOPY" ? "decks" : "deck"} with ${m.cmd}: use the button in step 3`, "info");
  const b = root && root.querySelector('[data-mact="write"]');
  if (b) b.focus();
  return true;
}

/** Another code is picked (st.code is null for the default code): Preview, Save, Submit, Batch, Preflight and
 * Copy CLI run CRYSTAL's CLI, so they do nothing; the code pane's own launch row (code_switch.js) acts. */
function nonDefaultCode(st) {
  return !!(st && st.code && !(codes && st.code.name === codes.default));
}

/* ---------------------------------------------------------------- the API the shell uses */
const api = {
  openWithCode,
  /** Expand or collapse every section of the pane: the form's sections (Charged system among them), and "Options file
   * (JSON)" (U-011), CRYSTAL's and another code's. */
  setAllSections(open) {
    if (!root || !root.isConnected) return;
    const c = new Set(profile.ui("setupCollapsed", []) || []);
    // another code's sections (foldSections): "<code>|<section id>" entries
    const code = ((stateFor(subject) || {}).code || {}).name || TIER_CODE;
    for (const box of root.querySelectorAll(".sf-sec[data-sec]")) {
      const b = box.querySelector(":scope > .sf-sec-h .su-fold");
      if (!b) continue;
      if (open) c.delete(`${code}|${box.dataset.sec}`); else c.add(`${code}|${box.dataset.sec}`);
      box.classList.toggle("su-folded", !open);
      b.setAttribute("aria-expanded", String(open));
    }
    const st = stateFor(subject);
    let again = false;
    for (const box of root.querySelectorAll(".su-sec")) {
      // "Options file (JSON)" draws its rows only while open (CRYSTAL's st.advancedOpen, another code's opts.open):
      // it opens and shuts with the others in a new draw
      const o = box.dataset.sec === "Advanced" ? st : box.matches(".su-code-opts") ? st && st.code && st.code.opts : null;
      if (o) {
        const key = o === st ? "advancedOpen" : "open";
        if (!!o[key] !== open) { o[key] = open; again = true; }
        continue;
      }
      rememberSection(c, box.dataset.sec, open);
      box.classList.toggle("collapsed", !open);
      box.querySelector(".su-sec-h").setAttribute("aria-expanded", String(open));
    }
    profile.setUi("setupCollapsed", [...c]);
    if (again) render();
  },
  mount(host) {
    if (!root) {
      root = document.createElement("div");
      root.className = "setup";
      root.setAttribute("role", "region");
      root.setAttribute("aria-label", "Calculation Setup");
      root.addEventListener("click", onClick);
      root.addEventListener("change", onChange);
      root.addEventListener("keydown", onKey);
      root.addEventListener("mace-magnetic-action", (e) => { const d = subject; if (d) magneticAction(d, stateFor(d), e.detail || {}); });
    }
    host.appendChild(root);
    this.refresh();
  },
  /** The active document changed (or its geometry): show its setup, asking the CLI once. */
  refresh() {
    if (!root || !root.isConnected) return;
    const d = subjectDoc();
    const st = stateFor(d);
    subject = d;
    if (st && !st.history.length) M.base(st, `Opened ${(d.path || d.title || "").split("/").pop()}`);
    if (st && !st.result && !st.busy && !guardFor(d, st) && !timers.get(d.id + ":first")) {
      timers.set(d.id + ":first", 1);
      run(d, S.setting("setupAutoPreview") !== false || true).finally(() => timers.delete(d.id + ":first"));
    }
    render();
  },
  async preview(explicit = true) {
    const d = subject || subjectDoc(), st = stateFor(d);
    if (!st) { S.toast("Open a CIF or a CRYSTAL output to set up a calculation", "info"); return null; }
    if (moduleOnly(st) || nonDefaultCode(st)) return null;
    if (guardFor(d, st)) { S.toast("Choose which geometry the deck uses first", "info"); return null; }
    clearTimeout(timers.get(d.id));
    const p = run(d, true);
    running && (running.explicit = explicit);
    const r = await p;
    if (r && explicit) S.setupDeck(d, r, true);
    return r;
  },
  /** Save the settings file; with `o.writeDecks` also run the printed command (the decks: the footer's Write Input). */
  async save(o = {}) {
    const d = subject, st = stateFor(d);
    if (nonDefaultCode(st) || !st || !st.result || !st.result.json_text) return null;
    if (st.stale) { const r = await api.preview(false); if (!r) return null; }
    const name = (root.querySelector("#su-name") || {}).value || st.saveName;
    const body = { source: { path: d.path }, calc_type: st.calc, json_text: st.result.json_text, name: (name || "").trim() || undefined,
      layout: st.mode === "cif2d12" ? (st.layout || "own") : undefined, overwrite: !!st.overwrite, write_decks: !!o.writeDecks,
      flags: chargeFlags(st) || undefined };
    try {
      const r = await S.apiTask("setup/save", body);
      st.saved = { ...r, sha: st.result.json_sha256, stale: false };
      persist(d, st);
      // the result card says it (U-036 d); a toast only when Setup is not on screen
      if (!(root && root.isConnected)) S.toast(`Saved ${r.json}`, "success");
      S.refreshFiles();
      render();
      return r;
    } catch (e) { S.toast(e.message, "error"); S.problem({ severity: "error", source: "Setup", doc: d.id, message: e.message }); return null; }
  },
  async copyCli() {
    const d = subject, st = stateFor(d);
    if (!st || nonDefaultCode(st)) return;
    if (MOD.isModule(st.calc)) {
      const f = MOD.formFor(S, U, d, st.calc);
      if (!f.command) { moduleOnly(st); return; }
      window.__maceLastCopy = f.command;
      await S.copyText(f.command, "Command copied");
      return;
    }
    if (!st.saved) { st.saveOpen = true; render(); S.toast("Save the settings first: the command names the saved file", "info"); return; }
    window.__maceLastCopy = st.saved.command;
    await S.copyText(st.saved.command, "Command copied");
  },
  /** The sidebar's Submit…: the deck these settings make, written (Save with Write decks now, under
   * Save's own rules: overwrite, a live run's wavefunction, ...) unless it already is, then the Submit
   * dialog on it. The dialog is the one Calculation › Submit opens: its preview, its single-use
   * preview id and its own Submit click; nothing here submits. Refused up front while the GUI is open
   * to the network (the dialog refuses it too), before anything is written. */
  async submitDeck(cmd = "calc.submit") {
    const d = subject, st = stateFor(d);
    if (moduleOnly(st) || nonDefaultCode(st)) return null;
    if (!st || !st.result || !st.result.json_text) { S.toast("Preview a deck first", "info"); return null; }
    if (st.result.save_blocked) { S.toast(st.result.save_blocked, "error"); return null; }
    if (M.modeOf(d, info(d)).source === "session") {
      st.saveOpen = true; render();
      S.toast("Save the structure as a CIF first: the command reads a file in the folder", "info");
      return null;
    }
    let caps = {};
    try { caps = await S.api("submit/capabilities"); } catch (e) { caps = {}; }
    if (caps.network) { S.toast(`${cmd === "calc.runHere" ? "Running" : "Submitting"} is turned off while MACE GUI is open to the network`, "error"); return null; }
    const decksOf = (sv) => (sv && sv.written ? sv.written : []).filter((x) => /\.(d12|d3)$/i.test(x));
    let decks = st.saved && !st.stale && st.saved.sha === st.result.json_sha256 ? decksOf(st.saved) : [];
    if (!decks.length && st.mode === "opt2d3" && st.result.f9 && st.result.f9.live) {
      S.toast("The run is still going; its wavefunction (.f9) is copied when the run ends. Submit after it ends.", "info");
      return null;
    }
    if (!decks.length) {
      st.saveOpen = true;
      render();
      const r = await api.save({ writeDecks: true });
      if (!r) return null;
      decks = decksOf(r);
      if (!decks.length) { S.toast(r.warning || "No deck was written; see 3 Save", "error"); return null; }
    }
    S.run(cmd, { paths: decks });
    return decks;
  },
  /** The footer's Write Input (round 70 Q3 a, the launch row of every code): 3 Save with Write decks now, run at
   * once (the settings file and the deck, in the folder); the step stays open with what was written. */
  async writeDeck() {
    const d = subject, st = stateFor(d);
    if (!st || moduleOnly(st) || nonDefaultCode(st)) return null;
    if (!st.result || !st.result.json_text) { S.toast("Preview a deck first", "info"); return null; }
    if (f9Live(st)) { S.toast(F9_LIVE, "info"); return null; }
    st.saveOpen = true;
    render();
    if (M.modeOf(d, info(d)).source === "session") return null;      // step 3 says: Save As CIF first
    return api.save({ writeDecks: true });
  },
  /** The sidebar's Batch Prepare + Submit…: Batch Setup on this file's folder, for the files like
   * this one (CIFs, runs needing this follow-up, or decks), this calculation, this file as the
   * representative and the form's changed fields as the settings for all files. Batch writes the
   * folder of decks and its step 4 opens Submit on them. */
  batchFrom() {
    const d = subject, st = stateFor(d);
    if (!st || !d || moduleOnly(st) || nonDefaultCode(st)) return null;
    const mo = M.modeOf(d, info(d));
    if (mo.source === "session" || !d.path) {
      S.toast("Save the structure as a CIF in the folder first: Batch Setup reads files in a folder", "info");
      return null;
    }
    const dir = d.path.includes("/") ? d.path.slice(0, d.path.lastIndexOf("/")) : "";
    const filter = st.mode === "cif2d12" ? "cif" : mo.deck ? "d12" : "followup";
    const socKeys = (schema.soc && schema.soc.keys) || [];
    // the SOC keys go with it (Batch Setup writes them into each file's settings, as Setup does)
    const patches = Object.fromEntries(Object.entries(st.patches || {}).filter(([k]) => socKeys.includes(k)));
    const preset = { filter, calc: st.calc, rep: d.path, answers: { ...st.answers }, patches,
      flags: CF.forBatch(schema.charge_flags, chargeFlags(st) || {}) };
    // what Batch Setup does not take (it takes the form's answers): named, so nothing is lost unseen
    const PATCH_NAMES = { band_path: "the edited k-path", k_points_for_all_files: "the k-point mesh" };
    const form = (st.result && st.result.form) || [];
    const left = Object.keys(st.patches || {}).filter((k) => !socKeys.includes(k)).map((k) => PATCH_NAMES[k] || (form.find((f) => f.id === k) || {}).label || k);
    if (st.hand !== null) left.push("the hand-edited settings file");
    if (chargeFlags(st) && "site_states" in st.flags) left.push("the site states (they name atoms of this structure)");
    if (left.length) {
      const list = left.length === 1 ? left[0] : `${left.slice(0, -1).join(", ")} and ${left[left.length - 1]}`;
      S.toast(`Batch Setup takes the form's fields; ${list} ${left.length === 1 ? "stays" : "stay"} here`, "info");
    }
    S.run("calc.batch", { dir, preset });
    S.run("calc.setup");                  // Batch is a document of its own: its tables get the room
    return preset;
  },
  undo() { const d = subject, st = stateFor(d); const l = M.undo(st); if (l !== null) { persist(d, st); S.toast(`Undo: ${l}`, "info"); schedule(d, null, 0); } return l; },
  redo() { const d = subject, st = stateFor(d); const l = M.redo(st); if (l !== null) { persist(d, st); S.toast(`Redo: ${l}`, "info"); schedule(d, null, 0); } return l; },
  canUndo: () => M.canUndo(stateFor(subject)),
  /** Run Preflight (plan T6): mace preflight on the previewed deck; what it finds goes to Problems. */
  async preflight() {
    const d = subject || subjectDoc(), st = stateFor(d);
    const r = st && st.result;
    if (nonDefaultCode(st)) return null;
    if (!r || !r.deck) { S.toast("Preview a deck first", "info"); return null; }
    if (!/\.d12$/i.test(r.deck_name)) { S.toast("Preflight checks .d12 decks (CRYSTAL reads them with TESTPDIM)", "info"); return null; }
    st.preflight = { state: "running" };
    paintFooter();
    try {
      const res = await S.apiTask("setup/preflight", { deck_name: r.deck_name, deck: r.deck, doc: String(d.id), wait: 0.3 });
      st.preflight = res;
      S.clearProblems(d.id, "Preflight");
      for (const p of res.problems || []) S.problem({ ...p, doc: d.id, action: res.excerpt ? { label: "Details", run: () => S.showText(`Preflight: ${r.deck_name}`, res.excerpt) } : null });
      S.toast(res.status === "rejected" ? `Preflight: REJECTED (${res.reason})` : res.status === "accepted" ? "Preflight: ACCEPTED" :
        res.status === "static" ? "Preflight: structure check passed (CRYSTAL not on this machine)" : "Preflight: not checked",
      res.status === "rejected" ? "error" : "info");
      S.showProblems();
      return res;
    } catch (e) {
      st.preflight = null;
      if (e.state !== "canceled") S.toast(`Preflight: ${e.message}`, "error");
      return null;
    } finally { paintFooter(); }
  },
  /** Open Example Config: the example's file as the settings (a hand-written file the CLI reads). */
  async loadExample(t) {
    // the boot request lists the examples by name only; the config itself comes on first use
    if (t && !t.json) {
      const all = (await S.api("templates")).templates || [];
      t = all.find((x) => x.name === t.name) || t;
    }
    const d = subject || subjectDoc(), st = stateFor(d);
    if (!st || st.mode === "opt2d3") { S.toast("Example configs are for cif2d12 and opt2d12 decks", "info"); return; }
    const conf = (t.json && (t.json.configuration || t.json)) || {};
    const parentF = st.result && (st.result.form || []).find((f) => f.id === "functional");
    const exF = conf.functional || conf.dft_functional;
    if (follow(st) && parentF && exF && String(exF).toUpperCase() !== String(parentF.value).toUpperCase()) {
      const ok = await S.confirm({ title: "Change the method?", body: `This example uses ${exF}; the parent used ${parentF.value}. Use ${exF}?`,
        yes: `Use ${exF}`, no: `Keep ${parentF.value}`, defaultNo: true });
      if (!ok) return;
    }
    const prev = st.hand;
    bulk(d, `Loaded ${t.name}`, (s) => { s.hand = t.text; s.answers = {}; s.patches = {}; }, `Loaded ${t.name}`);
    return prev;
  },
  resetAll() { const d = subject, st = stateFor(d); if (!st) return; let n = 0; bulk(d, "Reset all", (s) => { n = M.resetAll(s); }, null); S.toast(`Reset ${n} field${n === 1 ? "" : "s"}`, "info", { label: "Undo", run: () => api.undo() }); },
  docChanged() { if (root && root.isConnected) { const d = subjectDoc(); if (d !== subject) api.refresh(); else render(); } },
  state: (d) => stateFor(d || subject),
  subject: () => subject,
  hasDeck: () => { const st = stateFor(subject); return !!(st && st.result && st.result.deck) && !nonDefaultCode(st); },
  focus() { const c = root && root.querySelector(".su-calc [aria-checked=true], .sf-field select, .sf-field input"); if (c) c.focus(); },
  historyRows: (d) => { const st = stateFor(d || subject); return st ? st.history.map((h, k) => ({ label: h.label, t: h.t, cur: k === st.pos })) : []; },
  jump: (k) => { const d = subject, st = stateFor(d); M.jump(st, k); persist(d, st); schedule(d, null, 0); },
  bytes: () => [...states.values()].reduce((t, s) => t + M.historyBytes(s), 0),
  forget: (d) => { const st = states.get(d.id); if (st && st.bz) st.bz.destroy(); states.delete(d.id); MOD.forget(d.id); },
  /** Setup at this calculation type (Calculation › Regular / Properties Calculations, Mechanical Properties
   * Deck, Phonopy Displacements), when the file can have it: else the gate's reason, as the grayed entry says. */
  pick(calc) {
    const d = subject || subjectDoc(), st = stateFor(d);
    const why = M.calcBlocked(schema.calc_groups, calc, d, gateInfo(d)) || (st ? "" : "Open a structure, a deck or an output first");
    if (why) {
      const t = M.calcEntry(schema.calc_groups, calc);
      S.toast(`${t ? t.label : calc}: ${why}`, "info");
      return false;
    }
    if (st.calc !== calc) choose(d, st, calc);
    render();
    const c = root && root.querySelector(`.su-calc [data-calc="${calc}"]`);
    if (c) c.focus();
    return true;
  },
};
