/* New Workflow… (GUI_WORKFLOW_DESIGN.md section 4, Phase 4): a builder in
 * five sections (structures, steps, settings, resources, review and
 * submit). The page writes nothing itself: the server turns the draft into a
 * workflow spec, and the CLI turns the spec into its plan and launches it
 * (mace workflow --spec SPEC --write-plan, then the command it prints).
 * Review previews exactly those commands in a staged copy; Submit runs them
 * once, with the preview's single-use id. Each step's settings are the
 * Calculation Setup form (the CLI's own questions); each value says where
 * it comes from (default, inherited from the step before, site setting,
 * set here) and has a Reset. Loaded on first use. */
import { loadCss } from "./lazy_util.js";
import * as M from "../setup/model.js";
import { MODULE_FIELDS, MODULE_LISTS, MODULE_VOIGT } from "../setup/modules.js";
// the code form as GUI Setup's pane draws it, every section: one function for both (F456-122)
import { formPart, codeRowExtra } from "../setup/code_switch.js";
import { grayWhy } from "../setup/schema_form.js";

const SECTIONS = [
  { id: "inputs", title: "Structures", sub: "What to calculate" },
  { id: "chain", title: "Steps", sub: "Which calculations, in order" },
  { id: "settings", title: "Settings", sub: "How each step is set up" },
  { id: "resources", title: "Resources", sub: "Cores, memory, time" },
  { id: "review", title: "Review and submit", sub: "Exactly what will run" },
];
const RES_COLS = [
  { k: "ntasks", label: "Cores", hint: "MPI processes (--ntasks)" },
  { k: "mem", label: "Memory", hint: "per job or per core" },
  { k: "walltime", label: "Time limit", hint: "D-HH:MM:SS; the job stops when it runs out" },
  { k: "partition", label: "Partition", hint: "empty: SLURM's default" },
  { k: "account", label: "Account", hint: "empty: your site setting or SLURM's default" },
  { k: "exclude", label: "Avoid nodes", hint: "node names to skip, e.g. node[01-03]" },
];
const ORIGIN = (o) => {
  const s = String(o || "builtin");
  if (s.startsWith("spec")) return { kind: "you", text: "set here" };
  if (s.startsWith("site")) return { kind: "site", text: s.replace(/^site /, "site ") };
  if (s === "env") return { kind: "site", text: "environment variable" };
  return { kind: "default", text: "MACE default" };
};
const DEBOUNCE_MS = 500;
// why "array tasks running at once" is grayed (Resources)
const ARRAY_FIRST = "Turn on \u201cSubmit the first step as a job array\u201d first.";
const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
const stepKey = (seq, i) => `${seq[i]}_${i + 1}`;
const baseOf = (t) => String(t).replace(/\d+$/, "");
const D12_STEPS = ["OPT", "SP", "FREQ"];
// the first step's Magnetic order rows (one rule for every structure, as Batch Setup's): the spec's inputs.magnetic
const MAG = "magnetic.";
const magneticOf = (answers) => Object.fromEntries(Object.entries(answers || {}).filter(([k]) => k.startsWith(MAG)));
// an ELASTIC, EOS, QHA or CPHF step's module block as the spec gets it: PRINT on unless it was unticked
// (print: false), as the CLI's questions, the planner and Calculation Setup have it; PIEZOCP, QHA and CPHF have no PRINT
const MODULE_STEPS = ["ELASTIC", "EOS", "QHA", "CPHF"], NO_PRINT = ["PIEZOCP", "QHA", "CPHF"];
function moduleOut(calc, mod) {
  const m = JSON.parse(JSON.stringify(mod || {}));
  const mode = String(m.mode || (calc === "ELASTIC" ? "ELASTCON" : calc)).toUpperCase();
  if (m.print === false || NO_PRINT.includes(mode)) delete m.print;
  else m.print = true;
  return m;
}
const dirOf = (p) => (String(p).includes("/") ? String(p).slice(0, String(p).lastIndexOf("/")) : "");
// spin-orbit coupling (1.1.6): a draft step's choices, as the CLI's settings-file keys (soc, soc_ecp, soc_basis, smear)
const socOn = (s) => !!(s && s.soc && s.soc.soc === true);
const socPatches = (s) => (socOn(s) ? Object.fromEntries(Object.entries(s.soc).filter(([, v]) => v !== null && v !== undefined && v !== "")) : {});
const SOC_ROUTES = [
  { v: "inpsoc", label: "INPSOC: MACE's spin-orbit ECP records (default)" },
  { v: "stutsc", label: "STUTSC: CRYSTAL's Stuttgart spin-orbit library" },
  { v: "basis", label: "Official SOC basis set (pob-TZVP-rev2-SOC)" },
];
const stepName = (k) => { const m = /^(.*)_(\d+)$/.exec(k || ""); return m ? `${m[1]} (step ${m[2]})` : k; };
let last = null;          // the draft of the last builder this session (reopened as it was)

export async function open(H, { targets = [], clone = null } = {}) {
  await loadCss(import.meta.url, "../../css/dialogs.css");
  await loadCss(import.meta.url, "../../css/setup.css");
  await loadCss(import.meta.url, "../../css/submit.css");
  await loadCss(import.meta.url, "../../css/workflow_builder.css");
  H.overlayOpening();
  const S = H.shell();
  const opener = document.activeElement;
  let meta = { templates: [], calc_types: {} };
  try { meta = await H.api("workflow/templates"); } catch (e) { H.toast(`Workflows: ${e.message}`, "error"); }
  // the codes a step can run (workflow/templates codes: the registry's, CRYSTAL first and the default)
  const CODES = meta.codes || [];
  const DEFAULT_CODE = (CODES.find((c) => c.default) || { name: "crystal" }).name;
  // Clone (the Workflows view: GET workflow/clone) and Open Workflow Spec… (GET workflow/open-spec): the structures,
  // steps and settings of an existing workflow or of a spec file, one seed for both
  const fresh = !!clone || !last || (targets && targets.length);
  const seedOf = (c) => ({ targets: c.targets || [], clone: { source: c.source, notes: c.notes || [], kind: c.kind, file: c.file || "", names: c.names || null },
    draft: { inputs: null, steps: {}, execution: {}, ...JSON.parse(JSON.stringify(c.draft || {})) } });
  const seed = clone ? seedOf(clone) : null;
  const state = {
    sec: 0,
    targets: seed ? seed.targets : fresh ? (targets || []) : last.targets,
    inputs: fresh ? null : last.inputs,
    clone: seed ? seed.clone : null,
    draft: seed ? seed.draft : (fresh ? { inputs: null, label: "", template: "full_electronic", sequence: ["OPT", "SP", "BAND", "DOSS"], steps: {}, execution: {} } : last.draft),
    inputsError: "", folder: fresh ? null : last.folder,
    defaults: null, defaultsError: "", defaultsBusy: false,
    forms: {}, formBusy: {}, formError: {}, formSeq: {}, formStep: null,
    preview: null, previewing: false, previewError: "", stale: true, defSeq: 0, prevSeq: 0,
    running: false, runError: "", ticks: {},
    visited: new Set([0]),            // the sections looked at: a check mark on Settings or Resources means you were there
    verdicts: {},                     // each edge's verdict (the CLI's edge check, workflow/defaults), by the child step
    edited: !fresh,                   // a change made here (Open Workflow Spec… asks before it replaces the draft)
    specPick: null, specError: "", specBusy: false,
  };
  const d = document.createElement("dialog");
  d.id = "wfb-dialog";
  d.className = "dlg wfb-dlg";
  d.setAttribute("aria-labelledby", "wfb-title");
  document.getElementById("wfb-dialog")?.remove();
  document.body.appendChild(d);
  const titleOf = (c) => (!c ? "New Workflow" : c.source === "file" ? "New Workflow (from a spec)" : "New Workflow (a copy)");
  d.innerHTML = `<div class="dlg-head"><h2 id="wfb-title">${titleOf(state.clone)}</h2>
    <button type="button" class="tb-btn-text sm wfb-open-spec" data-act="open-spec" aria-haspopup="true" aria-expanded="false" title="Load a saved workflow spec (the file mace workflow --spec runs)">Open Workflow Spec…</button>
    <button type="button" class="icon-btn sm" data-close aria-label="Close">${H.icon("x")}</button></div>
    <div class="wfb-main"><nav class="wfb-nav" aria-label="Workflow builder sections"><ol></ol></nav>
      <section class="wfb-sec" tabindex="-1" aria-live="polite"></section></div>
    <div class="dlg-foot"><span class="wfb-note">Nothing is submitted until you click Submit.</span>
      <button type="button" class="tb-btn-text" data-act="back">Back</button>
      <button type="button" class="tb-btn-text" data-act="next">Next</button>
      <button type="button" class="tb-btn-text primary" data-act="submit" disabled>Submit</button></div>`;
  const nav = d.querySelector(".wfb-nav ol"), sec = d.querySelector(".wfb-sec");
  const btnBack = d.querySelector('[data-act="back"]'), btnNext = d.querySelector('[data-act="next"]'), btnSubmit = d.querySelector('[data-act="submit"]');
  const btnSpec = d.querySelector('[data-act="open-spec"]');
  const esc = H.esc, icon = H.icon;
  const seq = () => state.draft.sequence;
  const keys = () => seq().map((t, i) => stepKey(seq(), i));
  const stepOf = (k) => (state.draft.steps[k] = state.draft.steps[k] || {});
  const stepCode = (k) => ((state.draft.steps[k] || {}).code || DEFAULT_CODE);
  const codeOf = (name) => CODES.find((c) => c.name === name) || { name, label: name, short: name, kinds: [] };
  const caps = { network: false };
  try { const c = await H.api("submit/capabilities"); Object.assign(caps, c || {}); } catch (e) { /* the run route says so too */ }

  /* ------------------------------------------------------------ draft helpers */
  function draftForServer() {
    const steps = {};
    for (const k of keys()) {
      const s = state.draft.steps[k];
      if (!s) continue;
      const o = {};
      // another code's step (decision 30): its code and the values of its code's form (spec keys); an edge's answers
      if (s.code && s.code !== DEFAULT_CODE) {
        o.code = s.code;
        if (s.options && Object.keys(s.options).length) o.options = JSON.parse(JSON.stringify(s.options));
      }
      if (s.handoff && Object.keys(s.handoff).length) o.handoff = { ...s.handoff };
      // an opened or cloned spec's own entry of this step: written back as it is while the settings are the spec's,
      // and with the changed settings' keys only once one is changed (workflow_spec_step.py)
      if (s.kept) o.kept = JSON.parse(JSON.stringify(s.kept));
      if (o.code) {
        const res = {};
        for (const [rk, v] of Object.entries(s.resources || {})) if (v !== "" && v !== null && v !== undefined) res[rk] = v;
        if (Object.keys(res).length) o.resources = res;
        steps[k] = o;
        continue;
      }
      // a CIF start's first step: the form's answers (the server asks the CLI what they change)
      if (k === keys()[0] && state.inputs && state.inputs.type === "cif") {
        if (Object.keys(s.answers || {}).length) o.answers = { ...s.answers };
        if (Object.keys(s.patches || {}).length) o.patches = { ...s.patches };
        // what continues after the first step when the rule gives a structure several orderings
        if (s.magnetic_choice && (state.draft.magnetic_spec || magSeveral())) o.magnetic_choice = { ...s.magnetic_choice };
      } else if (k !== keys()[0] && D12_STEPS.includes(baseOf(seq()[keys().indexOf(k)])) && Object.keys(s.answers || {}).length) {
        // a later SCF step: the form's answers (basis set, SCF convergence, ...); the server asks the CLI what they change
        o.answers = { ...s.answers };
      }
      if (s.settings_text) o.settings_text = s.settings_text;
      if (s.method) o.method = s.method;
      // a TAU step's options, a TRANSPORT step's relaxation time (mace/workflow/tau_step.py)
      if (s.tau && Object.keys(s.tau).length) o.tau = { ...s.tau };
      // an ELASTIC, EOS, QHA or CPHF step's module block (the spec's elastic_settings)
      const calc = baseOf(seq()[keys().indexOf(k)]);
      if (MODULE_STEPS.includes(calc)) { const m = moduleOut(calc, s.module); if (Object.keys(m).length) o.module = m; }
      else if (s.module && Object.keys(s.module).length) o.module = JSON.parse(JSON.stringify(s.module));
      if (s.relaxation_time !== undefined && s.relaxation_time !== null && s.relaxation_time !== "default") o.relaxation_time = s.relaxation_time;
      if (socOn(s)) o.soc = socPatches(s);
      const res = {};
      for (const [rk, v] of Object.entries(s.resources || {})) if (v !== "" && v !== null && v !== undefined) res[rk] = v;
      if (Object.keys(res).length) o.resources = res;
      if (Object.keys(o).length) steps[k] = o;
    }
    const ex = {};
    const e = state.draft.execution || {};
    if (e.array) ex.job_arrays = { first_step: true, ...(e.max_running ? { max_running: Number(e.max_running) } : {}) };
    if (e.max_jobs) ex.max_jobs = Number(e.max_jobs);
    if (e.auto_progression === false) ex.auto_progression = false;      // kept from a cloned workflow
    if (e.guessp_restart === true) ex.guessp_restart = true;
    if (e.walltime) ex.walltime = e.walltime;                          // an opened or cloned spec's one time limit
    const out = { inputs: state.inputs ? { type: state.inputs.type, files: inputEntries(state.inputs.files) } : null,
      label: state.draft.label || "", template: state.draft.template, sequence: seq(), steps, execution: ex };
    // the spec's own keys the forms do not hold (kept as the spec had them)
    for (const x of ["description", "version", "inputs_directory", "magnetic_spec"]) if (state.draft[x] !== undefined && state.draft[x] !== null) out[x] = state.draft[x];
    return out;
  }
  // the settings of a step its form holds; an opened spec's step keeps them as they were read in kept.seed
  const SPEC_FIELDS = ["answers", "patches", "method", "settings_text", "from_clone", "tau", "module", "relaxation_time", "soc", "socAutoBasis"];
  /** Whether a step opened from a spec was changed here (its settings are no longer the seed's). */
  function specChanged(s) {
    const seed = s.kept && s.kept.seed;
    if (!seed) return false;
    const plain = (o) => Object.fromEntries(Object.entries(o || {}).filter(([k, v]) => v !== null && v !== undefined && v !== "" && !k.startsWith(MAG)).sort());
    const mine = (x) => JSON.stringify([plain(x.answers), plain(x.patches), socOn(x) ? plain(x.soc) : {}, plain(x.module), plain(x.tau), x.relaxation_time ?? "default"]);
    return mine(s) !== mine(seed);
  }
  /** The spec's own settings of a step again (``back``), or none of them: the step starts as a new one. */
  function specSettings(k, back) {
    const s = stepOf(k), magnetic = magneticOf(s.answers);
    for (const x of SPEC_FIELDS) delete s[x];
    if (back) Object.assign(s, JSON.parse(JSON.stringify(s.kept.seed)));
    else delete s.kept;
    if (Object.keys(magnetic).length) s.answers = { ...(s.answers || {}), ...magnetic };
  }
  const NOT_TAKEN = { k_points_for_all_files: "k-point mesh", basis_set: "Basis set", tolerance: "SCF tolerances", dispersion_form: "D3 form",
    gcp: "gCP correction", scf_method: "SCF mixing", opt_type: "Optimization type", opt_convergence: "Convergence" };
  /** A later step that is now the first one: the structures' conversion reads its settings, so the opened spec's entry
   * (a follow-up's settings), a value only the spec names and the later steps' k-point mesh do not go along. */
  function becomesFirst(s, k) {
    if (s.code && s.code !== DEFAULT_CODE) return;
    const gone = (f, v) => f === "k_points_for_all_files" || v === "From the spec";
    const kept = Object.entries(s.answers || {}).filter(([f, v]) => !gone(f, v));
    if (!s.kept && kept.length === Object.keys(s.answers || {}).length) return;
    const own = s.kept || {}, entry = own.entry || {};
    const lost = [...Object.entries(s.answers || {}).filter(([f, v]) => gone(f, v)).map(([f]) => NOT_TAKEN[f] || f), ...Object.keys(own.more || {}),
      ...(entry.settings_file ? ["the settings file"] : []), ...(entry.note ? ["the spec's note"] : [])];
    for (const x of ["kept", "method", "from_clone"]) delete s[x];
    s.answers = Object.fromEntries(kept);
    state.firstNote = `${stepName(k)} now starts from your structures: check its settings.${lost.length ? ` Not taken along: ${lost.join(", ")}.` : ""}`;
  }
  const firstNote = () => (state.firstNote ? `<p class="sub-line warn" role="status" data-part="first-note">${esc(state.firstNote)}</p>` : "");
  /** The chain with a step put in or taken out: the other steps keep their settings under their new keys
   * (SP_3 -> SP_2). ``to(j)`` is old step j's new index, or null when it goes. */
  function rechain(s, old, to) {
    const steps = {}, moved = {};
    old.forEach((t, j) => {
      const n = to(j);
      if (n === null) return;
      const from = stepKey(old, j), k = stepKey(s, n);
      moved[from] = k;
      if (state.draft.steps[from]) steps[k] = state.draft.steps[from];
    });
    state.draft.sequence = s; state.draft.template = null; state.draft.steps = steps; state.forms = {};
    state.formStep = moved[state.formStep] || null;
    state.firstNote = "";
    const first = old.findIndex((t, j) => to(j) === 0);
    if (first > 0 && steps[stepKey(s, 0)]) becomesFirst(steps[stepKey(s, 0)], stepKey(s, 0));
  }
  function insertStep(i, type) { const old = [...seq()], s = [...old]; s.splice(i, 0, type); rechain(s, old, (j) => (j < i ? j : j + 1)); }
  function removeStep(i) { const old = [...seq()], s = [...old]; s.splice(i, 1); rechain(s, old, (j) => (j === i ? null : j < i ? j : j - 1)); }
  function changed(what) {
    state.edited = true;
    if (what === "inputs" || what === "chain") autoLabel();
    if (what === "inputs" || what === "chain" || what === "code") state.verdicts = {};
    state.stale = true;
    state.preview = null;
    state.prevSeq++;
    state.previewing = false;
    // the Review's error was the old draft's: Review asks the CLI again when it is shown (U-055 h)
    state.previewError = "";
    // a step's form is built from the steps before it: a changed step keeps its own, the chain or the structures keep none
    if (what === "settings") state.forms = Object.fromEntries(Object.entries(state.forms).filter(([k]) => k === state.formStep));
    else if (what === "chain" || what === "inputs" || what === "code") state.forms = {};
    remember();
    scheduleDefaults();
  }
  /** Whether the first step's Magnetic order rule can give a structure several orderings (Antiferromagnetic or
   * Ferrimagnetic beyond the first one, or an "also write" entry beside the order): "Continue with" is asked then, and
   * a TAU step and a fitted relaxation time are grayed with the reason the spec check gives. */
  function magSeveral() {
    const k0 = keys()[0];
    if (!k0 || !state.inputs || state.inputs.type !== "cif" || stepCode(k0) !== DEFAULT_CODE) return false;
    const a = (state.draft.steps[k0] || {}).answers || {}, order = a["magnetic.order"];
    if (!order) return false;
    const yes = (v) => [true, "y", "Yes", "yes"].includes(v);
    let n = 1;
    if (order === "antiferromagnetic" || order === "ferrimagnetic") {
      const pick = String(a["magnetic.pick"] || "all");
      n = pick.startsWith("first:") ? Number(pick.slice(6)) || 1 : 2;
      if (yes(a["magnetic.with_fm"])) n += 1;
    }
    if (order !== "nonmagnetic" && yes(a["magnetic.with_nm"])) n += 1;
    return n > 1;
  }
  const magInfo = () => meta.magnetic || {};
  /** "Continue with" under the first step's form (MAG-SPEC §12.2): what goes on after the first step when the rule
   * gives several orderings. While the choice is not built every ordering runs through every step, said in one line. */
  function magChoice(k, r) {
    if (r.mode !== "cif2d12" || !r.magnetic || !r.magnetic.rule || !magSeveral()) return "";
    const info = r.magnetic;
    if (!info.choice_available) return `<p class="sub-line" data-part="magnetic-every">${esc(info.every)}</p>`;
    const c = stepOf(k).magnetic_choice || { rule: "lowest" }, id = "wfb-magchoice";
    const mev = c.within_mev !== undefined ? c.within_mev : info.within_mev;
    return `<div class="su-sec wfb-magchoice" data-sec="magnetic-choice"><div class="su-rows"><div class="su-row">
      <label class="su-l" for="${id}">${esc(info.label)}</label><div class="su-ctl">
        <select id="${id}" data-mag-choice="rule">${info.choices.map((x) => `<option value="${esc(x.value)}"${x.value === c.rule ? " selected" : ""}>${esc(x.value === "within" ? x.label.replace("{mev}", mev) : x.label)}</option>`).join("")}</select>
        ${c.rule === "within" ? `<input class="mono" data-mag-choice="mev" value="${esc(mev)}" aria-label="Energy window in meV per formula unit" spellcheck="false"><span class="su-unit">meV</span>` : ""}</div></div></div></div>`;
  }
  /** A name until the student types one: the folder and the chain ("cifs-full_electronic"). */
  function autoLabel() {
    if (state.draft.labelAuto === false && state.draft.label) return;
    const f = state.inputs ? (state.inputs.folder_rel || "").split("/").pop() : "";
    const name = `${f ? f + "-" : ""}${state.draft.template || "custom"}`.replace(/[^A-Za-z0-9._+-]+/g, "_").slice(0, 64);
    state.draft.label = name; state.draft.labelAuto = true;
  }
  function uiDraft() {
    const x = JSON.parse(JSON.stringify(state.draft));
    delete x.inputs; delete x.labelAuto; delete x.lost;
    return x;
  }
  function remember() { last = { targets: state.targets, inputs: state.inputs, draft: state.draft, folder: state.folder }; }
  const rootGen = () => { const i = H.info(); return i && i.root_gen !== undefined ? i.root_gen : window.__maceRootGen; };

  /* ------------------------------------------------------------ server calls */
  /** The names typed in "Runs as" ({file: name}; a CIF start's own, kept while the file stays picked). */
  function givenNames() {
    if (!state.inputs && state.clone && state.clone.names) return { ...state.clone.names };      // the opened spec's own
    return Object.fromEntries(((state.inputs && state.inputs.names) || []).filter((x) => x.given).map((x) => [x.file, x.runs_as]));
  }
  /** The picked files as the workflow file lists them: a path, or {file, name} for a name typed in "Runs as". */
  function inputEntries(files) {
    const g = givenNames();
    return files.map((f) => (g[f] ? { file: f, name: g[f] } : f));
  }
  /** A name typed in "Runs as" (empty: the name MACE gives it): checked by the server as the CLI checks it; a
   * refused name keeps the list as it was, with the reason under it. */
  async function rename(file, name) {
    const g = givenNames();
    if (name) g[file] = name; else delete g[file];
    state.namesError = "";
    try {
      const r = await H.api("workflow/inputs", { body: { targets: state.inputs.files.map((f) => (g[f] ? { file: f, name: g[f] } : f)), type: state.inputs.type } });
      state.inputs = r;
    } catch (e) { state.namesError = e.message; render(); return; }
    changed("inputs");
    render();
  }
  async function scanInputs(targetsNow, kind) {
    state.inputsError = ""; state.namesError = "";
    if (!targetsNow.length) { state.inputs = null; render(); return; }
    try {
      const r = await H.api("workflow/inputs", { body: { targets: inputEntries(targetsNow), ...(kind ? { type: kind } : {}) } });
      state.inputs = r;
      state.targets = targetsNow;
      // a deck start begins with the decks' own calculation type
      if (r.type === "d12" && (r.deck_types || []).length === 1 && seq()[0] !== r.deck_types[0]) {
        const t = r.deck_types[0];
        const pick = (meta.templates || []).find((x) => x.sequence[0] === t);
        state.draft.sequence = pick ? [...pick.sequence] : [t];
        state.draft.template = pick ? pick.name : null;
        state.draft.steps = {};
      }
      // (another code's first step runs its own kinds: an MD in LAMMPS)
      if (r.type === "cif" && stepCode(keys()[0]) === DEFAULT_CODE && !["OPT", "SP"].includes(seq()[0])) { state.draft.sequence = ["OPT", "SP", "BAND", "DOSS"]; state.draft.template = "full_electronic"; }
    } catch (e) { state.inputs = null; state.inputsError = e.message; }
    changed("inputs");
    render();
  }
  let defTimer = 0;
  function scheduleDefaults() { clearTimeout(defTimer); defTimer = setTimeout(loadDefaults, DEBOUNCE_MS); }
  async function loadDefaults() {
    if (!state.inputs) return;
    const my = ++state.defSeq;
    state.defaultsBusy = true;
    if (state.sec === 3) render();
    try {
      const r = await S.apiTask("workflow/defaults", { draft: draftForServer(), doc: "wfbuilder" });
      if (my !== state.defSeq) return;
      // a version 2 draft: every edge's verdict (beside the steps, or with the CLI's refusal of a refused edge)
      state.verdicts = (r && r.verdicts) || {};
      if (r && r.ok === false) { state.defaults = null; state.defaultsError = r.error || "the CLI refused the spec"; }
      else { state.defaults = r; state.defaultsError = ""; }
    } catch (e) {
      if (my !== state.defSeq || e.state === "canceled") return;
      state.defaultsError = e.message; state.verdicts = {};
    } finally {
      if (my === state.defSeq) { state.defaultsBusy = false; if ([1, 2, 3].includes(state.sec)) render(); }
    }
  }
  async function loadForm(k, retry = 0) {
    const s = stepOf(k);
    let again = false;
    // one answer per step counts: the latest (a superseded run neither shows its form nor ends "Updating…")
    const my = state.formSeq[k] = (state.formSeq[k] || 0) + 1;
    state.formBusy[k] = true; state.formError[k] = "";
    render();
    try {
      const r = await S.apiTask("workflow/step-form", { draft: draftForServer(), step: k, answers: s.answers || {},
        patches: { ...(s.patches || {}), ...socPatches(s) }, doc: "wfbuilder" });
      if (my !== state.formSeq[k]) return;
      state.forms[k] = r;
      // the settings the spec gets: the CLI's own file, only when something was changed
      const changedAny = Object.keys(s.answers || {}).length || Object.keys(s.patches || {}).length;
      if (r.mode === "opt2d12") s.method = methodOf(r, s);
      // a cloned step keeps the settings file it was copied with until a field here is changed
      else if (r.mode === "opt2d3" && s.kept) s.settings_text = changedAny ? r.file_text || r.json_text : null;
      else if (r.mode === "opt2d3") s.settings_text = changedAny && r.json_text ? r.json_text : (s.from_clone ? s.settings_text : null);
      if (changedAny && r.mode === "opt2d3") s.from_clone = false;
    } catch (e) {
      // superseded on the server (409 {canceled}): two requests sent together can arrive in either order, so
      // the server may have kept the older one; the latest asks again rather than leave its form unanswered
      const superseded = e.state === "canceled" || (e.data && e.data.canceled);
      if (superseded && my === state.formSeq[k] && retry < 3) { again = true; return; }
      if (superseded || my !== state.formSeq[k]) return;
      state.formError[k] = e.message;
    } finally {
      if (again) setTimeout(() => loadForm(k, retry + 1), 0);
      else if (my === state.formSeq[k]) {
        state.formBusy[k] = false;
        remember();
        render();
      }
    }
  }
  /** A later SCF step: the functional and dispersion as the form shows them, when either was changed. */
  function methodOf(r, s) {
    const a = s.answers || {};
    if (!("functional" in a) && !("dispersion" in a)) return null;     // only other settings were changed: the method stays the parent's
    const f = (r.form || []).find((x) => x.id === "functional"), disp = (r.form || []).find((x) => x.id === "dispersion");
    const fn = a.functional || (f && f.value);
    if (!fn) return null;
    const dv = "dispersion" in a ? a.dispersion : (disp ? disp.value : "No");
    return { functional: fn, dispersion: [true, "y", "Yes", "yes"].includes(dv) };
  }

  /* ------------------------------------------------------------ preview / submit */
  async function preview() {
    if (!state.inputs) return;
    const my = ++state.prevSeq;
    state.previewing = true; state.previewError = ""; state.ticks = {};
    render();
    try {
      // a setting just changed: its form's answer holds the settings file the spec gets
      while (Object.values(state.formBusy).some(Boolean)) {
        await new Promise((ok) => setTimeout(ok, 60));
        if (my !== state.prevSeq) return;
      }
      // ui_draft: the builder's own draft, saved next to the spec so Clone reopens it exactly (the CLI never reads it)
      const r = await S.apiTask("workflow/preview", { root_gen: rootGen(), draft: draftForServer(), ui_draft: uiDraft(), doc: "wfbuilder" });
      if (my !== state.prevSeq) return;
      state.preview = r; state.stale = false;
    } catch (e) {
      if (my !== state.prevSeq) return;
      state.preview = null; state.previewError = e.state === "canceled" ? "" : e.message;
    } finally {
      if (my === state.prevSeq) { state.previewing = false; render(); }
    }
  }
  function canSubmit() {
    const p = state.preview;
    if (!p || state.stale || state.previewing || state.running) return false;
    // two decks not shown to be one material: neither is started (the CLI refuses the same files)
    if (state.inputs && state.inputs.refusal) return false;
    // a refused link: the CLI refuses the same spec (D-3)
    if (Object.values(state.verdicts).some((v) => v && v.status === "refused")) return false;
    // a preview that sent no job: Submit would send none either
    return !(p.code || (p.blocked || []).length || caps.network || p.network || !(p.n_jobs || 0));
  }
  async function submit() {
    if (!canSubmit()) return;
    state.running = true; state.runError = "";
    render();
    try {
      const r = await S.apiTask("workflow/run", { root_gen: rootGen(), preview_id: state.preview.preview_id });
      state.running = false;
      if (r.code) {
        state.runError = `The CLI exited with ${r.code}${r.error ? `: ${r.error}` : ""}`;
        state.preview = { ...state.preview, cli_log: r.log, code: r.code };
        render();
        return;
      }
      const ids = r.job_ids || [];
      last = null;
      d.close();
      H.toast(`Workflow started: ${plural(ids.length, "job")} submitted${ids.length ? ` (${ids.slice(0, 4).join(", ")}${ids.length > 4 ? ", …" : ""})` : ""}`,
        "success", { label: "Open Jobs", run: () => S.showBottom("jobs") });
      for (const x of r.script_drift || []) S.problem({ severity: "warning", source: "Workflow", message: `The submitted job scripts differ from the preview: ${x.script || x.command}\n${x.diff}` });
      document.dispatchEvent(new CustomEvent("mace-jobs-changed", { detail: { ids } }));
      if (S.refreshFiles) S.refreshFiles();
      S.openWorkflows(`${r.folder_rel || ""}::${r.workflow_id}`);
    } catch (e) {
      state.running = false;
      state.runError = e.message;
      if (e.status === 409) state.stale = true;
      if (d.open) render(); else H.toast(e.message, "error");
    }
  }

  /* ------------------------------------------------------------ rendering */
  function done(i) {
    if (i === 0) return !!state.inputs;
    if (i === 1) return !!state.inputs && seq().length > 0;
    if (i === 2 || i === 3) return state.visited.has(i) && !!state.inputs && !!state.defaults && !state.defaultsError;
    return !!state.preview && !state.stale && !state.preview.code;
  }
  function renderNav() {
    nav.innerHTML = SECTIONS.map((s, i) => `<li><button type="button" class="wfb-tab${i === state.sec ? " on" : ""}" data-sec="${i}"
      aria-current="${i === state.sec ? "step" : "false"}"${i > 0 && !state.inputs ? " disabled" : ""}>
      <span class="wfb-num${done(i) ? " ok" : ""}">${done(i) && i !== state.sec ? icon("check") : i + 1}</span>
      <span class="wfb-tab-t"><b>${esc(s.title)}</b><span class="small muted">${esc(s.sub)}</span></span></button></li>`).join("");
  }
  /** Why Submit is grayed now, in one sentence (its tooltip and its description), or "". */
  function submitWhy() {
    const p = state.preview;
    if (state.running) return "Submitting now.";
    if (caps.network || (p && p.network)) return "Submitting is turned off while MACE GUI is open to the network.";
    if (state.inputs && state.inputs.refusal) return state.inputs.refusal;
    if (state.previewing || !p || state.stale) return "Wait for the preview of what Submit sends.";
    if (Object.values(state.verdicts).some((v) => v && v.status === "refused")) return "A step cannot follow the step before it: see Steps.";
    if (p.code) return "The CLI refused this workflow: its reason is above.";
    if ((p.blocked || []).length) return "These structures already have unfinished steps in a workflow in this folder.";
    if (!(p.n_jobs || 0)) return "Nothing to submit: the preview sent no job (its notes are above).";
    return "";
  }
  function renderFoot() {
    btnBack.disabled = state.sec === 0 || state.running;
    grayWhy(btnBack, btnBack.disabled ? (state.running ? "Submitting now." : "This is the first section.") : "");
    btnNext.hidden = state.sec === SECTIONS.length - 1;
    btnNext.disabled = !state.inputs || state.running;
    grayWhy(btnNext, btnNext.disabled && !btnNext.hidden ? (state.running ? "Submitting now." : "Choose the structures first.") : "");
    btnSubmit.hidden = state.sec !== SECTIONS.length - 1;
    btnSubmit.disabled = !canSubmit();
    grayWhy(btnSubmit, btnSubmit.disabled ? submitWhy() : "");
    const n = state.preview ? state.preview.n_jobs || 0 : 0;
    btnSubmit.textContent = state.running ? "Submitting…" : `Submit ${plural(n, "job")}`;
    d.querySelectorAll("[data-close]").forEach((x) => { x.disabled = state.running; });
  }

  function secInputs() {
    const files = (H.files() || []).filter((f) => /\.(m?cif|d12)$/i.test(f.path || f.name || ""));
    const folders = [...new Set(files.map((f) => dirOf(f.path)))].sort();
    const cur = state.inputs;
    const t0 = state.targets[0];
    let folder = state.folder;
    if (folder === null) folder = cur ? cur.folder_rel : t0 ? (/\.(m?cif|d12)$/i.test(t0) ? dirOf(t0) : t0.replace(/\/$/, "").replace(/^\.$/, "")) : (folders[0] || "");
    const here = files.filter((f) => dirOf(f.path) === folder).sort((a, b) => a.path.localeCompare(b.path, undefined, { numeric: true }));
    const chosen = new Set(cur ? cur.files : []);
    const kind = cur ? cur.type : null;
    let html = `<h3>Structures</h3>
      <p class="wfb-intro">A workflow runs the same chain of calculations for every structure you pick, one after another, without you submitting each step.
        Pick <b>CIF files</b> (MACE writes the first input deck for you; a magnetic CIF, .mcif, gives each site its starting moment) or <b>.d12 decks</b> you already made, from one folder.</p>`;
    html += `<div class="wfb-row"><label class="f" for="wfb-folder">Folder</label><select id="wfb-folder" class="field">
      ${folders.map((f) => `<option value="${esc(f)}"${f === folder ? " selected" : ""}>${esc(f || "this folder")}</option>`).join("")}
      ${folders.includes(folder) ? "" : `<option value="${esc(folder)}" selected>${esc(folder || "this folder")}</option>`}</select>
      <span class="muted small">The workflow's files (plans, inputs, outputs) are written in this folder.</span></div>`;
    if (!here.length) html += `<p class="wfb-empty">No CIF, .mcif or .d12 files in ${esc(folder || "this folder")}. Save a structure as CIF, or pick another folder.</p>`;
    else {
      const nC = here.filter((f) => /\.m?cif$/i.test(f.path)).length, nD = here.length - nC;
      html += `<div class="wfb-pick"><div class="wfb-pick-acts">
        ${nC ? `<button type="button" class="tb-btn-text sm" data-all="cif">All ${plural(nC, "CIF")}</button>` : ""}
        ${nD ? `<button type="button" class="tb-btn-text sm" data-all="d12">All ${plural(nD, "deck")}</button>` : ""}
        <button type="button" class="tb-btn-text sm" data-all="none">None</button></div>
        <ul class="wfb-files">${here.map((f) => {
          const k = /\.m?cif$/i.test(f.path) ? "cif" : "d12";
          const m = cur && (cur.materials || []).find((x) => x.file === f.path);
          const off = kind && kind !== k && chosen.size;
          return `<li><label class="tog${off ? " off" : ""}"><input type="checkbox" data-file="${esc(f.path)}"${chosen.has(f.path) ? " checked" : ""}${off ? ` disabled title="A workflow starts from CIF files or from decks, not both"` : ""}>
            <span class="kb ${k}">${/\.mcif$/i.test(f.path) ? "MCIF" : k.toUpperCase()}</span><span class="mono">${esc(f.name || f.path.split("/").pop())}</span>
            ${m ? `<span class="muted small">→ named <b>${esc(m.material_id)}</b> in MACE</span>` : ""}</label></li>`;
        }).join("")}</ul></div>`;
    }
    if (state.inputsError) html += `<p class="sub-line bad" role="alert">${esc(state.inputsError)}</p>`;
    if (cur && cur.names) html += namesTable(cur);
    if (cur && cur.refusal) html += `<p class="sub-line bad" role="alert" data-part="names-refusal">${esc(cur.refusal)}</p>`;
    if (cur && !cur.refusal) html += `<p class="wfb-ok">${icon("circle-check")}<span>${plural(cur.files.length, cur.type === "cif" ? "CIF file" : "deck")} picked.
      ${cur.type === "cif" ? "The first step converts each CIF to a deck with the settings you choose under Settings." : "The first step runs your decks as they are."}</span></p>`;
    return html;
  }

  /** Files that give one material name (mace.core.names, as the CLI prints it before anything is written): File,
   * Runs as (a CIF's name can be typed; a deck runs under its material name) and Why. */
  function namesTable(cur) {
    const base = (p) => String(p || "").split("/").pop();
    const rows = cur.names.map((x) => {
      const why = [x.why, x.identical_to ? `identical to ${base(x.identical_to)}` : ""].filter(Boolean).join("; ");
      const runs = cur.names_editable
        ? `<input class="field mono" data-runas="${esc(x.file)}" value="${esc(x.runs_as)}" spellcheck="false" aria-label="${esc(`Runs as: ${base(x.file)}`)}">`
        : `<span class="mono">${esc(x.runs_as)}</span>`;
      return `<tr><td class="mono">${esc(base(x.file))}</td><td>${runs}</td><td class="small">${esc(why)}</td></tr>`;
    }).join("");
    return `<div class="wfb-label" id="wfb-names-h">${esc(cur.names_line)}</div>
      <div class="wfb-grid-wrap"><table class="wfb-grid" data-part="names" aria-labelledby="wfb-names-h"><thead><tr><th scope="col">File</th><th scope="col">Runs as</th><th scope="col">Why</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
      ${state.namesError ? `<p class="sub-line bad" role="alert" data-part="names-error">${esc(state.namesError)}</p>` : ""}`;
  }

  function secChain() {
    const t = meta.calc_types || {};
    const cur = seq();
    // in the order of the numbers they show (1 to 9, then 10), each keeping its id (U-055 a)
    const temps = (meta.templates || []).filter((x) => !state.inputs || state.inputs.type !== "d12" || x.sequence[0] === cur[0])
      .map((x, j) => [x, j]).sort((a, b) => ((Number(a[0].num) || Infinity) - (Number(b[0].num) || Infinity)) || a[1] - b[1]).map(([x]) => x);
    let html = `<h3>Steps</h3><p class="wfb-intro">Each structure goes through these steps in order. A step starts by itself when the step it is built from finishes
      (for example the single point (SP) starts from the optimized structure of OPT).</p>`;
    html += `<div class="wfb-label">Start from a ready-made chain</div><div class="wfb-chips" role="radiogroup" aria-label="Ready-made chains">${temps.map((x) =>
      `<button type="button" role="radio" class="wfb-chip${state.draft.template === x.name ? " on" : ""}" aria-checked="${state.draft.template === x.name}" data-template="${esc(x.name)}" title="${esc(x.help)}">
        <b>${x.num ? `${esc(x.num)} - ` : ""}${esc(x.sequence.join(" → "))}</b><span class="small muted">${esc(x.help)}</span></button>`).join("")}</div>`;
    if (state.defaultsError) html += `<p class="sub-line bad" role="alert" data-part="chain-error">This chain cannot run: ${esc(chainError())}</p>`;
    html += `<div class="wfb-label">Your chain${state.draft.template ? "" : " (custom)"}</div><ol class="wfb-chain">${cur.map((s, i) => {
      const k = stepKey(cur, i);
      const par = state.defaults && state.defaults.steps && state.defaults.steps[k] ? state.defaults.steps[k].parent : null;
      const node = `<div class="wfb-node" data-node="${esc(k)}"><span class="wfb-node-n">${i + 1}</span><span class="wfb-node-t"><b>${esc(s)}</b>
        <span class="small muted">${esc((t[baseOf(s)] || {}).name || "")}${i === 0 ? ((t[baseOf(s)] || {}).name ? " · " : "") + "first step" : par ? ` · from ${esc(par.replace(/_\d+$/, ""))}` : ""}${baseOf(s) === "TAU" ? ` · ${state.forms[k] && state.forms[k].n_runs ? esc(plural(state.forms[k].n_runs, "strained SP")) : "4 strained SPs per axis"}` : ""}</span>
        ${codeSelect(k, i, s)}</span>
        ${i > 0 || cur.length > 1 ? `<button type="button" class="icon-btn sm" data-remove="${i}" aria-label="Remove ${esc(s)}" title="Remove this step">${icon("x")}</button>` : ""}</div>`;
      // the link into a step stays on the step's line: a wrapped chain never leaves a chip at the end of the line above
      return `<li class="wfb-link">${i ? edgeChip(k, stepKey(cur, i - 1)) : ""}${node}</li>`;
    }).join("")}</ol>`;
    html += edgeList(cur) + firstNote();
    const next = nextTypes(cur);
    // steps these structures cannot have (ORBITALS from two-component decks): grayed out, the reason as tooltip
    const refused = (state.inputs && state.inputs.refused) || {};
    const kindName = (x) => (t[baseOf(x)] || {}).name || `run in ${otherCodes(baseOf(x)).map((c) => c.label).join(" or ")}`;
    html += `<div class="wfb-row"><label class="f" for="wfb-add">Add a step</label><select id="wfb-add" class="field"><option value="">choose…</option>
      ${next.map((x) => refused[baseOf(x)]
        ? `<option value="${esc(x)}" disabled title="${esc(refused[baseOf(x)])}">${esc(x)}: ${esc(kindName(x))} (not for two-component runs)</option>`
        : baseOf(x) === "TAU" && magSeveral()
          ? `<option value="${esc(x)}" disabled title="${esc(magInfo().tau_refused || "")}" data-mag-grayed="1">${esc(x)}: ${esc(kindName(x))} (not with several orderings)</option>`
          : `<option value="${esc(x)}">${esc(x)}: ${esc(kindName(x))}</option>`).join("")}</select></div>`;
    if (magSeveral() && cur.some((x) => baseOf(x) === "TAU")) html += `<p class="sub-line bad" role="alert" data-part="magnetic-tau">${esc(magInfo().tau_refused || "")}</p>`;
    const refusedNow = [...new Set(cur.map(baseOf))].filter((b) => refused[b]);
    if (refusedNow.length) html += `<p class="sub-line bad" role="alert" data-part="refused-step">${esc(refused[refusedNow[0]])}</p>`;
    // each <dt>/<dd> a child of the <dl> itself (a <div> per pair under display: contents leaves screen readers a
    // term outside its list)
    html += `<dl class="wfb-glossary">${[...new Set(cur.map(baseOf))].map((b) => `<dt>${esc(b)}</dt><dd>${esc((t[b] || {}).help || "")}</dd>`).join("")}</dl>`;
    html += `<div class="wfb-row"><label class="f" for="wfb-label">Name <span class="muted small">(optional)</span></label>
      <input id="wfb-label" class="field" value="${esc(state.draft.label || "")}" placeholder="e.g. perovskites-hse" spellcheck="false" maxlength="64">
      <span class="muted small">Shown in the Workflows view. Letters, digits and . _ + - (no spaces).</span></div>`;
    return html;
  }
  function nextTypes(cur) {
    const t = meta.calc_types || {};
    const have = cur.map(baseOf);
    const out = [];
    for (const [b, v] of Object.entries(t)) {
      if (!cur.length) { if (["OPT", "SP"].includes(b)) out.push(b); continue; }
      const deps = v.depends_on || [];
      if (deps.length && !have.some((h) => deps.includes(h))) continue;
      const n = have.filter((h) => h === b).length;
      if (n && !v.repeatable) continue;
      out.push(n ? `${b}${n + 1}` : b);
    }
    // the kinds only another code runs (MD in LAMMPS): numbered as OPT and SP are (decision 30, a version 2 spec)
    for (const b of [...new Set(CODES.flatMap((c) => c.kinds))].filter((x) => !(x in t))) {
      const n = have.filter((h) => h === b).length;
      out.push(n ? `${b}${n + 1}` : b);
    }
    return out;
  }
  /** The codes other than CRYSTAL that run kind ``b``. */
  const otherCodes = (b) => CODES.filter((c) => c.name !== DEFAULT_CODE && c.kinds.includes(b));

  /* ------------------------------------------------------------ codes per step and the links between them */
  // an edge's status (mace.core.handoff HANDOFF_STATUS) as the chip's class and word
  const EDGE = { ok: ["ok", "OK"], geometry_only: ["geo", "Geometry only"], ask: ["ask", "Question"], refused: ["bad", "Refused"] };
  const edgeId = (k) => `wfb-edge-${k}`.replace(/[^A-Za-z0-9_-]/g, "_");
  /** A chain node's Code select: every code, in the registry's order (CRYSTAL first); a code that does not run
   * the step's kind is grayed with that reason as its text (round 58), never hidden. */
  function codeSelect(k, i, s) {
    if (CODES.length < 2) return "";
    const b = baseOf(s), cur = stepCode(k), id = `wfb-code-${i}`;
    const opts = CODES.map((c) => {
      const can = c.kinds.includes(b);
      return `<option value="${esc(c.name)}"${c.name === cur ? " selected" : ""}${can ? "" : " disabled"}>${esc(c.label || c.short)}${can ? "" : ` (does not run ${esc(b)})`}</option>`;
    }).join("");
    // one element per step's Code row (round 229 item 9): the menu, then an empty hook a later part fills
    return `<span class="wfb-node-code" id="wf-code-row-${esc(k)}"><label class="small muted" for="${id}">Code</label><select id="${id}" class="wfb-code" data-code-step="${esc(k)}"
      aria-label="Code of ${esc(stepName(k))}">${opts}</select><span class="code-row-extra"></span></span>`;
  }
  /** The link into step ``k``: a chip with the edge check's status word (a button to its line below), else an arrow.
   * ``prev`` is the step drawn before it: a link from another step names that step ("from SP"), U-055 c. */
  function edgeChip(k, prev) {
    const v = state.verdicts[k];
    if (!v) return `<span class="wfb-arrow" aria-hidden="true">${icon("chevron-right")}</span>`;
    const [cls, word] = EDGE[v.status] || ["ok", v.status];
    const from = v.parent && v.parent !== prev ? `<span class="wfb-edge-from">from ${esc(String(v.parent).replace(/_\d+$/, ""))}</span>` : "";
    return `<span class="wfb-edge ${cls}" data-edge="${esc(k)}">${from}${icon("chevron-right")}<button type="button" class="wfb-edge-chip" data-edge-go="${esc(k)}"
      aria-label="Link into ${esc(stepName(k))}: ${esc(word)}">${esc(word)}</button></span>`;
  }
  /** Each link's line under the chain: what the check says (the server's words: reason and fix, the notes, the
   * substitutions' banner lines, what is not carried), its questions with their choices (the CLI's default marked;
   * the answer is the step's handoff), and the steps it can put in. */
  function edgeList(cur) {
    const ks = cur.map((s, i) => stepKey(cur, i)).slice(1).filter((k) => state.verdicts[k]);
    if (!ks.length) return "";
    return `<div class="wfb-label">Links between steps</div><ul class="wfb-edges" role="list">${ks.map(edgeRow).join("")}</ul>`;
  }
  function edgeRow(k) {
    const v = state.verdicts[k], s = stepOf(k), ho = s.handoff || {};
    const [cls, word] = EDGE[v.status] || ["ok", v.status];
    const from = `${stepName(v.parent)} (${codeOf(v.parent_code || DEFAULT_CODE).short})`, to = `${stepName(k)} (${codeOf(stepCode(k)).short})`;
    let html = `<li class="wfb-edge-row ${cls}" id="${edgeId(k)}" tabindex="-1" data-edge-row="${esc(k)}"><div class="wfb-edge-h"><span class="wfb-edge-chip static">${esc(word)}</span>
      <b>${esc(from)} → ${esc(to)}</b></div>`;
    for (const r of v.refusals || []) html += `<p class="sub-line bad" data-part="edge-refusal">${esc(r.reason)}${r.fix ? `${/[.!?]$/.test(r.reason) ? "" : "."} Fix: add ${esc(fixName(r.fix))} before ${esc(stepName(k))}.` : ""}</p>`;
    for (const x of v.substitutions || []) html += `<p class="sub-line${x.warning ? " warn" : ""}" data-part="edge-substitution">${esc(x.reason)}</p>`;
    for (const n of v.notes || []) html += `<p class="sub-line" data-part="edge-note">${esc(n)}</p>`;
    if ((v.not_carried || []).length) html += `<p class="sub-line muted" data-part="edge-not-carried">Not carried to ${esc(stepName(k))}: ${esc(v.not_carried.join(", "))}${v.status === "geometry_only" ? " (only the geometry is)" : ""}.</p>`;
    for (const a of v.asks || []) {
      const id = `${edgeId(k)}-${a.id}`, cur = ho[a.id] !== undefined ? ho[a.id] : a.answered;
      html += `<div class="wfb-ask"><label for="${id}">${esc(a.question)}</label><select id="${id}" data-handoff="${esc(a.id)}" data-step="${esc(k)}">
        ${cur === null || cur === undefined ? `<option value="" selected>Not answered${a.id === "md_supercell" ? " (the CLI asks for an answer)" : ` (${esc(a.default)} applies)`}</option>` : ""}
        ${(a.choices || []).map((c) => `<option value="${esc(c)}"${c === cur ? " selected" : ""}>${esc(c)}${c === a.default ? " (the CLI's default)" : ""}</option>`).join("")}</select></div>`;
    }
    // a D3 correction the step's code has no parameters for (the CLI's --handoff-dispersion-drop): shown where the
    // link drops one, as the CLI's banner, and while refuse is set (then the link is refused with the reason)
    if ((v.substitutions || []).some((x) => x.part === "dispersion" && x.step === "dropped") || ho.dispersion_drop) {
      const id = `${edgeId(k)}-dispersion_drop`, cur = ho.dispersion_drop === "refuse" ? "refuse" : "";
      html += `<div class="wfb-ask"><label for="${id}">A dispersion ${esc(stepName(k))} has no parameters for</label><select id="${id}" data-handoff="dispersion_drop" data-step="${esc(k)}">
        ${[["", "drop (the CLI's default)"], ["refuse", "refuse"]].map(([c, t]) => `<option value="${c}"${c === cur ? " selected" : ""}>${t}</option>`).join("")}</select></div>`;
    }
    // an MD run before this step: the frame it starts from (the CLI's --frame; representative when not set)
    if (baseOf(String(v.parent || "").replace(/_\d+$/, "")) === "MD") {
      const id = `${edgeId(k)}-frame`;
      html += `<div class="wfb-ask"><label for="${id}">The frame of ${esc(stepName(v.parent))} that ${esc(stepName(k))} starts from</label>
        <input id="${id}" class="mono" data-handoff="frame" data-step="${esc(k)}" list="${id}-dl" value="${esc(ho.frame || "")}" placeholder="representative (the CLI's default)" spellcheck="false" autocomplete="off">
        <datalist id="${id}-dl">${["representative", "last", "sample:3", "-1"].map((x) => `<option value="${x}"></option>`).join("")}</datalist>
        <span class="muted small">representative, last, a frame number N (negative counts from the end) or sample:K</span></div>`;
    }
    for (const x of v.inserts || []) {
      html += `<p class="wfb-insert"><button type="button" class="tb-btn-text sm" data-insert="${esc(k)}" data-what="${esc(x)}">Insert ${esc(fixName(x))} before ${esc(stepName(k))}</button>
        <span class="muted small">${v.status === "ask" ? "Leave it out and the CLI's answer applies (it puts that step in itself)." : "The check above asks for it."}</span></p>`;
    }
    return html + `</li>`;
  }
  /** "SP@crystal" as the builder names it: "SP (CRYSTAL)". */
  function fixName(x) {
    const [kind, code] = String(x).split("@");
    return code ? `${kind} (${codeOf(code).short})` : kind;
  }
  /** Why the chain cannot run, in the step cards' words (R456-F-13): a refused link as its line under the chain says
   * it (the step's name and the fix in words, not the spec's keys); any other refusal in the CLI's words. */
  function chainError() {
    const k = Object.keys(state.verdicts).find((x) => state.verdicts[x] && state.verdicts[x].status === "refused");
    const r = k && (state.verdicts[k].refusals || [])[0];
    if (!r) return state.defaultsError;
    const [kind, code] = String(r.fix || "").split("@");
    const fix = code ? `a ${codeOf(code).label} ${kind}` : kind;        // Setup's code label (CRYSTAL23)
    return `${stepName(k)}: ${r.reason}${r.fix ? `${/[.!?]$/.test(r.reason) ? "" : "."} Fix: add ${fix} before it.` : ""}`;
  }
  /** Put the step a link asks for (``what`` = "KIND@code") right before ``k``: it takes the code, and the link's
   * answers go with the link, now into the new step (as the CLI moves them when it puts an OPT in itself). */
  function insertBefore(k, what) {
    const [kind, code] = String(what).split("@");
    const at = keys().indexOf(k);
    if (at < 0 || !kind) return;
    const n = seq().filter((x) => baseOf(x) === kind).length;
    const name = n ? `${kind}${n + 1}` : kind;
    const moved = stepOf(k).handoff ? { ...stepOf(k).handoff } : null;
    insertStep(at, name);
    const nk = keys()[at], child = keys()[at + 1];
    if (code && code !== DEFAULT_CODE) stepOf(nk).code = code;
    if (moved) {
      delete moved.freq_geometry;
      if (Object.keys(moved).length) stepOf(nk).handoff = moved;
      delete stepOf(child).handoff;
    }
  }
  /** A step's code changed: that step's own settings (options, the CRYSTAL form's answers) start again. */
  function setCode(k, code) {
    const s = stepOf(k);
    for (const x of ["options", "kept", ...SPEC_FIELDS]) delete s[x];
    if (code === DEFAULT_CODE) delete s.code; else s.code = code;
    delete state.forms[k];
  }

  function secSettings() {
    const ks = keys();
    if (!state.formStep || !ks.includes(state.formStep)) state.formStep = ks[0];
    const k = state.formStep, i = ks.indexOf(k);
    const defs = (state.defaults && state.defaults.steps) || {};
    let html = `<h3>Settings</h3><p class="wfb-intro">Each step is set up the way Calculation Setup sets up one deck: these are the CLI's own questions.
      Leave a step as it is to use the defaults (the first step) or to keep the settings of the step it is built from (later steps).</p>`;
    // (a list's own role: an explicit role="list" here is one axe does not allow on these lists, FR-A-27)
    html += `<div class="wfb-split"><ul class="wfb-steplist">${ks.map((x) => {
      const s = state.draft.steps[x] || {};
      // an opened spec's Magnetic order rule is the spec's until one of its rows is changed
      const rule = x === ks[0] && stepCode(x) === DEFAULT_CODE ? (state.draft.magnetic_spec || {}).answers : null, mag = magneticOf(s.answers);
      const sorted = (y) => JSON.stringify(Object.entries(y || {}).sort());
      const magChanged = sorted(mag) !== sorted(rule);
      const ch = magChanged || (s.kept ? specChanged(s) : !!(s.settings_text || s.method || socOn(s) || Object.keys(s.answers || {}).length > Object.keys(mag).length || Object.keys(s.tau || {}).length
        || Object.keys(s.module || {}).length || Object.keys(s.options || {}).length
        || (s.relaxation_time !== undefined && s.relaxation_time !== null && s.relaxation_time !== "default")));
      const o = defs[x] ? defs[x].settings_origin : "";
      const word = ch ? "changed" : s.kept || rule ? "from the spec" : x === ks[0] ? (state.inputs && state.inputs.type === "d12" ? "your decks" : "defaults") : (/opt2d3|TAU/.test(o) ? "defaults" : "inherited");
      const code = stepCode(x) !== DEFAULT_CODE ? ` · ${codeOf(stepCode(x)).label}` : "";
      return `<li><button type="button" class="wfb-stepbtn${x === k ? " on" : ""}" data-form="${esc(x)}" aria-current="${x === k}">
        <b>${esc(stepName(x))}${esc(code)}</b><span class="su-badge ${ch ? "changed" : "default"}">${esc(word)}</span></button></li>`;
    }).join("")}</ul><div class="wfb-form" data-step="${esc(k)}">`;
    const r = state.forms[k];
    const s = stepOf(k);
    if (s.kept) html += specNote(k, s, r);
    if (state.formError[k]) html += `<p class="sub-line bad" role="alert">${esc(state.formError[k])}</p>`;
    if (!r && state.formError[k] && !state.formBusy[k]) {
      // the CLI refused (the alert above says why): no spinner; Try Again asks once more
      html += `<p><button type="button" class="tb-btn-text sm" data-form-retry="${esc(k)}">Try Again</button></p>`;
    } else if (!r) {
      html += `<div class="su-loading"><span class="spinner"></span><span>Asking the CLI for ${esc(stepName(k))}'s settings…</span></div>`;
      if (!state.formBusy[k] && !state.formError[k]) setTimeout(() => loadForm(k), 0);
    } else {
      for (const w of ((defs[k] || {}).warnings || [])) html += `<p class="sub-line warn" data-part="soc-warning">${esc(w)}</p>`;
      if (r.mode === "code") {
        html += codeStepForm(k, r);
      } else if (r.mode === "tau") {
        html += tauForm(k, r);
      } else if (r.mode === "module") {
        html += moduleForm(k, r);
      } else if (r.mode === "spec") {
        // the spec's settings of this step are not the form's to show: what runs is the entry above
        if (r.refusal) html += `<p class="sub-line bad" role="alert">${esc(r.refusal)}</p>`;
        if (r.deck) html += `<details class="wfb-det" open><summary>Projected ${esc(stepName(k))} deck for ${esc(r.material_id || "the first structure")}</summary><pre class="wfb-pre mono">${esc(r.deck)}</pre></details>`;
      } else if (r.mode === "deck") {
        html += `<p class="wfb-note2">${icon("info")}<span>${esc(r.note || "")} Change a deck in Calculation Setup or in the editor before starting the workflow.</span></p>
          <details class="wfb-det"><summary>${esc(r.deck_name)}</summary><pre class="wfb-pre mono">${esc(r.deck || "")}</pre></details>`;
        // your decks have no form document: their SOC switch stays the builder's own, only where SOC can be set
        if ((r.soc_group || {}).applies) html += socGroup(k, r);
      } else {
        const cmd = r.mode === "cif2d12" ? "mace convert" : r.mode === "opt2d12" ? "mace opt2d12" : "mace opt2d3";
        if (r.mode === "opt2d12") html += `<p class="wfb-note2">${icon("info")}<span>${esc(stepName(k))} starts from each structure's ${esc(stepName(r.parent))} result and keeps its settings.
          Each setting below says “inherited” and shows ${esc(stepName(r.parent))}'s value; change one to override it for this step only (Reset goes back to the inherited value).
          You can change the method, the basis set, the DFT grid, the SCF settings and the k-point mesh${r.editable && r.editable.includes("opt_type") ? ", and the optimization type and convergence," : r.editable && r.editable.includes("freq_template") ? ", and the frequency settings," : ""} here; everything else stays as the structure's own ${esc(r.parent.replace(/_\d+$/, ""))} had it.</span></p>`;
        else if (r.standin) html += `<p class="wfb-note2">${icon("info")}<span>Shown for ${esc(r.material_id)}, from a stand-in of its ${esc(stepName(r.parent))} output (no step has run yet).
          The same settings apply to every structure.${r.static_kpath_note ? " " + esc(r.static_kpath_note) : ""}</span></p>`;
        else html += `<p class="wfb-note2">${icon("info")}<span>The settings the workflow converts every CIF with (${esc(cmd)}), shown for ${esc(r.material_id)}.
          They start from the workflow's defaults${s.kept ? " with the spec's settings" : ""}; what you change here is all that differs.</span></p>`;
        html += relaxGroup(k, r);
        // the step's form document (PX-F2: Setup's, adapted for this step by the server), drawn after the section's HTML
        if (r.optionform) html += `<div class="wfb-cryform" data-cry-form="${esc(k)}"></div>`;
        html += magChoice(k, r);
        html += socNotes(k, r);
        const n = Object.keys(s.answers || {}).length;
        html += `<div class="wfb-row">${n && !s.kept ? `<button type="button" class="tb-btn-text sm" data-reset-all="1">Reset ${plural(n, "change")}</button>` : ""}
          ${state.formBusy[k] ? `<span class="spinner sm"></span><span class="muted small">Updating…</span>` : ""}</div>`;
        if (r.deck) html += `<details class="wfb-det"><summary>${r.standin ? "Projected" : "The"} ${esc(stepName(k))} deck for ${esc(r.material_id || "the first structure")}</summary><pre class="wfb-pre mono">${esc(r.deck)}</pre></details>`;
      }
    }
    html += `</div></div>`;
    return html;
  }

  /** A step opened from a spec: what the spec sets on it, at the top of its settings (they are the step's own, each
   * marked "from the spec" on its row), and the two ways back: the spec's settings, or none of them. */
  function specNote(k, s, r) {
    const e = s.kept.entry || {}, names = s.kept.labels || Object.keys(e), more = s.kept.more || {}, closed = r && r.mode === "spec";
    const changed = specChanged(s), set = names.length > 0;
    const first = k === keys()[0];
    const own = first || (r && r.mode === "opt2d3") ? "MACE's defaults" : "the inherited settings";
    let html = `<div class="wfb-kept" data-part="kept"><p class="wfb-note2">${icon("info")}<span>${set ? `<b>Set by the spec:</b> ${esc(names.join(", "))}. ` : ""}${closed
      ? `${esc(stepName(k))} runs with them as the spec has them; this form cannot change them.`
      : !set ? "The spec's note of this step is written back with it."
        : changed ? "You changed a setting of this step; the spec's other settings stay." : "Change any setting below; the spec's other settings stay."}</span></p>`;
    for (const [n, v] of Object.entries(more)) html += `<p class="sub-line" data-part="kept-more">Not in this form, written as the spec has it: <span class="mono">${esc(n)}: ${esc(JSON.stringify(v))}</span></p>`;
    if (set) html += `<div class="wfb-row">${changed ? `<button type="button" class="tb-btn-text sm" data-spec-back="1">Back to the Spec's Settings</button>` : ""}
      <button type="button" class="tb-btn-text sm" data-spec-drop="1" title="Leave out what the spec sets on this step">Use ${esc(own === "MACE's defaults" ? "MACE's Defaults" : "the Inherited Settings")}</button></div>`;
    return `${html}<details class="wfb-det"><summary>The spec's settings of ${esc(stepName(k))}</summary><pre class="wfb-pre mono">${esc(JSON.stringify(e, null, 2))}</pre>
        ${Object.entries(s.kept.files || {}).map(([n, t]) => `<div class="wfb-label sm mono">${esc(n)}</div><pre class="wfb-pre mono">${esc(t)}</pre>`).join("")}</details></div>`;
  }

  /** Another code's step (D-2): that code's form as GUI Setup draws it (schema_form.js, mounted after the section is
   * drawn), the edge's banner lines (decision 43: the substitutions, in the server's words) and what it says. Its
   * values are the step's options (spec keys), never CRYSTAL's answers. */
  function codeStepForm(k, r) {
    const v = r.verdict || {}, s = stepOf(k);
    let html = `<p class="wfb-note2">${icon("info")}<span>${esc(stepName(k))} runs in ${esc(r.code_label)}: its settings are ${esc(r.code_label)}'s own form, as Calculation Setup shows it${state.inputs && state.inputs.type === "cif" ? " for the first structure" : ""}.
      ${r.parent ? `The values ${esc(stepName(r.parent))} hands on are this step's defaults (parent-mapped); change one to set it for this step only.` : ""}</span></p>`;
    if (v.error) html += `<p class="sub-line bad" role="alert" data-part="code-verdict-error">${esc(v.error)}</p>`;
    for (const x of v.substitutions || []) html += `<p class="sub-line${x.warning ? " warn" : ""}" data-part="code-substitution">${esc(x.reason)}</p>`;
    for (const n of v.notes || []) html += `<p class="sub-line" data-part="code-note">${esc(n)}</p>`;
    for (const x of v.refusals || []) html += `<p class="sub-line bad" data-part="code-refusal">${esc(x.reason)}</p>`;
    if (r.note) html += `<p class="sub-line" data-part="code-form-note">${esc(r.note)}</p>`;
    html += `<div class="wfb-codeform" data-code-form="${esc(k)}"></div>`;
    const n = Object.keys(s.options || {}).length;
    html += `<div class="wfb-row">${n ? `<button type="button" class="tb-btn-text sm" data-options-reset="1">Reset ${plural(n, "change")}</button>` : ""}
      ${state.formBusy[k] ? `<span class="spinner sm"></span><span class="muted small">Updating…</span>` : ""}</div>`;
    return html;
  }
  let SF = null;           // setup/schema_form.js, loaded with the first code step drawn
  /** Draw the code step's form into its host (after the section's HTML is in place). */
  function mountCodeForm() {
    const host = sec.querySelector("[data-code-form]");
    if (!host) return;
    const k = host.dataset.codeForm, r = state.forms[k];
    if (!r || !r.form) return;
    if (!SF) {
      host.innerHTML = `<p class="su-note"><span>Loading the form…</span></p>`;
      import("../setup/schema_form.js").then((m) => { SF = m; if (state.sec === 2) render(); }, (e) => { state.formError[k] = e.message; render(); });
      return;
    }
    const s = stepOf(k);
    SF.render(host, formPart(r.form), s.options || {}, (values) => {
      s.options = JSON.parse(JSON.stringify(values || {}));
      if (!Object.keys(s.options).length) delete s.options;
      changed("settings"); loadForm(k);
    }, {
      // the display questions (QE's Method type) are rows as in GUI Setup; a display question is never recorded
      onAxis: () => {},
    });
  }

  /** A value of row `row` that the step has with nothing changed: no answer (the first step: the chain's value; a
   * later or properties step: the row's default, model.js isDefault). */
  const plainValue = (r, row, v) => v === "" || (r.mode === "cif2d12" ? String((r.base_values || {})[row.id] ?? "") === v : M.isDefault(row, v));
  /** A switch whose field names its own words (the builder's SOC switch: On / Off) shows them in place of Yes / No. */
  function switchWords(host, fields) {
    for (const f of fields) {
      if (!Array.isArray(f.switch_words)) continue;
      const c = host.querySelector(`.sf-field[data-key="${CSS.escape(f.key)}"] .sf-ctl input[type='checkbox']`);
      const w = c && c.parentElement.querySelector(".sf-yn");
      if (!w) continue;
      const say = () => { w.textContent = c.checked ? f.switch_words[0] : f.switch_words[1]; };
      say();
      c.addEventListener("change", say);
    }
  }
  /** A CRYSTAL step's values as its form document holds them (model.js valuesOf): the step's answers, and its SOC
   * choices as the settings-file keys they are. A row the builder posts among the answers that the document posts as
   * a patch (the k-point mesh of a later step) is read from the answers too. */
  const cryValues = (r, s) => ({ ...M.valuesOf(r, s.answers || {}, { ...(s.answers || {}), ...(s.patches || {}), ...socPatches(s) }, {}),
    ...magneticOf(s.answers) });
  /** Load setup/schema_form.js once for the step forms (a CRYSTAL or module step's), then draw the form host in
   * place: never the whole section, which would replace the step's other controls while they are in use (the TAU
   * rows' relaxation-time list), and once per host (one load, one callback). */
  let formCode = null;
  function loadFormCode(k) {
    if (formCode) return;
    formCode = import("../setup/schema_form.js").then((m) => { SF = m; if (state.sec === 2) { mountCryForm(); mountModForm(); } },
      (e) => { formCode = null; state.formError[k] = e.message; render(); });
  }
  /** Draw a CRYSTAL step's form document (PX-F2, U-022) into its host: the step's `optionform`, which the server adapts
   * for the builder (workflow_build.workflow_form: the chain's defaults, read-only rows with their reasons, the SOC
   * rules), drawn as Calculation Setup draws CRYSTAL's rows. */
  function mountCryForm() {
    const host = sec.querySelector("[data-cry-form]");
    if (!host) return;
    const k = host.dataset.cryForm, r = state.forms[k];
    if (!r || !r.optionform) return;
    if (!SF) {
      host.innerHTML = `<p class="su-note"><span>Loading the form…</span></p>`;
      loadFormCode(k);
      return;
    }
    const doc = r.optionform;
    // a later SCF step: the menus the CLI asks on the way to a field (functional category) are not fields of their own
    const fields = (doc.fields || []).filter((f) => !(r.mode === "opt2d12" && String(f.key).startsWith("q:")));
    const vals = cryValues(r, stepOf(k));
    SF.render(host, { ...doc, fields }, vals, (next) => cryChange(k, next),
      { tiers: true, numbers: true, unitsAfter: true, defaultLine: "all", tierKey: "workflow", magneticBatch: true });
    switchWords(host, fields);
    // the lines the rows had under their default line: the help, the field's note, the automatic k-point mesh
    for (const f of fields) {
      const x = host.querySelector(`.sf-field[data-key="${CSS.escape(f.key)}"]`);
      if (!x) continue;
      const meta = x.querySelector(":scope > .sf-meta"), lab = x.querySelector(":scope > label");
      if (f.help && !f.grayed && (meta || lab)) (meta || lab).insertAdjacentHTML("afterend", `<p class="sf-meta sf-fnote sf-help">${esc(f.help)}</p>`);
      if (f.note) x.insertAdjacentHTML("beforeend", `<p class="sf-meta sf-fnote" data-part="field-note">${esc(f.note)}</p>`);
      const row = (r.form || []).find((y) => y.id === f.key);
      const box = row ? x.querySelector(".sf-ctl input[data-part]:not([type='checkbox']):not([type='hidden'])") : null;
      // a step's text box holds the value the step has with nothing changed, as the builder's own row did (the form
      // draws a text row's default as a placeholder only): the first step's chain value, a later step's inherited
      // one, a properties step's MACE default; an empty box says what it means ("Not set: every atom moves"); a
      // read-only row as well (it posts nothing). The held value is no override (cryChange: plainValue). A row the
      // builder drew as a menu (the first step's k-point mesh: "From the structure" / "Custom") keeps Setup's box with
      // the structure's mesh as its placeholder.
      const dv = f.default && f.default.value;
      if (box && (f.type === "str" || f.type === "text") && !(f.key in vals) && !(row.choices || []).length) {
        if (box.value === "" && dv !== null && dv !== undefined && plainValue(r, row, String(dv))) {
          box.value = String(dv);
          box.placeholder = row.unset ? `Not set: ${row.unset}` : "";
        } else if (row.unset) box.placeholder = `Not set: ${row.unset}`;
      }
      if (!box) continue;
      if (row.auto_mesh) box.placeholder = row.auto_mesh;
      // the values the row offers besides typing one (the k-point mesh: auto, the inherited mesh)
      if ((row.suggestions || []).length && !f.grayed) {
        box.setAttribute("list", `${box.id}-dl`);
        box.insertAdjacentHTML("afterend", `<datalist id="${esc(box.id)}-dl">${row.suggestions.map((v) => `<option value="${esc(v)}"></option>`).join("")}</datalist>`);
      }
    }
  }
  /** A change in a CRYSTAL step's form: each changed key goes back where the builder keeps it, as its rows wrote it. An
   * answer is kept only when it differs from the step's value with nothing changed (the first step: the chain's value;
   * a later step: the step before's), a yes/no as Yes or No; the SOC keys into the step's SOC choices; the GUESSP
   * restart into the workflow's execution.guessp_restart. (model.js applyValues would post a settings-file row as a
   * patch and a yes/no as true or false: the step's stored keys stay the builder's.) */
  function cryChange(k, next) {
    const s = stepOf(k), r = state.forms[k];
    if (!r || !r.optionform) return;
    const was = cryValues(r, s);
    const grayed = new Set((r.optionform.fields || []).filter((f) => typeof f.grayed === "string").map((f) => f.key));
    // a row that held its default (a box filled with it, a switch drawn at it) and still holds it is no change
    const dflt = Object.fromEntries((r.optionform.fields || []).map((f) => [f.key, ((f.default || {}).value)]));
    const held = (x, v) => was[x] === undefined && dflt[x] !== null && dflt[x] !== undefined && v !== undefined
      && String(v && typeof v === "object" && "value" in v ? v.value : v) === String(dflt[x]);
    const keys = [...new Set([...Object.keys(was), ...Object.keys(next)])]
      .filter((x) => !grayed.has(x) && JSON.stringify(was[x]) !== JSON.stringify(next[x]) && !held(x, next[x]));
    if (!keys.length) return;
    const first = r.mode === "cif2d12";
    let settings = false;
    for (const key of keys) {
      const raw = next[key];
      const v0 = raw && typeof raw === "object" && !Array.isArray(raw) && "value" in raw ? raw.value : raw;
      if (key === "soc" || M.SOC_SUB.includes(key)) { socKey(k, key, v0); settings = true; continue; }
      if (key.startsWith(MAG)) {
        // a Magnetic order row: its value as the form holds it (an unset row or a No: no answer)
        s.answers = s.answers || {};
        if (v0 === undefined || v0 === null || v0 === "" || v0 === false || (typeof v0 === "object" && !Object.keys(v0).length)) delete s.answers[key];
        else s.answers[key] = v0;
        settings = true; continue;
      }
      const f = (r.form || []).find((x) => x.id === key);
      if (!f) continue;
      if (f.ex) { (state.draft.execution || (state.draft.execution = {}))[f.ex] = v0 === true; continue; }
      s.answers = s.answers || {};
      const v = v0 === undefined || v0 === null ? "" : f.kind === "yesno" ? ([true, "y", "Yes", "yes"].includes(v0) ? "Yes" : "No") : String(v0).trim();
      // back to the value the step has with nothing changed (or Reset, or an emptied box): no answer at all
      // (a value the opened spec sets itself stays one, whatever the step before has)
      const spec = v !== "" && String((((s.kept || {}).seed || {}).answers || {})[f.id] ?? "") === v;
      const plain = !spec && (v === "" || (first ? String((r.base_values || {})[f.id] ?? "") === v : M.isDefault(f, v)));
      if (plain) delete s.answers[f.id]; else s.answers[f.id] = v;
      settings = true;
    }
    if (!Object.keys(s.answers || {}).length) { s.method = null; if (!s.kept) s.settings_text = null; }
    changed(settings ? "settings" : "resources"); loadForm(k);
  }
  /** One SOC key of a step's form: the switch (on: a basis the server works out for the SOC deck, as before), the ECP
   * route (STUTSC, or the official SOC basis in place of the ECP's terms) and SMEAR, the keys of opt2d12's settings file. */
  function socKey(k, key, v) {
    const s = stepOf(k);
    if (key === "soc") { socEdit({ dataset: { soc: "soc" }, checked: v === true }, false); return; }
    // the switch is off: its rows hold no choice (the same change's switch to Off cleared them)
    if (!socOn(s)) return;
    const x = s.soc = s.soc || {};
    if (key === "soc_ecp") { delete x.soc_basis; if (v === "stutsc") x.soc_ecp = "stutsc"; else delete x.soc_ecp; }
    else if (key === "soc_basis") { if (v) { x.soc_basis = v; delete x.soc_ecp; } else delete x.soc_basis; }
    else if (v === undefined || v === null || v === "") delete x[key];
    else x[key] = v;
  }
  /** A module step's values as its form document holds them: the step's module block (Nuclear relaxation as its
   * choice, PRINT off as false, a list as the text its box takes). */
  const modShown = (v) => (Array.isArray(v) ? v.map((x) => (Array.isArray(x) ? x.join(" ") : x)).join(Array.isArray(v[0]) ? "; " : " ") : v);
  function modValues(r, s) {
    const m = s.module || {}, out = {};
    for (const f of (r.optionform || {}).fields || []) {
      if (f.key === "relax") { if (m.nuchess) out.relax = "nuchess"; else if (m.clampion) out.relax = "clampion"; }
      else if (f.key === "print") { if (m.print === false) out.print = false; }
      else if (Object.prototype.hasOwnProperty.call(m, f.key)) out[f.key] = modShown(m[f.key]);
    }
    return out;
  }
  /** Draw a module step's form document (setup.py module_form: the module's settings, as Calculation Setup draws them). */
  function mountModForm() {
    const host = sec.querySelector("[data-mod-form]");
    if (!host) return;
    const k = host.dataset.modForm, r = state.forms[k];
    if (!r || !r.optionform) return;
    if (!SF) {
      host.innerHTML = `<p class="su-note"><span>Loading the form…</span></p>`;
      loadFormCode(k);
      return;
    }
    SF.render(host, r.optionform, modValues(r, stepOf(k)), (next) => {
      const s = stepOf(k), was = modValues(r, s);
      const keys = [...new Set([...Object.keys(was), ...Object.keys(next)])].filter((x) => JSON.stringify(was[x]) !== JSON.stringify(next[x]));
      if (!keys.length) return;
      for (const key of keys) moduleSet(s, key, ((r.optionform.fields || []).find((f) => f.key === key) || {}).type, next[key]);
      changed("settings"); loadForm(k);
    }, { tiers: true, numbers: true, unitsAfter: true, defaultLine: "all", tierKey: "workflow" });
  }
  /** What the CLI says about a SOC step (shown under its form): the basis the SOC deck is written with, its SOC problems
   * and the lines it changes for SOC. */
  function socNotes(k, r) {
    const g = r.soc_group || {}, s = stepOf(k);
    if (!g.applies || !socOn(s)) return "";
    let html = "";
    if (g.basis && g.basis.note) html += `<p class="wfb-soc-why sm" data-part="soc-basis">${icon("info")}<span>${esc(g.basis.note)}</span></p>`;
    for (const p of (r.problems || []).filter((x) => x.field === "soc")) html += `<p class="sub-line ${p.severity === "error" ? "bad" : "warn"}"${p.severity === "error" ? ' role="alert"' : ""} data-part="soc-${p.severity}">${esc(p.message)}</p>`;
    const sr = r.soc || {};
    if ((sr.changes || []).length) html += `<details class="wfb-det"><summary>What the CLI changes for SOC (${sr.changes.length})</summary><pre class="wfb-pre mono" data-part="soc-changes">${esc(sr.changes.join("\n"))}</pre></details>`;
    return html;
  }

  /** TRANSPORT's Relaxation time group: CRYSTAL's 10 fs, a value, or τ from a TAU step before it. */
  function relaxGroup(k, r) {
    const g = r.relaxation;
    if (!g) return "";
    const s = stepOf(k), id = `wfb-rt-${k}`.replace(/[^A-Za-z0-9_-]/g, "_");
    const v = g.value === "auto" ? "auto" : typeof s.relaxation_time === "number" ? "fixed" : "default";
    const help = v === "auto" ? `τ from ${stepName(g.tau_step)}: strained single points of the SP, fitted to the deformation potential. When τ cannot be computed (a metal, failed runs, no effective mass) TRANSPORT runs with 10 fs and the reason is recorded.`
      : v === "fixed" ? "A τ you know (from mace tau fit, or a measured mobility). σ and κ scale with τ; the Seebeck coefficient does not."
        : "CRYSTAL's default RELAXTIM. σ and κ scale with τ; the Seebeck coefficient does not.";
    return `<div class="su-sec" data-sec="relaxation"><div class="wfb-sec-h">Relaxation time</div><div class="su-rows">
      <div class="su-row${v === "default" ? "" : " changed"}"><label class="su-l" for="${id}">RELAXTIM</label><div class="su-ctl">
        <select id="${id}" data-relax="mode">${[["default", "Default (10 fs)"], ["fixed", "Fixed"], ["auto", "From deformation potentials"]].map(([x, l]) =>
          x === "auto" && x !== v && magSeveral() ? `<option value="${x}" disabled title="${esc(magInfo().tau_refused || "")}" data-mag-grayed="1">${l} (not with several orderings)</option>`
            : `<option value="${x}"${x === v ? " selected" : ""}>${l}</option>`).join("")}</select>
        ${v === "fixed" ? `<input id="${id}-fs" class="mono" data-relax="fs" value="${esc(s.relaxation_time)}" aria-label="Relaxation time in fs" spellcheck="false"><span class="su-unit">fs</span>` : ""}</div>
        <div class="su-meta"><span class="su-badge ${v === "default" ? "default" : "changed"}">${v === "default" ? "default" : v === "auto" ? "automatic" : "set here"}</span><span class="su-h">${esc(help)}</span></div></div></div></div>`;
  }

  /** A TAU step's settings: what it runs, its options (each with its default) and what it is missing. */
  function tauForm(k, r) {
    const s = stepOf(k), o = r.options || {}, d = r.defaults || {}, set = s.tau || {};
    const id = (x) => `wfb-tau-${x}-${k}`.replace(/[^A-Za-z0-9_-]/g, "_");
    const row = (f, label, ctl, hint) => `<div class="su-row${f in set ? " changed" : ""}" data-row="tau-${f}"><label class="su-l" for="${id(f)}">${esc(label)}</label><div class="su-ctl">${ctl}</div>
      <div class="su-meta"><span class="su-badge ${f in set ? "changed" : "default"}">${f in set ? "changed" : "default"}</span>${f in set ? `<button type="button" class="su-reset" data-tau-reset="${f}" aria-label="Reset ${esc(label)}">Reset</button>` : ""}<span class="su-h">${esc(hint)}</span></div></div>`;
    const txt = (f, v) => `<input id="${id(f)}" class="mono" data-tau="${f}" value="${esc(v)}" spellcheck="false" autocomplete="off">`;
    let html = r.refusal ? `<p class="sub-line bad" role="alert">${esc(r.refusal)}</p>`
      : `<p class="wfb-note2">${icon("info")}<span>${esc(plural(r.n_runs, "strained single point"))} per structure (${esc((r.axes || []).join(", "))}: ${esc(r.axes_reason || "")}), shown for ${esc(r.material_id)}.
        They run ${(r.masses || []).length ? `beside ${esc(r.masses.join(" and "))} ` : ""}with the SP's resources and 1.5× its time limit; when all have finished, E1, C and the masses give τ${r.transport ? ` for ${esc(stepName(r.transport))}` : ""}.</span></p>`;
    if (!r.transport) html += `<p class="sub-line warn">No TRANSPORT step after this one: τ is computed and saved (tau_summary.json), nothing runs with it.</p>`;
    if (!(r.masses || []).length && o.m_star === "auto") html += `<p class="sub-line warn" data-part="tau-masses">The effective masses come from BAND and DOSS, and this chain has neither: τ falls back to ${esc(o.fallback_fs)} fs.
      <button type="button" class="tb-btn-text sm" data-add-masses="1">Add BAND and DOSS</button> or set m* below.</p>`;
    html += `<div class="su-sec" data-sec="tau"><div class="wfb-sec-h">Relaxation time (deformation potentials)</div><div class="su-rows">`;
    html += row("carrier", "Carrier", `<select id="${id("carrier")}" data-tau="carrier">${[["auto", "Auto (electrons unless MACE knows the doping)"], ["electron", "Electrons"], ["hole", "Holes"]].map(([x, l]) =>
      `<option value="${x}"${o.carrier === x ? " selected" : ""}>${l}</option>`).join("")}</select>`, "RELAXTIM is one number: τ of this carrier along the first axis. Every carrier and axis is saved.");
    html += row("axes", "Axes", txt("axes", o.axes === "auto" ? "auto" : (o.axes || []).join(" ")), "auto: from the symmetry (x for cubic; x z for tetragonal or hexagonal), or x y z");
    html += row("strains", "Strains", txt("strains", (o.strains || []).join(" ")), "fractions (0.01 is 1%), the unstrained run is added");
    html += row("m_star", "m*", txt("m_star", o.m_star), "auto: from the workflow's BAND and DOSS runs, or a mass in mₑ");
    html += row("fallback_fs", "Fallback τ", `${txt("fallback_fs", o.fallback_fs)}<span class="su-unit">fs</span>`, "used when τ cannot be computed, with the reason recorded");
    html += row("strict", "Hold TRANSPORT", `<span class="su-switch"><input type="checkbox" role="switch" id="${id("strict")}" data-tau="strict" aria-checked="${!!o.strict}"${o.strict ? " checked" : ""}><span aria-hidden="true">${o.strict ? "Yes" : "No"}</span></span>`,
      "when τ falls back, the E1 fit is poor (R² < 0.9) or numerical noise makes C uncertain, TRANSPORT is not run");
    return html + `</div></div>`;
  }

  /** An ELASTIC, EOS, QHA or CPHF step: the module block (Calculation Setup's module fields, the CLI's
   * --elastic-settings keys), each field with its default, and the deck mace opt2d12 writes from a stand-in. */
  function moduleForm(k, r) {
    const s = stepOf(k), set = s.module || {};
    const mode = (r.modes || []).find((m) => m.mode === r.module) || (r.modes || [])[0] || { keys: [], mode: r.module };
    const keys = new Set(mode.keys || []);
    const id = (x) => `wfb-mod-${x}-${k}`.replace(/[^A-Za-z0-9_-]/g, "_");
    const isSet = (f) => (f === "relax" ? "nuchess" in set || "clampion" in set : f in set);
    const row = (f, label, ctl, hint) => `<div class="su-row${isSet(f) ? " changed" : ""}" data-row="mod-${f}"><label class="su-l" for="${id(f)}">${esc(label)}</label><div class="su-ctl">${ctl}</div>
      <div class="su-meta"><span class="su-badge ${isSet(f) ? "changed" : "default"}">${isSet(f) ? "changed" : f === "print" ? "MACE default" : "CRYSTAL default"}</span>${isSet(f) ? `<button type="button" class="su-reset" data-mod-reset="${f}" aria-label="Reset ${esc(label)}">Reset</button>` : ""}<span class="su-h">${esc(hint)}</span></div></div>`;
    let html = `<p class="wfb-note2">${icon("info")}<span>${esc(stepName(k))} starts from each structure's ${esc(stepName(r.parent))} result: mace opt2d12 writes the ${esc(baseOf(r.calc_type))} deck
      with its geometry, functional, basis set and SCF settings (SCF TOLDEE at least ${esc(r.toldee)}, MAXCYCLE at least 200). Nothing is built from this step. Shown for ${esc(r.material_id)}, from a stand-in of its ${esc(stepName(r.parent))} output.</span></p>`;
    if (r.refusal) html += `<p class="sub-line bad" role="alert" data-part="module-refusal">${esc(r.refusal)}</p>`;
    // the module's settings: its form document (setup.py module_form, adapted by workflow_build.module_form), drawn
    // after the section's HTML; the six DEFORM boxes stay the builder's own (no field type draws them)
    if (mode.what) html += `<p class="su-note su-mod-what">${icon("info")}<span>${esc(mode.what.charAt(0).toUpperCase() + mode.what.slice(1))}. ${esc(mode.manual || "")}.${mode.pcrystal_only ? " Runs with Pcrystal only (not MPPcrystal)." : ""}</span></p>`;
    if (r.optionform) html += `<div class="wfb-modform" data-mod-form="${esc(k)}"></div>`;
    const deform = MODULE_FIELDS.find((x) => x[2] === "deform");
    if (deform && keys.has(deform[0])) {
      const on = Array.isArray(set.deform) ? set.deform : [];
      html += `<div class="su-sec" data-sec="module-deform"><div class="su-rows">` + row(deform[0], deform[1], `<span class="su-mod-checks" role="group" id="${id(deform[0])}" data-deform="1">${MODULE_VOIGT.map((v, i) =>
        `<label class="su-check"><input type="checkbox" data-modf="deform" data-d="${i}"${on[i] ? " checked" : ""}> ${v}</label>`).join("")}</span>`, deform[3]) + `</div></div>`;
    }
    html += `<p class="wfb-note2" data-part="module-describe">${icon("info")}<span>${esc(r.describe || "")}</span></p>`;
    const n = Object.keys(set).length;
    html += `<div class="wfb-row">${n ? `<button type="button" class="tb-btn-text sm" data-mod-reset="*">Reset ${plural(n, "change")}</button>` : ""}
      ${state.formBusy[k] ? `<span class="spinner sm"></span><span class="muted small">Updating…</span>` : ""}</div>`;
    if (r.deck) html += `<details class="wfb-det"><summary>Projected ${esc(stepName(k))} deck for ${esc(r.material_id || "the first structure")}</summary><pre class="wfb-pre mono">${esc(r.deck)}</pre></details>`;
    return html;
  }

  /** The Spin-orbit coupling group of a step form: on SP steps a switch, the ECP route, the starting guess and
   * SMEAR, with the CLI's SOC lines, warnings and refusal from the step form's run; elsewhere the group disabled,
   * with the CLI's reason. The values become the step's spec overrides (the keys of opt2d12's settings file). */
  function socGroup(k, r) {
    const g = r.soc_group;
    if (!g) return "";
    const s = stepOf(k), v = s.soc || {}, on = g.applies && socOn(s);
    const id = (x) => `wfb-soc-${x}-${k}`.replace(/[^A-Za-z0-9_-]/g, "_");
    const why = id("why"), rwhy = id("rwhy");
    const dis = g.applies ? "" : " disabled";
    const off = on ? "" : " disabled";
    const route = v.soc_basis ? "basis" : v.soc_ecp || "inpsoc";
    const first = r.mode === "cif2d12";
    const badge = (set, def) => `<span class="su-badge ${set ? "changed" : "default"}">${esc(set ? "set here" : def)}</span>`;
    const row = (key, label, ctl, set, def, hint, reset) => `<div class="su-row${set ? " changed" : ""}" data-row="soc-${key}">
      <label for="${id(key)}" class="su-l">${esc(label)}</label><div class="su-ctl">${ctl}</div>
      <div class="su-meta">${badge(set, def)}${set && reset && g.applies ? `<button type="button" class="su-reset" data-soc-reset="${key}" aria-label="Reset ${esc(label)}">Reset</button>` : ""}<span class="su-h">${esc(hint)}</span></div></div>`;
    let html = `<fieldset class="su-sec wfb-soc${g.applies ? "" : " off"}" data-part="soc" data-step="${esc(k)}"${dis}${g.applies ? "" : ` aria-describedby="${why}"`}>
      <legend class="wfb-sec-h">Spin-orbit coupling</legend>`;
    if (!g.applies) html += `<p class="wfb-soc-why" id="${why}" data-part="soc-reason">${icon("info")}<span>${esc(g.reason || "")}</span></p>`;
    else html += `<p class="muted small wfb-soc-intro">A two-component (TWOCOMPON) single point: ${esc(first ? "mace convert" : "mace opt2d12")} writes the SOC deck from these choices, the keys of its settings file.</p>`;
    html += `<div class="su-rows">`;
    html += row("on", "Spin-orbit coupling", `<span class="su-switch"><input type="checkbox" role="switch" id="${id("on")}" data-soc="soc" aria-checked="${on}"${on ? " checked" : ""}${dis}${g.applies ? "" : ` aria-describedby="${why}"`}><span aria-hidden="true">${on ? "On" : "Off"}</span></span>`,
      on, "off (scalar deck)", g.applies ? 'written as "soc": true' : "", false);
    // STUTSC refused for an element of the structures (the CLI's soc_ecp.py table and words, as Setup grays it out)
    const st = g.stutsc && g.stutsc.refused && g.stutsc.refused.length ? g.stutsc : null, swhy = id("swhy");
    const unread = (g.stutsc && g.stutsc.unread) || [];      // elements not read (e.g. no ase for a CIF): STUTSC unchecked, said so
    const stLabel = (o) => {
      if (o.v !== "stutsc" || !st) return o.label;
      const els = st.refused.map((x) => x.symbol).join(", "), n = new Set(st.refused.flatMap((x) => x.files)).size;
      return `${o.label} (refused for ${els}${st.all ? "" : ` in ${n} of ${st.files} structures`})`;
    };
    html += row("route", "Spin-orbit ECP", `<select id="${id("route")}" data-soc="route"${dis || off}${(st || unread.length) && on ? ` aria-describedby="${swhy}"` : ""}>${SOC_ROUTES.filter((o) => o.v === "basis" ? (g.soc_basis_families || []).length : (g.ecp_forms || []).includes(o.v))
      .map((o) => `<option value="${o.v}"${o.v === route ? " selected" : ""}${o.v === "stutsc" && st && st.all && route !== "stutsc" ? " disabled" : ""}>${esc(stLabel(o))}</option>`).join("")}</select>`,
      on && route !== "inpsoc", "INPSOC (default)", "", true);
    if (on && g.basis && g.basis.note) html += `<p class="wfb-soc-why sm" data-part="soc-basis">${icon("info")}<span>${esc(g.basis.note)}</span></p>`;
    if ((st || unread.length) && on) html += `<p class="wfb-soc-why sm" id="${swhy}">${(st ? st.refused : []).map((x) => `${esc(x.symbol)}: ${esc(x.why)}`)
      .concat(unread.map((u) => `STUTSC not checked: ${esc(u.why)}`)).join("<br>")}</p>`;
    html += row("guess", "Starting guess", `<select id="${id("guess")}" data-soc="guess" aria-describedby="${g.applies ? rwhy : why}"${dis || off}><option value="" selected>From scratch</option>${(g.guesses || []).map((x) =>
      `<option value="${esc(x)}" disabled>${esc(x.toUpperCase())} (restart; not here)</option>`).join("")}</select>`,
      false, "from scratch", "", false);
    if (g.applies) html += `<p class="wfb-soc-why sm" id="${rwhy}">${esc(g.restart_reason || "")}</p>`;
    html += row("smear", "SMEAR width", `<input id="${id("smear")}" class="mono" data-soc="smear" inputmode="decimal" value="${esc(on && v.smear !== undefined && v.smear !== null ? v.smear : "")}" placeholder="none" spellcheck="false" autocomplete="off"${dis || off}><span class="su-unit">Ha</span>`,
      on && v.smear !== undefined && v.smear !== null && v.smear !== "", "none", "empty: no SMEAR", true);
    html += `</div>`;
    const sr = r.soc || {};
    if (on) {
      const probs = (r.problems || []).filter((p) => p.field === "soc");
      for (const p of probs) html += `<p class="sub-line ${p.severity === "error" ? "bad" : "warn"}"${p.severity === "error" ? ' role="alert"' : ""} data-part="soc-${p.severity}">${esc(p.message)}</p>`;
      if ((sr.changes || []).length) html += `<details class="wfb-det"><summary>What the CLI changes for SOC (${sr.changes.length})</summary><pre class="wfb-pre mono" data-part="soc-changes">${esc(sr.changes.join("\n"))}</pre></details>`;
    }
    return html + `</fieldset>`;
  }
  function socEdit(t, reload = true) {
    const k = state.formStep, s = stepOf(k);
    const v = s.soc = s.soc || {};
    if (t.dataset.soc === "soc") {
      const gb = ((state.forms[k] || {}).soc_group || {}).basis;
      if (t.checked) {
        v.soc = true;
        // the SOC deck's basis, as the server works it out from the step's (inherited) basis: an internal set
        // becomes its external library, and the heavy atoms take the official SOC set when it covers them
        s.answers = s.answers || {};
        // (the step keeps the basis SOC wrote, so Off can tell it from one picked afterwards)
        if (gb && gb.basis_set && !s.answers.basis_set) { s.answers.basis_set = gb.basis_set; s.socAutoBasis = gb.basis_set; }
        else delete s.socAutoBasis;
        if (gb && gb.soc_basis && !v.soc_ecp && !v.soc_basis) v.soc_basis = gb.soc_basis;
      } else {
        s.soc = null;
        // a step opened from a spec: its basis is the one SOC writes by itself, or the spec's own choice
        const seeded = ((s.kept && s.kept.seed) || {}).answers || {};
        if (gb && gb.basis_set && !s.socAutoBasis && seeded.basis_set === gb.basis_set) s.socAutoBasis = gb.basis_set;
        // the basis SOC wrote goes back to the parent's; one picked after On stays
        if (s.socAutoBasis && s.answers && s.answers.basis_set === s.socAutoBasis) delete s.answers.basis_set;
        delete s.socAutoBasis;
      }
    }
    else if (t.dataset.soc === "route") {
      delete v.soc_ecp; delete v.soc_basis;
      if (t.value === "stutsc") v.soc_ecp = "stutsc";
      else if (t.value === "basis") v.soc_basis = "pob-tzvp-rev2-soc";
    } else if (t.dataset.soc === "smear") {
      const x = t.value.trim();
      if (x === "") delete v.smear; else v.smear = /^[0-9.eE+-]+$/.test(x) && Number.isFinite(Number(x)) ? Number(x) : x;
    } else return;
    if (reload) { changed("settings"); loadForm(k); }
  }

  function memOf(res) { return res.memory ? { v: res.memory, per: "job" } : res.memory_per_cpu ? { v: res.memory_per_cpu, per: "core" } : { v: "", per: "job" }; }
  function secResources() {
    const ks = keys();
    const defs = (state.defaults && state.defaults.steps) || {};
    const ex = state.draft.execution || (state.draft.execution = {});
    let html = `<h3>Resources</h3><p class="wfb-intro">What each step's job asks SLURM for. The values come from MACE's defaults and your site settings;
      type a value to change it for this workflow only (it then says “set here”).</p>`;
    if (state.defaultsError) html += `<p class="sub-line bad" role="alert">${esc(state.defaultsError)}</p>`;
    html += `<div class="wfb-grid-wrap"><table class="wfb-grid"><caption class="sr-only">Resources of each step</caption><thead><tr><th scope="col">Step</th>${RES_COLS.map((c) =>
      `<th scope="col" title="${esc(c.hint)}">${esc(c.label)}</th>`).join("")}</tr></thead><tbody>`;
    for (const k of ks) {
      const d0 = defs[k] || { resources: {}, origins: {} };
      const mine = stepOf(k).resources || {};
      const checks = d0.checks || [];
      html += `<tr data-step="${esc(k)}"><th scope="row">${esc(stepName(k))}</th>`;
      for (const c of RES_COLS) {
        let val, origin, set;
        if (c.k === "mem") {
          const m = memOf(d0.resources || {});
          const mm = mine.memory ? { v: mine.memory, per: "job" } : mine.memory_per_cpu ? { v: mine.memory_per_cpu, per: "core" } : null;
          val = mm ? mm.v : m.v;
          set = !!mm;
          origin = set ? ORIGIN("spec") : ORIGIN((d0.origins || {})[m.per === "job" ? "memory" : "memory_per_cpu"]);
          const per = mm ? mm.per : m.per;
          html += `<td><div class="wfb-cell"><input class="field mono" data-res="mem" value="${esc(val || "")}" placeholder="SLURM default" aria-label="${esc(stepName(k))} memory" spellcheck="false">
            <select class="field" data-res="mem-per" aria-label="${esc(stepName(k))} memory per"><option value="job"${per === "job" ? " selected" : ""}>per job</option><option value="core"${per === "core" ? " selected" : ""}>per core</option></select></div>
            ${badgeHtml(!val && origin.text === "SLURM default" ? null : origin, set, "mem")}</td>`;
          continue;
        }
        set = mine[c.k] !== undefined && mine[c.k] !== "";
        val = set ? mine[c.k] : (d0.resources || {})[c.k];
        // the account: exactly what the job script gets (the CLI names it per step; null: no -A line at all)
        const acct = c.k === "account" && !set && "account" in (d0.resources || {});
        // the account and partition every job script gets from the site settings (mace site), when the plan sets none
        const siteV = !acct && !set && (val === undefined || val === null || val === "") ? siteValue(c.k) : null;
        origin = set ? ORIGIN("spec") : val !== undefined && val !== null && val !== "" ? ORIGIN((d0.origins || {})[c.k])
          : acct ? { kind: "default", text: "no account line" }
            : siteV ? siteV.origin : { kind: "default", text: c.k === "exclude" ? "none" : "SLURM default" };
        const bad = checks.find((x) => x.field === c.k);
        // an empty box says what SLURM does, once (U-055 g); a site setting's value stands in the box
        const ph = siteV ? siteV.value : c.k === "exclude" ? "none" : "SLURM default";
        const empty = !set && (val === undefined || val === null || val === "");
        const warn = acct && val && !set && accountWarning(val, (d0.origins || {})[c.k]);
        html += `<td><input class="field mono${c.k === "ntasks" ? " num" : ""}" data-res="${c.k}" value="${esc(val ?? "")}" placeholder="${esc(ph)}" aria-label="${esc(stepName(k))} ${esc(c.label.toLowerCase())}"${bad ? ' aria-invalid="true"' : ""} spellcheck="false"
          ${acct && !val ? ' title="The job script has no account line: SLURM charges your default account"' : ""}>
          ${badgeHtml(empty && !siteV && origin.text === ph ? null : origin, set, c.k)}${bad ? `<div class="wfb-cell-err" role="alert">${esc(bad.message)}</div>` : ""}${warn ? `<div class="wfb-cell-warn" data-part="account-warning">${esc(warn)}</div>` : ""}</td>`;
      }
      html += "</tr>";
    }
    html += `</tbody></table></div>`;
    if (state.defaultsBusy) html += `<p class="muted small"><span class="spinner sm"></span> Checking with the CLI…</p>`;
    html += `<div class="wfb-label">Submitting</div><div class="wfb-opts">
      <label class="tog"><input type="checkbox" data-ex="array"${ex.array ? " checked" : ""}><span>Submit the first step as a job array (one SLURM job with a task per structure)</span></label>
      <label class="f inline"${ex.array ? "" : ` title="${esc(ARRAY_FIRST)}"`}>At most <input class="field num" type="number" min="1" data-ex="max_running" value="${esc(ex.max_running || "")}"${ex.array ? "" : ` disabled title="${esc(ARRAY_FIRST)}" aria-describedby="wfb-why-array"`} aria-label="Array tasks running at once"> array tasks running at once</label>${ex.array ? "" : `<span id="wfb-why-array" hidden>${esc(ARRAY_FIRST)}</span>`}
      <label class="f inline">Keep at most <input class="field num" type="number" min="1" data-ex="max_jobs" value="${esc(ex.max_jobs || "")}" placeholder="all" aria-label="Jobs queued at most" title="Empty: the workflow shares your queue budget with every other (mace queue)"> of this workflow's jobs queued</label>
      <label class="tog"><input type="checkbox" data-ex="auto_progression"${ex.auto_progression === false ? "" : " checked"}><span>Start each next step by itself when the step before finishes (off: every finished step waits until you start the next from the Workflows view, “Process now”)</span></label></div>`;
    return html;
  }
  /** A built-in account off MSU HPCC: none is built in since 1.2.0 (a step without one writes no -A line), so
   * this says something only for a value an older plan carries as built-in. */
  function accountWarning(v, origin) {
    const cl = (caps.site || {}).cluster || {};
    if (!v || origin !== "builtin" || cl.msu_hpcc !== false) return "";
    return `MACE's built-in account (${v}) is kept because there is no SLURM here to check your accounts; a cluster other than MSU HPCC may refuse it. Type your account, or set [slurm] account in your site settings (mace site).`;
  }
  function siteValue(k) {
    if (!["account", "partition"].includes(k)) return null;
    const v = ((caps.site || {})[k]) || {};
    if (!v.value) return null;
    const src = String(v.source || "");
    return { value: v.value, origin: { kind: "site", text: src === "built-in" ? "MACE default" : src.startsWith("env") ? "environment variable" : "site setting" } };
  }
  function badgeHtml(origin, set, k) {
    // no origin: the empty box's placeholder says it (one "SLURM default", not two)
    if (!origin) return `<div class="wfb-origin"></div>`;
    return `<div class="wfb-origin"><span class="su-badge ${origin.kind === "you" ? "changed" : "default"}" data-origin="${esc(origin.kind)}">${esc(origin.text)}</span>${set
      ? `<button type="button" class="su-reset" data-res-reset="${esc(k)}">Reset</button>` : ""}</div>`;
  }

  function secReview() {
    const p = state.preview;
    let html = `<h3>Review and submit</h3>`;
    if (caps.network) html += `<p class="sub-line bad">Submitting is turned off while MACE GUI is open to the network.</p>`;
    if (state.previewing) return html + `<div class="su-loading"><span class="spinner"></span><span>Running the CLI in a copy of the folder (nothing is submitted)…</span></div>`;
    if (state.previewError) return html + `<p class="sub-line bad" role="alert">${esc(state.previewError)}</p><p><button type="button" class="tb-btn-text" data-act="preview">Try Again</button></p>`;
    if (!p) { setTimeout(() => { if (!state.previewing && !state.preview) preview(); }, 0); return html; }
    const n = p.n_jobs || 0;
    const later = seq().slice(1);
    // what goes out now, by step: a deck that finished already sends its next step
    const byType = {};
    for (const f of p.first_step || []) (byType[f.calc_type || seq()[0]] = byType[f.calc_type || seq()[0]] || []).push(f.material_id);
    const what = Object.keys(byType).length ? Object.entries(byType).map(([t, ms]) => `${esc(t)} for ${esc(ms.join(", "))}`).join("; ")
      : `${esc(seq()[0])} for ${esc(((p.inputs || {}).materials || []).map((m) => m.material_id).join(", "))}`;
    html += `<p class="wfb-summary">${state.running ? "Submitting…" : `Submit sends <b>${plural(n, "job")}</b> now: ${what}.`}
      ${later.length ? ` When a structure's job finishes, its next step (${esc(later.join(", "))}) is submitted by itself.` : ""}</p>`;
    if (p.magnetic_jobs) html += `<p class="wfb-summary" data-part="magnetic-jobs">${esc(p.magnetic_jobs)}</p>`;
    html += reviewSteps();
    if ((p.inputs || {}).type === "d12") html += `<p class="muted small" data-part="step-folders">Each deck runs in its own folder under workflow_outputs/; the decks, outputs and job scripts in ${esc(p.folder_rel || "this folder")} are left as they are.</p>`;
    for (const f of p.finished || []) html += `<p class="sub-line" data-part="finished">${esc(f.deck)} finished already (${esc(f.out_rel)}): it is not run again, and its next step starts from that output.</p>`;
    if ((p.blocked || []).length) html += `<p class="sub-line bad" role="alert" data-part="blocked">${esc(p.blocked.join(", "))} already ${p.blocked.length === 1 ? "has" : "have"} unfinished steps in a workflow in this folder.
      Wait for them, or cancel that workflow, before starting these structures again.</p>`;
    if (p.code) html += `<p class="sub-line bad" role="alert">The CLI refused this workflow${p.refused ? `: ${esc(p.refused)}` : ""}.</p><pre class="sub-log">${esc((p.cli_log || "").split("\n").slice(-30).join("\n"))}</pre>`;
    for (const w of p.warnings || []) html += `<p class="sub-line warn">${esc(w)}</p>`;
    if (state.runError) html += `<p class="sub-line bad" role="alert" data-part="run-error">${esc(state.runError)}</p>`;
    html += `<div class="wfb-label">The commands Submit runs</div><p class="muted small">In ${esc(p.folder_rel || "this folder")}. You can run them yourself in a terminal; the plan's name gets the time you submit.</p>
      <div class="wfb-cmds">${(p.commands || []).map((c, i) => `<div class="wfb-cmd"><code class="mono" data-part="command-${i}">${esc(c)}</code><button type="button" class="tb-btn-text sm" data-copy="${esc(c)}">Copy</button></div>`).join("")}</div>`;
    html += `<div class="wfb-label">First step: exactly what is submitted</div>`;
    for (const f of p.first_step || []) {
      const r = f.resources || {};
      const line = [r.ntasks && `${r.ntasks} cores`, r.mem && `${r.mem} memory`, r.mem_per_cpu && `${r.mem_per_cpu} per core`, r.walltime && `time limit ${r.walltime}`, r.partition && `partition ${r.partition}`, r.account ? `account ${r.account}` : "SLURM's default account"].filter(Boolean).join(", ");
      html += `<details class="wfb-det" data-first="${esc(f.material_id)}"><summary><b>${esc(f.material_id)}</b> · ${esc(f.calc_type || seq()[0])} · <span class="muted">${esc(line)}</span>${f.array ? ' <span class="chip">job array</span>' : ""}</summary>
        ${f.deck_text ? `<div class="wfb-label sm">Deck ${esc(f.deck_name)}</div><pre class="wfb-pre mono">${esc(f.deck_text)}</pre>` : ""}
        <div class="wfb-label sm">Job script</div><pre class="wfb-pre mono">${esc(f.script_text || "")}</pre></details>`;
    }
    if ((p.projected || []).length) {
      html += `<div class="wfb-label">Later steps: projected for ${esc(p.projected[0].material_id)}</div><p class="muted small">MACE writes these when the step before finishes, from its real output.
        Here the engine wrote them from a stand-in output, so the structure and anything read from the output are placeholders; the settings and job resources are the ones the workflow uses.</p>`;
      for (const n of p.projected_notes || []) html += `<p class="muted small" data-part="projected-note">${esc(n)}</p>`;
      for (const s of p.projected) {
        const r = s.resources || {};
        const line = [r.ntasks && `${r.ntasks} cores`, r.mem && `${r.mem} memory`, r.mem_per_cpu && `${r.mem_per_cpu} per core`, r.walltime && `time limit ${r.walltime}`].filter(Boolean).join(", ");
        html += `<details class="wfb-det" data-projected="${esc(s.step)}"><summary><b>${esc(stepName(s.step))}</b> <span class="chip projected">projected</span> · from ${esc(stepName(s.parent))} · <span class="muted">${esc(line)}</span></summary>
          ${s.deck_text ? `<div class="wfb-label sm">Deck ${esc(s.deck_name)}</div><pre class="wfb-pre mono">${esc(s.deck_text)}</pre>` : ""}
          ${s.script_text ? `<div class="wfb-label sm">Job script</div><pre class="wfb-pre mono">${esc(s.script_text)}</pre>` : ""}</details>`;
      }
    }
    html += `<div class="wfb-label">Files</div>`;
    if (p.spec) html += `<details class="wfb-det"><summary>The workflow spec the GUI writes · <span class="mono small">${esc(p.spec.rel)}</span></summary><pre class="wfb-pre mono">${esc(p.spec.text)}</pre>
      ${Object.entries(p.spec.settings || {}).map(([n, t]) => `<div class="wfb-label sm">${esc(n)}</div><pre class="wfb-pre mono">${esc(t)}</pre>`).join("")}</details>`;
    if (p.plan) html += `<details class="wfb-det"><summary>The plan the CLI writes · <span class="mono small">${esc(p.plan.rel)}</span></summary><pre class="wfb-pre mono">${esc(p.plan.text)}</pre></details>`;
    if ((p.workflow_scripts || []).length) html += `<details class="wfb-det"><summary>Job-script templates for every step (${p.workflow_scripts.length})</summary>${p.workflow_scripts.map((w) =>
      `<div class="wfb-label sm mono">${esc(w.rel)}</div><pre class="wfb-pre mono">${esc(w.text)}</pre>`).join("")}</details>`;
    html += `<details class="wfb-det"><summary>Everything written in the folder (${(p.writes || []).length})</summary><pre class="wfb-pre mono">${esc((p.writes || []).join("\n"))}</pre></details>`;
    if (!p.code) html += `<p class="muted small">Then follow it under View › Workflows: every structure's steps, their jobs and the time left.</p>`;
    return html;
  }

  /* ------------------------------------------------------------ Open Workflow Spec… (round 100 "q7 b") */
  // the served folder's JSON files a spec can be: the Explorer's list, without the files MACE writes beside a plan
  const NOT_SPECS = /(^|\/)(workflow_plan_[^/]*|cif_conversion_config|builder_draft|gui-docprefs)\.json$|(^|\/)step_configs\//i;
  function specFiles() { return (H.files() || []).filter((f) => /\.json$/i.test(f.path || "") && !NOT_SPECS.test(f.path)); }
  /** The chooser under the head: the JSON files of one folder; the route reads the one you pick as the CLI does. */
  function specPicker() {
    const p = state.specPick;
    if (!p) return "";
    const files = specFiles();
    const folders = [...new Set(files.map((f) => dirOf(f.path)))].sort();
    const folder = p.folder !== null && p.folder !== undefined ? p.folder : (state.inputs ? state.inputs.folder_rel : folders[0] || "");
    const here = files.filter((f) => dirOf(f.path) === folder).sort((a, b) => a.path.localeCompare(b.path, undefined, { numeric: true }));
    return `<div class="wfb-spec-pick" role="group" aria-labelledby="wfb-spec-h" data-part="spec-pick"><h4 id="wfb-spec-h">Open a workflow spec</h4>
      <p class="muted small">The JSON file <span class="mono">mace workflow --spec</span> runs. MACE reads it as the command line does: a spec the command line refuses is refused here, with the same reason, and nothing changes.</p>
      <div class="wfb-row"><label class="f" for="wfb-spec-folder">Folder</label><select id="wfb-spec-folder" class="field">
        ${folders.map((f) => `<option value="${esc(f)}"${f === folder ? " selected" : ""}>${esc(f || "this folder")}</option>`).join("")}
        ${folders.includes(folder) ? "" : `<option value="${esc(folder)}" selected>${esc(folder || "this folder")}</option>`}</select></div>
      ${here.length ? `<ul class="wfb-files">${here.map((f) => `<li><button type="button" class="tb-btn-text sm mono" data-spec-file="${esc(f.path)}"${state.specBusy ? " disabled" : ""}>${esc(f.name || f.path.split("/").pop())}</button></li>`).join("")}</ul>`
        : `<p class="wfb-empty">No .json files in ${esc(folder || "this folder")}.</p>`}
      ${state.specBusy ? `<p class="muted small"><span class="spinner sm"></span> Reading the spec…</p>` : ""}
      ${state.specError ? `<p class="sub-line bad" role="alert" data-part="spec-error">${esc(state.specError)}</p>` : ""}
      <div class="wfb-row"><button type="button" class="tb-btn-text sm" data-act="spec-cancel">Cancel</button></div></div>`;
  }
  /** Read the spec ``path`` (GET workflow/open-spec): refused, its reason in the chooser and nothing changed; else,
   * after the confirm when the draft was changed here, the builder seeded from it as a clone is. */
  async function openSpecFile(path) {
    state.specError = ""; state.specBusy = true;
    render();
    let r = null;
    try { r = await H.api(`workflow/open-spec?path=${encodeURIComponent(path)}`); } catch (e) { state.specError = e.message; }
    state.specBusy = false;
    if (r && !r.available) state.specError = r.reason || "This spec cannot be opened";
    const refocus = () => { const b = sec.querySelector(`[data-spec-file="${CSS.escape(path)}"]`); if (b) b.focus(); };
    if (!r || !r.available) { render(); refocus(); return; }
    if (state.edited) {
      // the GUI's own confirmation (lazy/save_dialog.js ask, as Save and Revert File ask)
      const m = await import("./save_dialog.js");
      const v = await m.ask(H, { id: "wfb-spec-confirm", title: "Open Workflow Spec", body: `<p>Replace the workflow you are building with ${esc(path)}?</p>`,
        buttons: [["cancel", "Cancel"], ["replace", "Replace", true]] });
      if (v !== "replace") { render(); refocus(); return; }
    }
    const sd = seedOf(r);
    Object.assign(state, { targets: sd.targets, clone: sd.clone, draft: sd.draft, inputs: null, folder: null, defaults: null, defaultsError: "",
      verdicts: {}, forms: {}, formBusy: {}, formError: {}, formSeq: {}, formStep: null, preview: null, previewError: "", stale: true,
      specPick: null, specError: "", sec: 0, visited: new Set([0]), inputsError: "" });
    d.querySelector("#wfb-title").textContent = titleOf(state.clone);
    render();
    btnSpec.focus();
    await scanInputs(state.targets, state.clone.kind);
    state.edited = false;
  }

  /** Review: each step's code and each link's verdict (a mixed-code chain). Nothing for a CRYSTAL-only chain. */
  function reviewSteps() {
    const ks = keys();
    const mixed = ks.some((k) => stepCode(k) !== DEFAULT_CODE) || Object.keys(state.verdicts).length;
    let html = "";
    if (mixed) {
      html += `<div class="wfb-label">Steps and the links between them</div><ol class="wfb-review-steps" data-part="review-steps">${ks.map((k, i) => {
        const v = i ? state.verdicts[k] : null, [cls, word] = v ? EDGE[v.status] || ["ok", v.status] : ["", ""];
        const why = v ? [...(v.refusals || []).map((r) => r.reason), ...(v.asks || []).map((a) => `${a.question}: ${(stepOf(k).handoff || {})[a.id] ?? a.answered ?? `${a.default} (the CLI's default)`}`)].join(" · ") : "";
        return `<li data-review-step="${esc(k)}"><b>${esc(stepName(k))}</b> in ${esc(codeOf(stepCode(k)).label)}${v ? ` · <span class="wfb-edge-chip static ${cls}">${esc(word)}</span> from ${esc(stepName(v.parent))}${why ? `: ${esc(why)}` : ""}` : ""}</li>`;
      }).join("")}</ol>`;
    }
    const refused = ks.filter((k) => state.verdicts[k] && state.verdicts[k].status === "refused");
    if (refused.length) html += `<p class="sub-line bad" role="alert" data-part="edge-refused">Submit is off: the link into ${esc(refused.map(stepName).join(", "))} is refused (${esc(state.verdicts[refused[0]].refusals.map((r) => r.reason).join("; "))}). Change the step, or insert the step it asks for, under Steps.</p>`;
    return html;
  }
  /** A clone says where it was copied from, and what could not be copied. */
  function cloneNote() {
    const c = state.clone;
    if (!c) return "";
    // Open Workflow Spec…: the file mace workflow --spec runs, read as the CLI reads it
    if (c.source === "file") {
      return `<div class="wfb-clone-note" role="note" data-part="clone-note">${icon("file")}<div><b>Opened from ${esc(c.file || "a workflow spec")}</b>, the file <span class="mono">mace workflow --spec</span> runs.
        Nothing is submitted until you click Submit; check or change anything first.${(c.notes || []).map((n) => `<div class="small">${esc(n)}</div>`).join("")}</div></div>`;
    }
    const from = c.source === "builder" ? "as it was set up in New Workflow" : c.source === "spec" ? "from its workflow spec" : "from its plan";
    return `<div class="wfb-clone-note" role="note" data-part="clone-note">${icon("copy")}<div><b>A copy of an existing workflow</b>, ${esc(from)}.
      Nothing is submitted until you click Submit; change anything first.${(c.notes || []).map((n) => `<div class="small">${esc(n)}</div>`).join("")}</div></div>`;
  }
  function render() {
    const keep = document.activeElement && sec.contains(document.activeElement) ? document.activeElement : null;
    const keepSel = keep && (keep.id ? `#${CSS.escape(keep.id)}` : keep.dataset.res ? `tr[data-step="${CSS.escape(keep.closest("tr").dataset.step)}"] [data-res="${keep.dataset.res}"]`
      : keep.dataset.file ? `[data-file="${CSS.escape(keep.dataset.file)}"]` : keep.dataset.ex ? `[data-ex="${keep.dataset.ex}"]` : keep.dataset.form ? `[data-form="${CSS.escape(keep.dataset.form)}"]`
        : keep.dataset.specFile ? `[data-spec-file="${CSS.escape(keep.dataset.specFile)}"]` : keep.dataset.edgeGo ? `[data-edge-go="${CSS.escape(keep.dataset.edgeGo)}"]`
          : keep.dataset.insert ? `[data-insert="${CSS.escape(keep.dataset.insert)}"]` : null);
    const caret = keep && typeof keep.selectionStart === "number" ? [keep.selectionStart, keep.selectionEnd] : null;
    const open = new Set([...sec.querySelectorAll("details[open] > summary")].map((x) => x.textContent));
    renderNav();
    const html = cloneNote() + specPicker() + [secInputs, secChain, secSettings, secResources, secReview][state.sec]();
    sec.innerHTML = html;
    sec.querySelectorAll(".wfb-node-code > .code-row-extra").forEach((x) => codeRowExtra(x, x.parentElement.querySelector("select.wfb-code").value, { api: (u) => H.api(u) }));   // What This Build Runs…
    if (state.sec === 2) { mountCodeForm(); mountCryForm(); mountModForm(); }
    btnSpec.setAttribute("aria-expanded", String(!!state.specPick));
    sec.querySelectorAll("details > summary").forEach((x) => { if (open.has(x.textContent)) x.parentElement.open = true; });
    if (keepSel) { const el = sec.querySelector(keepSel); if (el) { el.focus({ preventScroll: true }); if (caret && el.setSelectionRange) try { el.setSelectionRange(...caret); } catch (_) { /* not text */ } } }
    renderFoot();
  }
  function go(i) {
    if (i < 0 || i >= SECTIONS.length || (i > 0 && !state.inputs)) return;
    state.sec = i;
    state.visited.add(i);
    if (i >= 2 && !state.defaults && !state.defaultsBusy) loadDefaults();
    render();
    sec.scrollTop = 0;
    sec.focus({ preventScroll: true });
  }

  /* ------------------------------------------------------------ events */
  function pickFiles(list) {
    scanInputs(list, null);
  }
  nav.addEventListener("click", (e) => { const b = e.target.closest("[data-sec]"); if (b && !b.disabled) go(Number(b.dataset.sec)); });
  btnBack.addEventListener("click", () => go(state.sec - 1));
  btnNext.addEventListener("click", () => go(state.sec + 1));
  btnSubmit.addEventListener("click", submit);
  d.querySelector("[data-close]").addEventListener("click", () => { if (!state.running) d.close(); });
  sec.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.all) {
      const folder = sec.querySelector("#wfb-folder").value;
      const files = (H.files() || []).filter((f) => dirOf(f.path) === folder);
      // All CIFs: the magnetic CIFs (.mcif) of the folder too, the start type "cif" of both
      const re = b.dataset.all === "cif" ? /\.m?cif$/i : new RegExp(`\\.${b.dataset.all}$`, "i");
      const want = b.dataset.all === "none" ? [] : files.filter((f) => re.test(f.path)).map((f) => f.path).sort();
      pickFiles(want);
    } else if (b.dataset.template) {
      const t = (meta.templates || []).find((x) => x.name === b.dataset.template);
      if (t) { state.draft.template = t.name; state.draft.sequence = [...t.sequence]; state.draft.steps = {}; state.forms = {}; changed("chain"); render(); }
    } else if (b.dataset.remove !== undefined) {
      // the other steps keep their settings and resources: the steps after it move up one key (SP_3 -> SP_2)
      removeStep(Number(b.dataset.remove));
      changed("chain"); render();
    } else if (b.dataset.modReset) {
      const k = state.formStep, s = stepOf(k), f = b.dataset.modReset;
      if (f === "*" || f === "mode") s.module = {};
      else if (f === "relax") { delete (s.module || {}).nuchess; delete (s.module || {}).clampion; delete (s.module || {}).hessnum2; }
      else delete (s.module || {})[f];
      changed("settings"); loadForm(k);
    } else if (b.dataset.tauReset) {
      const k = state.formStep, s = stepOf(k);
      delete (s.tau || {})[b.dataset.tauReset];
      changed("settings"); loadForm(k);
    } else if (b.dataset.addMasses) {
      // BAND and DOSS right after the SP the TAU step strains: the masses for its fit
      const r = state.forms[state.formStep] || {};
      let at = Number(String(r.parent || "").split("_").pop());
      for (const t of ["BAND", "DOSS"]) if (!seq().some((x) => baseOf(x) === t)) insertStep(at++, t);
      changed("chain"); render();
    } else if (b.dataset.formRetry) {
      loadForm(b.dataset.formRetry);
    } else if (b.dataset.form) {
      state.formStep = b.dataset.form; render();
    } else if (b.dataset.socReset) {
      const k = state.formStep, s = stepOf(k), v = s.soc || {};
      if (b.dataset.socReset === "route") { delete v.soc_ecp; delete v.soc_basis; } else delete v[b.dataset.socReset];
      changed("settings"); loadForm(k);
    } else if (b.dataset.specBack || b.dataset.specDrop) {
      const k = state.formStep;
      specSettings(k, !!b.dataset.specBack);
      changed("settings"); loadForm(k);
    } else if (b.dataset.resetAll) {
      const k = state.formStep, s = stepOf(k);
      s.answers = {}; s.patches = {}; s.method = null; s.settings_text = null; s.soc = null;
      changed("settings"); loadForm(k);
    } else if (b.dataset.resReset) {
      const k = b.closest("tr").dataset.step, s = stepOf(k);
      s.resources = s.resources || {};
      if (b.dataset.resReset === "mem") { delete s.resources.memory; delete s.resources.memory_per_cpu; } else delete s.resources[b.dataset.resReset];
      changed("resources"); render();
    } else if (b.dataset.edgeGo) {
      // an edge chip: its line under the chain (the reason, the fix, its questions)
      const row = sec.querySelector(`[data-edge-row="${CSS.escape(b.dataset.edgeGo)}"]`);
      if (row) { row.scrollIntoView({ block: "nearest" }); row.focus({ preventScroll: true }); }
    } else if (b.dataset.insert) {
      insertBefore(b.dataset.insert, b.dataset.what);
      changed("chain"); render();
    } else if (b.dataset.optionsReset) {
      const k = state.formStep;
      delete stepOf(k).options;
      changed("settings"); loadForm(k);
    } else if (b.dataset.specFile) {
      openSpecFile(b.dataset.specFile);
    } else if (b.dataset.act === "spec-cancel") {
      state.specPick = null; state.specError = ""; render(); btnSpec.focus();
    } else if (b.dataset.copy) S.copyText(b.dataset.copy, "Command copied");
    else if (b.dataset.act === "preview") preview();
  });
  btnSpec.addEventListener("click", () => {
    if (state.running) return;
    state.specPick = state.specPick ? null : { folder: null };
    state.specError = "";
    render();
    if (state.specPick) { const f = sec.querySelector("[data-spec-file]") || sec.querySelector("#wfb-spec-folder"); if (f) f.focus(); sec.scrollTop = 0; }
  });
  sec.addEventListener("change", (e) => {
    const t = e.target;
    if (t.id === "wfb-folder") { state.folder = t.value; render(); return; }
    if (t.dataset.runas !== undefined) { rename(t.dataset.runas, t.value.trim()); return; }
    if (t.dataset.file) {
      // structures of one folder: a pick in another folder starts a new set
      const same = state.inputs && dirOf(state.inputs.files[0] || "") === dirOf(t.dataset.file);
      const cur = new Set(same ? state.inputs.files : []);
      if (t.checked) cur.add(t.dataset.file); else cur.delete(t.dataset.file);
      pickFiles([...cur].sort());
      return;
    }
    if (t.id === "wfb-add" && t.value) {
      state.draft.sequence = [...seq(), t.value]; state.draft.template = null;
      // a kind only another code runs (MD): the step takes the first code that runs it
      if (!((meta.calc_types || {})[baseOf(t.value)])) { const c = otherCodes(baseOf(t.value))[0]; if (c) stepOf(keys()[keys().length - 1]).code = c.name; }
      changed("chain"); render(); return;
    }
    if (t.id === "wfb-spec-folder") { state.specPick = { folder: t.value }; render(); return; }
    if (t.dataset.codeStep) {
      setCode(t.dataset.codeStep, t.value);
      changed("code"); render(); return;
    }
    if (t.dataset.handoff) {
      // an edge's answer (the CLI's --frame, --freq-geometry, --md-supercell, ...): the step's handoff
      const s = stepOf(t.dataset.step), v = t.value.trim();
      s.handoff = s.handoff || {};
      if (v === "") delete s.handoff[t.dataset.handoff]; else s.handoff[t.dataset.handoff] = v;
      if (!Object.keys(s.handoff).length) delete s.handoff;
      changed("handoff"); render(); return;
    }
    if (t.id === "wfb-label") { state.draft.label = t.value.trim(); state.draft.labelAuto = !state.draft.label; autoLabel(); changed("label"); render(); return; }
    if (t.dataset.soc) { socEdit(t); return; }
    if (t.dataset.relax) { relaxEdit(t); return; }
    if (t.dataset.magChoice) {
      const s = stepOf(state.formStep), c = s.magnetic_choice || { rule: "lowest" };
      if (t.dataset.magChoice === "rule") s.magnetic_choice = t.value === "within" ? { rule: "within", within_mev: c.within_mev ?? magInfo().within_mev } : { rule: t.value };
      else { const v = Number(t.value); s.magnetic_choice = { rule: "within", within_mev: Number.isFinite(v) && v >= 0 ? v : magInfo().within_mev }; }
      changed("settings"); render(); return;
    }
    if (t.dataset.tau) { tauEdit(t); return; }
    if (t.dataset.modf) { moduleEdit(t); return; }
    if (t.dataset.res) { resEdit(t); return; }
    if (t.dataset.ex) {
      const ex = state.draft.execution || (state.draft.execution = {});
      ex[t.dataset.ex] = t.type === "checkbox" ? t.checked : t.value.trim();
      changed("resources"); render(); return;
    }
    if (t.dataset.tick) { state.ticks[t.dataset.tick] = t.checked; renderFoot(); }
  });
  /** TRANSPORT's relaxation time: from deformation potentials puts a TAU step right before it, the other
   * choices take that TAU step out again. */
  function relaxEdit(t) {
    const k = state.formStep, s = stepOf(k), r = state.forms[k] || {}, g = r.relaxation || {};
    if (t.dataset.relax === "fs") {
      const v = Number(t.value);
      s.relaxation_time = Number.isFinite(v) && v > 0 ? v : "default";
      changed("settings"); render(); return;
    }
    const tauAt = g.tau_step ? Number(g.tau_step.split("_").pop()) - 1 : -1;
    if (t.value === "auto") {
      s.relaxation_time = "auto";
      if (tauAt < 0) {
        const n = seq().filter((x) => baseOf(x) === "TAU").length;
        insertStep(keys().indexOf(k), n ? `TAU${n + 1}` : "TAU");
      }
    } else {
      s.relaxation_time = t.value === "fixed" ? 10 : "default";
      if (tauAt >= 0) removeStep(tauAt);
    }
    changed("chain"); render();
  }
  /** A TAU step's option: kept only when it differs from the default. */
  function tauEdit(t) {
    const k = state.formStep, s = stepOf(k), r = state.forms[k] || {};
    const f = t.dataset.tau;
    let v = t.type === "checkbox" ? t.checked : t.value.trim();
    // an emptied field is the default again (not 0 fs, no strains or no axes)
    if (v !== "") {
      if (f === "strains") v = v.split(/[\s,]+/).filter(Boolean).map(Number);
      else if (f === "axes" && v !== "auto") v = v.toLowerCase().split(/[\s,]+/).filter(Boolean);
      else if (f === "fallback_fs") v = Number(v);
      else if (f === "m_star" && v !== "auto") v = Number(v);
    }
    s.tau = s.tau || {};
    if (v === "" || JSON.stringify(v) === JSON.stringify((r.defaults || {})[f])) delete s.tau[f]; else s.tau[f] = v;
    changed("settings"); loadForm(k);
  }
  /** An ELASTIC, EOS, QHA or CPHF step's DEFORM boxes (the builder's own row). */
  function moduleEdit(t) {
    const k = state.formStep, s = stepOf(k);
    if (t.dataset.modf !== "deform") return;
    const m = s.module = s.module || {};
    const fl = [...t.closest("[data-deform]").querySelectorAll("[data-d]")].map((c) => (c.checked ? 1 : 0));
    if (fl.some(Boolean)) m.deform = fl; else delete m.deform;
    changed("settings"); loadForm(k);
  }
  /** One module field of a step: kept only when set (empty is CRYSTAL's default), as the CLI's --elastic-settings key.
   * `kind` is the field's type in the module's form document; `v` its value (a flag's true or false). */
  function moduleSet(s, f, kind, v) {
    const m = s.module = s.module || {};
    if (f === "mode") {
      // another module reads other sub-keywords: its fields start from CRYSTAL's defaults
      s.module = !v || v === "ELASTCON" ? {} : { mode: v };
    } else if (f === "relax") {
      delete m.nuchess; delete m.clampion;
      if (v === "nuchess") m.nuchess = true; else if (v === "clampion") { m.clampion = true; delete m.hessnum2; }
    } else if (f === "print") {
      if (v === false) m.print = false; else delete m.print;           // on by default: only "off" is kept
    } else if (kind === "bool") {
      if (v === true) m[f] = true; else delete m[f];
    } else {
      const x = v === undefined || v === null ? "" : String(v).trim();
      if (x === "") delete m[f];
      else if (f === "seismdir") m[f] = x.split(";").map((y) => y.trim().split(/[\s,]+/)).filter((y) => y.length === 3);
      else if (MODULE_LISTS.includes(f)) m[f] = x.split(/[\s,]+/);
      else if ((kind === "int" || kind === "float") && Number.isFinite(Number(x))) m[f] = Number(x);
      else m[f] = x;
    }
  }
  function resEdit(t) {
    const k = t.closest("tr").dataset.step, s = stepOf(k);
    s.resources = s.resources || {};
    if (t.dataset.res === "mem" || t.dataset.res === "mem-per") {
      const tr = t.closest("tr");
      const v = tr.querySelector('[data-res="mem"]').value.trim(), per = tr.querySelector('[data-res="mem-per"]').value;
      delete s.resources.memory; delete s.resources.memory_per_cpu;
      const d0 = ((state.defaults || {}).steps || {})[k] || { resources: {} };
      const dm = memOf(d0.resources || {});
      if (v && !(v === dm.v && per === dm.per)) s.resources[per === "core" ? "memory_per_cpu" : "memory"] = v;
    } else {
      const v = t.value.trim();
      const d0 = ((state.defaults || {}).steps || {})[k] || { resources: {} };
      const dv = (d0.resources || {})[t.dataset.res];
      if (v === "" || String(v) === String(dv ?? "")) delete s.resources[t.dataset.res];
      else s.resources[t.dataset.res] = t.dataset.res === "ntasks" && /^\d+$/.test(v) ? Number(v) : v;
    }
    changed("resources");
  }
  d.addEventListener("keydown", (e) => {
    // Enter never submits (only a click, or Space on the Submit button)
    if (e.key === "Enter" && e.target.tagName !== "BUTTON" && e.target.tagName !== "SUMMARY") { e.preventDefault(); if (e.target.dataset && e.target.dataset.res) resEdit(e.target); }
    if (e.key === "Escape" && state.running) e.preventDefault();
  });
  d.addEventListener("cancel", (e) => { if (state.running) e.preventDefault(); });

  // the page's handle for tests and the shell
  window.__maceWfBuilder = { state: () => state, go, preview, submit, draft: () => draftForServer(), dialog: d, openSpec: (p) => openSpecFile(p) };
  return new Promise((resolve) => {
    d.addEventListener("close", () => { clearTimeout(defTimer); state.defSeq++; state.prevSeq++; if (window.__maceWfBuilder && window.__maceWfBuilder.dialog === d) window.__maceWfBuilder = null;
      if (opener && opener.focus && opener.isConnected) opener.focus(); resolve(); d.remove(); }, { once: true });
    render();
    d.showModal();
    sec.focus({ preventScroll: true });
    if (fresh && state.targets.length) {
      const t = state.targets;
      const isFolder = t.length === 1 && !/\.(m?cif|d12)$/i.test(t[0]);
      if (isFolder) state.folder = t[0] === "." ? "" : t[0].replace(/\/$/, "");
      // the structures it was opened with are not a change made here (Open Workflow Spec… asks only after one)
      scanInputs(t, state.clone ? state.clone.kind : null).then(() => { state.edited = false; });
    } else if (state.inputs) scheduleDefaults();
  });
}
