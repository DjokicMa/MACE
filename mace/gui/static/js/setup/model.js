/* Calculation Setup's model (plan B1, B4): no DOM, no serializer.
 *
 * The settings JSON is the CLI's own file, made on the server and kept here
 * as the text the server sent (`jsonText`); this module never parses it to
 * write it back. A form edit becomes a typed answer {field: value} (the
 * CLI's question answered), sent to /api/setup/run; the server answers with
 * the new text. Each document has its own state and its own settings history
 * (separate from the structure's undo history). */

export const MODES = { cif2d12: "mace convert", opt2d12: "mace opt2d12", opt2d3: "mace opt2d3" };
export const MAX_HISTORY = 100;
export const MERGE_MS = 1000;

/** The file kinds another code's finished run or input is listed as (filekind.py: QE's .pwo and .pwi, LAMMPS's
 * .lmp), each with its code until the file's details name it. */
const CODE_FILE_KINDS = { pwo: "qe", pwi: "qe", lmp: "lammps" };

/** The Explorer's details of a file ({kind, code, ...} once read; files?details=1), else null. */
function detailsOf(path) {
  const G = globalThis.MACE;
  return (path && G && G.state && G.state.details && G.state.details[path]) || null;
}

/** Which CLI sets up a document, and from what (plan B4 step 1). Another code's finished run or input (a .pwo,
 * .pwi or .lmp, and a .log whose file details name another code: a LAMMPS log and a CRYSTAL .log share the suffix)
 * is a follow-up of that code (`mace convert --code <code> <run>`, its path sent as the form's document). */
export function modeOf(doc, info) {
  if (!doc) return { mode: null, why: "none" };
  const runPath = doc.path || doc.srcPath || null;
  const det = detailsOf(runPath);
  const fk0 = doc.fileKind || "";
  const runCode = (det && det.code) || (["log", "joblog"].includes(fk0) ? null : CODE_FILE_KINDS[fk0]);
  if (runPath && runCode && !doc.untitled && !(info && info.dirty)) {
    return { mode: "code-follow", source: "path", path: runPath, code: runCode };
  }
  // a file opened as text (Open as Text, a job log) holds no structure: its kind
  // names the file it shows, not something Setup can read
  if (doc.kind === "text") return { mode: null, why: "kind" };
  const fk = doc.fileKind || "";
  if (doc.kind === "trajectory" || fk === "out" || fk === "log") {         // a CRYSTAL output, also one named .log
    // a view made from an output (Run Analysis, Compare with Input) has no file of its own to follow
    if (!doc.path) return { mode: null, why: "kind" };
    return { mode: "follow", source: "path", path: doc.path, out: true };
  }
  if (fk === "d12" && !(info && info.dirty)) {
    // a deck on disk is its own parent (mace opt2d12 --d12-file): its geometry and its settings
    if (!doc.path || doc.untitled) return { mode: null, why: "d12" };
    return { mode: "follow", source: "path", path: doc.path, deck: true };
  }
  if (fk === "cif" || fk === "mcif" || doc.untitled || doc.kind === "structure") {
    // a magnetic CIF opens from its path, as a CIF does: a session copy would drop its moments
    const unsaved = !doc.path || doc.untitled || (info && info.dirty) || (fk !== "cif" && fk !== "mcif");
    return { mode: "cif2d12", source: unsaved ? "session" : "path", path: doc.path };
  }
  return { mode: null, why: "kind" };
}

/** The calculation type's entry in setup/schema calc_groups (the workflow's prerequisites,
 * mace/workflow/common/constants.py SETUP_CALC_GROUPS), or null. */
export function calcEntry(groups, calc) {
  for (const g of (groups && groups.groups) || []) for (const t of g.types) if (t.calc === calc) return t;
  return null;
}

/** Why this document cannot be set up for `calc`, "" when it can (Calculation Setup's types and
 * the Calculation menu alike). info: {dirty, frame, freq, optOpen} (optOpen: an optimization
 * without OPT END - CONVERGED). A type that reads a computed run needs a finished OPT or SP output. */
export function calcBlocked(groups, calc, doc, info) {
  const t = calcEntry(groups, calc), needs = (groups && groups.needs) || {};
  if (!t) return "Not a calculation type of Setup";
  const mo = modeOf(doc, info);
  if (!mo.mode) return `Needs ${needs.structure || "a structure, a deck or an output"}`;
  if (t.needs !== "run") return "";
  const what = `Needs ${needs.run || "a finished OPT or SP output (.out)"}`;
  if (!mo.out) return `${what}; this is ${mo.deck ? "a deck" : "a structure"}`;
  if (info && info.freq) return `${what}; this is a FREQ run`;
  if (info && info.optOpen) return `${what}; this optimization has not converged (no OPT END - CONVERGED)`;
  return "";
}

/** The CLI mode for a follow-up's calculation type. */
export function followMode(calc, calcTypes) {
  return (calcTypes.opt2d3 || []).includes(calc) ? "opt2d3" : "opt2d12";
}

export function newState(mode, calc) {
  return { mode, calc, answers: {}, patches: {}, hand: null, jsonText: null, result: null,
    previewSha: null, history: [], pos: -1, saved: null, guard: null, layout: null, t: 0 };
}

/** The request for one Setup run: the typed answers, never a re-serialized JSON. */
export function request(st, source, docId, preview) {
  // host: Calculation Setup's own pane (its basis set list offers 3, your own folder, with its picker)
  const body = { source, calc_type: st.calc, answers: { ...st.answers }, patches: { ...st.patches },
    preview: !!preview, doc: String(docId), wait: 0.3, host: "setup" };
  if (st.hand !== null && st.hand !== undefined) body.json_text = st.hand;
  // --static-kpath (BAND): kept with the other switches so undo, redo and a reopened draft carry it
  if (st.mode === "opt2d3" && st.flags && st.flags.static_kpath) body.static_kpath = true;
  return body;
}

/** A form edit as the typed answer it sends: {answers: {field: value}} or {patches: {key: value}}. */
export function editFor(field, value) {
  if (field.how === "patch") return { patches: { [field.id]: value } };
  return { answers: { [field.id]: value } };
}

/** Apply an edit; returns the label for the history ("Functional HSE06 → PBE0"). */
export function applyEdit(st, field, value) {
  const was = field.value;
  if (field.how === "patch") {
    if (value === "" || value === null) delete st.patches[field.id]; else st.patches[field.id] = value;
  } else if (value === null || isDefault(field, value)) {
    delete st.answers[field.id];          // the CLI's own default (the parent's, for a follow-up): no answer needed
  } else {
    st.answers[field.id] = value;
  }
  st.hand = null;
  return `${field.label} ${was ?? "default"} → ${value === null ? "default" : value}`;
}

/** A menu option as a row shows it: the number the CLI gives it first ("3 - Hybrid"), so "option 3" in the CLI,
 * the docs and a saved answer means the same line here. An option with no number shows its name. */
export function optionLabel(o) {
  // a preset level shows the values it sets ("2 - Tight (TOLINTEG: 8 8 8 9 24, TOLDEE: 9)")
  const v = o && o.values ? ` (${o.values})` : "";
  return (o && o.num !== undefined && o.num !== null && o.num !== "" ? `${o.num} - ${o.head}` : String(o.head)) + v;
}

export function isDefault(field, value) {
  if (field.default === null || field.default === undefined) return false;
  if (field.kind === "yesno") return (value === true || value === "y" || value === "Yes") === (field.default === "Yes");
  return String(value).trim() === String(field.default).trim();
}

export function resetField(st, id) {
  delete st.answers[id];
  delete st.patches[id];
  st.hand = null;
}

export function resetAll(st) {
  const n = Object.keys(st.answers).length + Object.keys(st.patches).length + (st.hand !== null ? 1 : 0);
  st.answers = {}; st.patches = {}; st.hand = null;
  return n;
}

/* ---------------------------------------------------------------- history */
export function snapshot(st, label, mergeKey = null) {
  return { label, t: Date.now(), mergeKey, calc: st.calc, mode: st.mode, answers: { ...st.answers },
    patches: { ...st.patches }, hand: st.hand, flags: { ...(st.flags || {}) }, jsonText: st.jsonText };
}

/** Record the state after an edit. Typing in one field within 1 s merges ("FMIXING 30 → 40"). */
export function record(st, label, mergeKey = null) {
  st.history = st.history.slice(0, st.pos + 1);
  const last = st.history[st.history.length - 1];
  const now = Date.now();
  if (mergeKey && last && last.mergeKey === mergeKey && now - last.t < MERGE_MS) {
    const first = last.label.split(" → ")[0];
    st.history[st.history.length - 1] = { ...snapshot(st, `${first} → ${label.split(" → ").pop()}`, mergeKey) };
    // typed back to where it started ("800" → "8009" → "800"): no step at all
    const prev = st.history[st.history.length - 2];
    if (prev && same(prev, st)) st.history.pop();
  } else {
    st.history.push(snapshot(st, label, mergeKey));
  }
  while (st.history.length > MAX_HISTORY) st.history.shift();
  st.pos = st.history.length - 1;
}

const same = (h, st) => JSON.stringify([h.calc, h.answers, h.patches, h.hand ?? null, h.flags || {}])
  === JSON.stringify([st.calc, st.answers, st.patches, st.hand ?? null, st.flags || {}]);

/** The base entry (the state Setup opened with): undo can always go back to it. */
export function base(st, label) {
  if (!st.history.length) { st.history.push(snapshot(st, label)); st.pos = 0; }
}

function restore(st, snap) {
  st.calc = snap.calc; st.mode = snap.mode; st.answers = { ...snap.answers }; st.patches = { ...snap.patches };
  st.hand = snap.hand; st.flags = { ...(snap.flags || {}) }; st.jsonText = snap.jsonText;
}
export const canUndo = (st) => !!st && st.pos > 0;
export const canRedo = (st) => !!st && st.pos >= 0 && st.pos < st.history.length - 1;
export function undo(st) { if (!canUndo(st)) return null; st.pos -= 1; restore(st, st.history[st.pos]); return st.history[st.pos + 1].label; }
export function redo(st) { if (!canRedo(st)) return null; st.pos += 1; restore(st, st.history[st.pos]); return st.history[st.pos].label; }
export function jump(st, k) { if (k < 0 || k >= st.history.length) return; st.pos = k; restore(st, st.history[k]); }

/** A few KB per entry, counted toward the 64 MB history budget (spec §2.6). */
export function historyBytes(st) {
  return st ? st.history.reduce((t, h) => t + (h.jsonText ? h.jsonText.length * 2 : 0) + 400, 0) : 0;
}

/* ---------------------------------------------------------------- persistence (drafts) */
export function toDraft(st) {
  return { v: 1, mode: st.mode, calc: st.calc, answers: st.answers, patches: st.patches, hand: st.hand, flags: st.flags || {},
    history: st.history.slice(-MAX_HISTORY), pos: st.pos, saved: st.saved, layout: st.layout, t: Date.now() };
}
export function fromDraft(d) {
  if (!d || d.v !== 1) return null;
  const st = newState(d.mode, d.calc);
  Object.assign(st, { answers: d.answers || {}, patches: d.patches || {}, hand: d.hand ?? null, flags: d.flags || {}, history: d.history || [],
    pos: Number.isInteger(d.pos) ? d.pos : (d.history || []).length - 1, saved: d.saved || null, layout: d.layout || null });
  const cur = st.history[st.pos];
  if (cur) st.jsonText = cur.jsonText;
  return st;
}

/* ---------------------------------------------------------------- deck text */
/** Line diff of two decks: [{op: " " | "+" | "-", text}] (LCS, decks are short). */
export function diffLines(a, b) {
  const x = (a || "").split("\n"), y = (b || "").split("\n");
  const n = x.length, m = y.length;
  if (n * m > 4e6) return y.map((t) => ({ op: " ", text: t }));
  const L = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    L[i][j] = x[i] === y[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const out = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (x[i] === y[j]) { out.push({ op: " ", text: y[j] }); i++; j++; }
    else if (L[i + 1][j] >= L[i][j + 1]) out.push({ op: "-", text: x[i++] });
    else out.push({ op: "+", text: y[j++] });
  }
  while (i < n) out.push({ op: "-", text: x[i++] });
  while (j < m) out.push({ op: "+", text: y[j++] });
  return out;
}
export const changedCount = (d) => d.filter((r) => r.op !== " ").length;

/** A deck's keywords and numbers, marked for the text view. */
export function highlightDeck(text, esc) {
  return String(text).split("\n").map((line) => {
    const e = esc(line);
    if (/^[A-Z][A-Z0-9_\-+]*$/.test(line.trim())) return `<span class="kw">${e}</span>`;
    if (/^[\s\d.\-+Ee]+$/.test(line) && line.trim()) return `<span class="num">${e}</span>`;
    return e;
  }).join("\n");
}

/** Group the form's rows into sections, in the order step 2 shows them; the Structure rows (Dimensionality,
 * Symmetry handling) are drawn in step 1 (UX-4b §1.1, audit issue 42: layout only, the CLI's questions unchanged). */
export const SECTIONS = ["Method", "k-points and SCF", "Optimization", "Frequencies", "BAND", "DOSS", "TRANSPORT", "ORBITALS", "COOP", "XFAC", "SPOLBP",
  "Other questions"];
export const STRUCTURE = "Structure";
export function sections(form) {
  const by = new Map(SECTIONS.map((s) => [s, []]));
  for (const f of form || []) {
    if (f.id === "calc_type" || f.section === STRUCTURE) continue;
    if (!by.has(f.section)) by.set(f.section, []);
    by.get(f.section).push(f);
  }
  return [...by.entries()].filter(([, rows]) => rows.length);
}

/** The form's Structure rows, in form order (step 1). */
export function structureRows(form) {
  return (form || []).filter((f) => f.section === STRUCTURE && f.id !== "calc_type");
}

/** The badge a row shows: its default line (contract R4: "Default 800 · MACE (CRYSTAL: 50)", from the row's
 * ``source`` and ``shown``, the default as its list reads it) / changed from default (was X). A follow-up's row names
 * its real source: "Default B3LYP · parent deck" (the parent's .d12), "· parent output" (its .out), or the row's own
 * ("Default No · CRYSTAL default"); an unset row with ``unset`` reads "Not set: <what the code does>". A row with no
 * source (an older server) reads "default", a follow-up's "from parent .out" (or .d12). ``parent``: the follow-up's
 * parent kind ("out" or "d12"; any other value reads "parent"). */
export function badge(field, follow, parent = null) {
  const src = field.source || "";
  const old = parent === "out" || parent === "d12" ? `parent .${parent}` : "parent";
  const fromParent = follow && (!src || src.startsWith("parent"));
  const from = fromParent ? src || old : "default";
  const kind = fromParent ? "parent" : "default";
  if (field.changed) return { kind: "changed", text: `changed from ${from} (was ${field.default === "" ? "not set" : field.default ?? "—"})` };
  if (!src) return follow ? { kind: "parent", text: `from ${old}` } : { kind: "default", text: "default" };
  const v = field.shown ?? field.default;
  if (v === null || v === undefined || v === "") return { kind, text: field.unset ? `Not set: ${field.unset}` : `Not set · ${src}` };
  return { kind, text: `Default ${v}${field.unit ? ` ${field.unit}` : ""} · ${src}` };
}

/** The parent a follow-up's values come from: "d12" for a deck set up as its own parent, else "out". */
export function parentKind(doc) {
  return doc && (doc.fileKind || "") === "d12" ? "d12" : "out";
}

/* ---------------------------------------------------------------- spin-orbit coupling (1.1.6)
 * The SOC choices are keys of the CLI's own settings file (soc, soc_ecp, soc_basis, soc_guess,
 * smear), sent as patches. `base` is what the parent's (or the defaults') file had; a patch
 * equal to it is dropped, so the JSON stays the CLI's own bytes; null removes a key the base had. */
export const SOC_SUB = ["soc_ecp", "soc_basis", "soc_guess", "smear"];

/** The value a SOC key has now: the patch (null: removed), else the base's. */
export function socValue(st, base, key) {
  if (key in st.patches) return st.patches[key] === null ? undefined : st.patches[key];
  return (base || {})[key];
}

/** Set one SOC key: a value equal to the base drops the patch; "no key" is undefined. */
export function socSet(st, base, key, value) {
  const b = (base || {})[key];
  if (value === undefined || value === null || value === "") {
    if (b === undefined) delete st.patches[key]; else st.patches[key] = null;
  } else if (b !== undefined && JSON.stringify(b) === JSON.stringify(value)) delete st.patches[key];
  else st.patches[key] = value;
  st.hand = null;
}

/** SOC on or off. Off drops the sub-keys' patches (and is "soc": false when the base had it on). */
export function socSwitch(st, base, on) {
  if (!on) for (const k of SOC_SUB) delete st.patches[k];
  socSet(st, base, "soc", on ? true : ((base || {}).soc === true ? false : undefined));
}

/** The ECP route: "inpsoc" (the CLI's default: no key), "stutsc", or "basis" (the official SOC basis). */
export function socRoute(st, base) {
  if (socValue(st, base, "soc_basis")) return "basis";
  return socValue(st, base, "soc_ecp") === "stutsc" ? "stutsc" : "inpsoc";
}
export function socSetRoute(st, base, route, family) {
  if (route === "basis") { socSet(st, base, "soc_basis", family); socSet(st, base, "soc_ecp", undefined); return; }
  socSet(st, base, "soc_basis", undefined);
  // INPSOC writes no key (the CLI's default) unless the base had another value
  const b = (base || {}).soc_ecp;
  socSet(st, base, "soc_ecp", route === "stutsc" ? "stutsc" : b !== undefined ? "inpsoc" : undefined);
}

export const socRouteLabel = (r) => ({ inpsoc: "INPSOC", stutsc: "STUTSC", basis: "official SOC basis" })[r] || r;
export const socGuessLabel = (g) => (g ? String(g).toUpperCase() : "from scratch");

/** How many SOC keys the patches change. */
export const socChanged = (st) => Object.keys(st.patches).filter((k) => k === "soc" || SOC_SUB.includes(k)).length;
export function socReset(st) { for (const k of ["soc", ...SOC_SUB]) delete st.patches[k]; st.hand = null; }

/* ---------------------------------------------------------------- the form document (UXR2-SF2 A.6)
 * CRYSTAL's rows are the fields of the run's mace.optionform/1 document (result.optionform, setup.py to_optionform),
 * drawn by schema_form.js; result.post names where each key's value is posted: "answers", "patches" or "flags" (a
 * charged-system switch, "charge.<switch id>"). The two functions below keep the request what the legacy rows made. */
const CHARGE_KEY = "charge.";
// flags that are not a charged-system switch (Starting spins, BAND's --static-kpath)
const NOT_CHARGE = new Set(["atomspin", "static_kpath"]);
const anyCharge = (flags) => Object.keys(flags || {}).some((k) => !NOT_CHARGE.has(k));

/** The values a form is drawn with: the keys the state holds (what you set), as the form holds them. A yes/no
 * answer reads true or false; the Charged system switch is on while you turned it on before giving a switch. */
export function valuesOf(result, answers, patches, flags, chargeOn = false) {
  const doc = (result && result.optionform) || { fields: [] }, post = (result && result.post) || {}, out = {};
  for (const f of doc.fields || []) {
    const k = f.key, to = post[k];
    if (k.startsWith(CHARGE_KEY)) {
      const id = k.slice(CHARGE_KEY.length);
      if (flags && Object.prototype.hasOwnProperty.call(flags, id)) out[k] = flags[id];
    } else if (k === "charged") {
      if (chargeOn && !anyCharge(flags)) out[k] = true;
    } else if (to === "patches") {
      if (patches && Object.prototype.hasOwnProperty.call(patches, k) && patches[k] !== null) out[k] = patches[k];
    } else if (to === "answers" && answers && Object.prototype.hasOwnProperty.call(answers, k)) {
      const v = answers[k];
      out[k] = f.type === "bool" ? [true, "y", "Yes", "yes"].includes(v) : v;
    }
  }
  return out;
}

/** Write each changed key of `values` back into the state as the legacy rows did; returns the history labels. An
 * answer or a settings-file row goes through applyEdit with its row of result.form (a value equal to the row's
 * default drops the answer; a yes/no stays true or false); a spin-orbit key through socSet against result.soc.base
 * (the ECP route as socSetRoute: the official basis drops soc_ecp, INPSOC writes no key unless the base had one); a
 * charged-system switch into the flags (Charged system itself posts nothing: turned off, it drops the switches). */
export function applyValues(st, result, values, withValue) {
  const post = (result && result.post) || {}, rows = (result && result.form) || [];
  const base = ((result && result.soc) || {}).base || {};
  const labels = [];
  for (const [k, raw] of Object.entries(values)) {
    // a number typed in a field with a unit comes as {value, unit} (schema_form.js posted): the value
    const v = raw && typeof raw === "object" && !Array.isArray(raw) && "value" in raw && "unit" in raw ? raw.value : raw;
    if (k === "charged") {
      st.chargeOn = v === true;
      if (v !== true && anyCharge(st.flags)) {
        st.flags = Object.fromEntries(Object.entries(st.flags).filter(([x]) => NOT_CHARGE.has(x)));
        st.hand = null;
        labels.push("Charged system off");
      }
      continue;
    }
    if (k.startsWith(CHARGE_KEY)) {
      const id = k.slice(CHARGE_KEY.length);
      st.flags = withValue(st.flags, id, v === "" || v === null ? undefined : v);
      st.hand = null;
      labels.push(v === undefined ? `${id} removed` : `${id} ${typeof v === "object" ? JSON.stringify(v) : v}`);
      continue;
    }
    const row = rows.find((x) => x.id === k);
    if (row) {
      labels.push(applyEdit(st, row, v === undefined ? null : v));
      continue;
    }
    if (post[k] !== "patches") continue;
    const was = socValue(st, base, k);
    if (k === "soc") socSwitch(st, base, v === true);
    else if (k === "soc_ecp") socSetRoute(st, base, v === "stutsc" ? "stutsc" : "inpsoc");
    else if (k === "soc_basis" && v) socSetRoute(st, base, "basis", v);
    else socSet(st, base, k, v);
    labels.push(`${k} ${was ?? "default"} → ${v ?? "default"}`);
  }
  return labels;
}
