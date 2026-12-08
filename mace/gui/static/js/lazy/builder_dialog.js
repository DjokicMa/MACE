/* The Builder's generic dialog (BUILDER BK90, §2.3): a kind's form (setup/schema_form.js, the fields
 * from the kind's options), a readout from the run route's preview, and Create.
 *  - a kind that builds on a structure opens on the shared frame (builder_util.js) on the open
 *    document, as a new document only unless its panel offers This structure (builder_swap.js);
 *  - a kind that builds from nothing opens a panel of its own, with the frame's classes, the form and
 *    the readout (atoms, the period or the cell, the summary) but no drawing in the viewport;
 *  - a pool kind, or one whose size is unknown, previews and builds through a task (202);
 *  - a seeded kind sends back the seed of the last preview, so the build equals the preview;
 *  - the live preview pane (builder_preview.js, UX-BLD2): the result in 3D beside the form, updated as the
 *    values change, with its readout; Create equals the preview; a report kind shows its output there live,
 *    with Copy, Save as… and Close;
 *  - a refused preview or build shows each reason under the field it names (the rest above the form), and the
 *    dialog stays open; a required field left empty is a hint in the pane, and Create waits for it (B9);
 *  - elements are chips that open the periodic table, atoms the selection's chip that follows the viewport
 *    selection, 2-4 choices segments (UX-BLD1 §1.1); the title is the menu title without its "…" (B10).
 * The values typed last are kept per kind in this browser (the selection and the seed are not). */
import { panel, loadCss } from "./lazy_util.js";
import { openBuilder, openResult, stemOf } from "./builder_util.js";
import { grayWhy, render } from "../setup/schema_form.js";
import * as P from "./builder_preview.js";

const css = Promise.all([loadCss(import.meta.url, "../../css/dialogs.css"), loadCss(import.meta.url, "../../css/builders.css"),
  loadCss(import.meta.url, "../../css/builder_form.css"), P.css]);
const NOT_KEPT = new Set(["seed", "atoms"]);
const SMILES_HEAD = "RDKit could not read this SMILES: ";     // molecule.R_MOL_1 with syntax "SMILES"
const fieldsOf = (kind) => (kind.form && Array.isArray(kind.form.fields) ? kind.form.fields : []);
/** B10: the dialog's title is its menu title without the "…" (the kind's own title stays MCP's and the listings'). */
export const dialogTitle = (kind) => String((kind.placement && kind.placement.menu_title) || kind.title || "").replace(/…$/, "");
// B9: the hint shown while a required field is still empty (by the first such field; else by its type: P.promptOf)
const HINTS = { "wulff.element": "Choose an element to see the particle", "cluster.element": "Choose an element to see the cluster",
  "smiles.text": "Type or paste a SMILES", "swap.group": "Choose a group", "attach.group": "Choose a group",
  "swap.smiles": "Type or paste a SMILES", "attach.smiles": "Type or paste a SMILES", "file.input": "Choose a Molfile or SDF file" };
// a list with nothing offered (a moiré twist angle the layers have none of, R-moire-1) says why, not "Choose …"
const noneOffered = (f) => { const cs = f.choices || []; return cs.length && cs.every((c) => c.offered === false) ? cs[0].reason || cs[0].label : ""; };
const hintOf = (f) => f.hint || HINTS[f.key] || noneOffered(f) || P.promptOf(f);
// FIX-W20 b21 (REV-W20b ruling): a kind that needs one value of a group of fields, none required alone (Wulff's
// facet energies, R-nano-3): until one of them is touched, its refusal is the pane's hint and Create's reason;
// the group and its sentence are the kind's own (its manifest entry's one_of)

/** Open `kind` (a manifest entry). A grayed kind's command cannot run; called anyway, it says why. A panel
 * (BK109) passes `opts` for the shared frame: {results, defaultResult, drawPreview(p, r, api, core) -> p,
 * params(api, live) -> extra params (inPlace, n, blocked)}, on either host gate(state) -> Create's {label,
 * disabled}, and without a document answered(r) and go() (Create's own run); without them the dialog is as
 * before. A pool kind's dialog has its Work folder (builder_job.js). */
export async function open(H, kind, opts = {}) {
  if (kind.available === false) {
    // refused only by licenses: the GUI's acknowledgment (licenses.ACK_HOW, F456-30), the user's own act
    const A = (kind.refusals || []).some((r) => r.fix === "acknowledge") ? await import("./builder_ack.js") : null;
    const fresh = A && A.isAckOnly(kind) ? await A.acknowledged(H, kind, dialogTitle(kind)) : null;
    if (fresh) return open(H, fresh, opts);
    if (fresh === null) H.toast(`${dialogTitle(kind)}: ${((kind.refusals || [])[0] || {}).reason || "Not available here"}`, "info");
    return null;
  }
  const values = startValues(H, kind);
  const onDoc = (kind.accepts || []).length > 0;
  // the server's form for this structure and these values (its choices may depend on them, BK27; the Builder
  // tables' presets, titles and lines, the seed's section): asked once before the dialog draws
  let form = kind.form;
  try {
    const S = H.shell(), d = S.activeDoc();
    const source = onDoc && d && d.kind === "structure" ? await S.sourceOf(d) : undefined;
    form = await H.api(`builder/form/${kind.id}`, { body: { source, values, show_academic: false } });
  } catch (e) { /* the manifest's form */ }
  const k = { ...kind, form }, J = k.pool && await import("./builder_job.js"), h = J ? J.wrap(H, k) : H;
  const r = await (onDoc ? onFrame(h, k, values, opts) : onPanel(h, k, values, opts));
  return J ? J.attach(h, k, r) : r;
}

function startValues(H, kind) {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem("mace.gui.builder." + kind.id + ".v1") || "{}") || {}; } catch (e) { saved = {}; }
  const v = {};
  for (const f of fieldsOf(kind)) if (!NOT_KEPT.has(f.type) && Object.prototype.hasOwnProperty.call(saved, f.key)) v[f.key] = saved[f.key];
  // a selection kind starts from the selected atoms (the GUI's atom numbers start at 1); so does an atom field of
  // any kind opened with atoms selected (the Enumerate dialog's Atoms chip, F3-48): the chip follows the selection
  const { ed } = H.editor(), sel = ed ? [...ed.selection].sort((a, b) => a - b) : [];
  if (sel.length) for (const f of fieldsOf(kind)) if (f.type === "atoms") v[f.key] = sel.map((i) => i + 1);
  return v;
}

function keep(kind, values) {
  const v = {};
  for (const f of fieldsOf(kind)) if (!NOT_KEPT.has(f.type) && values[f.key] !== undefined) v[f.key] = values[f.key];
  try { localStorage.setItem("mace.gui.builder." + kind.id + ".v1", JSON.stringify(v)); } catch (e) { /* private window */ }
}

/** A run route's answer: at once, or (202) its task's result. */
async function ask(H, route, body, signal, onUpdate = null) {
  const r = await H.api(route, { body, signal, withStatus: true });
  if (r.status === 202 && r.data && r.data.task) return H.shell().awaitTask(r.data.task, onUpdate);
  return r.data;
}

/** The open structure's atoms for an atom field's chip: the selection (numbers from 1) and each number's symbol. */
function pickAtoms(H) {
  const { ed } = H.editor(), s = ed && ed.structure, syms = (s && s.symbols) || [];
  return { selected: ed ? [...ed.selection].sort((a, b) => a - b).map((i) => i + 1) : [], symbol: (n) => syms[n - 1] || "" };
}

/** The form, the refusal list and the report view in `host`; `sourceFn()` gives the source for a
 * new form when a field the form names in refresh_on changes (BK27). `seedOf()` is the last preview's seed and
 * `newSeed()` asks a preview with a fresh one (the seed's Keep and New, issue 23). */
function makeForm(H, kind, host, values, onChange, sourceFn, seedOf = () => null, newSeed = () => {}) {
  host.innerHTML = '<div class="bld-alert" role="alert" hidden><ul class="bld-refusals" hidden></ul></div><div class="bld-form"></div>';
  const refs = host.children[0].firstElementChild, box = host.children[1];
  let n = 0, last = [], spec = kind.form;
  const S = H.shell();
  const form = render(box, kind.form, values, (v, { refresh }) => {
    if (refresh) {
      const k = ++n;
      Promise.resolve(sourceFn()).then((source) => H.api(`builder/form/${kind.id}`, { body: { source, values: v, show_academic: false } }))
        .then((next) => { if (k === n) { spec = next; form.update(next); } }).catch((e) => { if (k === n) refusals([{ reason: e.message }]); });
    }
    onChange(v);
  }, { segments: true, singleLine: true, tierKey: `builder:${kind.id}`, heading: 3,
    pickElements: (anchor, cur, cb) => S.pickElement(anchor, cb, { recent: true }), pickAtoms: () => pickAtoms(H) });
  // the fields the user touched (b21: a group's refusal waits for one of its fields)
  const touched = new Set();
  const touch = (e) => { const r = e.target && e.target.closest && e.target.closest(".sf-field[data-key]"); if (r) touched.add(r.dataset.key); };
  box.addEventListener("change", touch, true);
  // typing previews too (the form tells only a committed change): the pane's delay paces it
  box.addEventListener("input", (e) => { touch(e); onChange(form.values()); });
  const rowOf = (key) => box.querySelector(`.sf-field[data-key="${CSS.escape(key)}"]`);
  /** B9: each refusal under the field its axis names (a shown row), the others at the top. */
  function place() {
    box.querySelectorAll(".bld-field-refusal").forEach((x) => x.remove());
    const top = [];
    for (const r of last) {
      // issue 22: a SMILES RDKit cannot read yet is a hint under the SMILES field (RDKit's reason kept), not an error
      const part = String((r && r.reason) || "").startsWith(SMILES_HEAD) ? r.reason.slice(SMILES_HEAD.length) : null;
      const sm = part !== null ? fieldsOf({ form: spec }).find((x) => /smiles$|\.text$/.test(x.key) && rowOf(x.key) && !rowOf(x.key).hidden) : null;
      const row = sm ? rowOf(sm.key) : r && r.axis ? rowOf(r.axis) : null;
      if (!row || row.hidden) { top.push(r); continue; }
      const p = document.createElement("p");
      p.className = sm ? "bld-field-refusal bp-soft" : "bld-field-refusal";
      p.setAttribute("role", sm ? "status" : "alert");
      const fd = sm ? null : fieldsOf({ form: spec }).find((x) => x.key === r.axis);
      p.textContent = sm ? `Not a complete SMILES yet: ${part}` : P.fieldSentence(r.axis, fd && fd.label, fd && fd.units, r.reason);
      row.appendChild(p);
    }
    refs.innerHTML = top.map((r) => `<li>${H.esc(r.reason)}</li>`).join("");
    refs.hidden = refs.parentElement.hidden = !refs.children.length;
    const dlg = host.closest("dialog");
    if (dlg) P.reasonInView(dlg, dlg.querySelector(".bld-go"));
  }
  const refusals = (list) => { last = list || []; place(); };
  /** The seed's line: "Not set: random (last: <seed>)" with Keep (the last seed into the field) and New. */
  function seedRow() {
    const row = rowOf("seed"), meta = row && row.querySelector(".sf-meta");
    const s = seedOf();
    if (!meta || !/^Not set/.test(meta.textContent) || s === null || s === undefined) return;
    meta.textContent = `Not set: random (last: ${s})`;
    meta.insertAdjacentHTML("beforeend", '<span class="bld-seed"><button type="button" class="tb-btn-text" data-seed="keep">Keep</button>'
      + '<button type="button" class="tb-btn-text" data-seed="new">New</button></span>');
    meta.querySelector('[data-seed="keep"]').addEventListener("click", () => {
      const input = row.querySelector("[data-part]");
      input.value = String(seedOf());
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new Event("change", { bubbles: true }));
    });
    meta.querySelector('[data-seed="new"]').addEventListener("click", () => newSeed());
  }
  // a new draw of the form (a new form, a segment, a chip) loses the placed refusals and the seed's buttons
  new MutationObserver(() => { place(); seedRow(); }).observe(box, { childList: true });
  /** The required fields still empty (shown, nothing typed, no default): the hint and Create's reason. */
  const unset = (v) => v === undefined || v === null || v === "" || (Array.isArray(v) && !v.length);
  const pending = () => {
    const vals = form.values();
    const out = fieldsOf({ form: spec }).filter((f) => {
      const row = rowOf(f.key);
      return f.required && row && !row.hidden && unset(vals[f.key]) && (!f.default || f.default.value === null || f.default.value === undefined);
    });
    // a group none of whose fields is touched or set: its hint, after the required fields' (b21)
    for (const grp of kind.one_of || []) {
      if (grp.keys.every((k) => !touched.has(k) && unset(vals[k]))) out.push({ key: grp.keys[0], label: grp.hint, hint: grp.hint, group: true });
    }
    return out;
  };
  // a field its visible_when hides (another field's value) is not posted (F456-49)
  const hidden = (key) => { const row = rowOf(key); return !!(row && row.hidden); };
  return { form, refusals, pending, seedRow, hidden, first: () => (last[0] ? last[0].reason : "") };
}

const paramsOf = (f, kind, seed) => {
  const p = f.form.values();
  for (const k of Object.keys(p)) if (f.hidden && f.hidden(k)) delete p[k];
  if (kind.seeded && seed !== null && p.seed === undefined) p.seed = seed;
  return p;
};

/** What a refused answer says: every reason under the form, else the error line. */
function failed(f, setError, e) {
  const rs = e && e.data && e.data.refusals;
  if (rs && rs.length) { f.refusals(rs); setError(""); } else { f.refusals([]); setError(e.message); }
}

/** Each field's value with the form's defaults under it (the name prefill reads them). */
const valuesOf = (f, kind) => {
  const v = {};
  for (const x of fieldsOf(kind)) if (x.default && x.default.value !== undefined && x.default.value !== null) v[x.key] = x.default.value;
  return { ...v, ...f.form.values() };
};

/** The preview pane on either host (UX-BLD2): o: {body: async () => the request's source part, setError,
 * gate(state), answered(r), formula: () => text}. Create's tooltip: the first missing value or reason. */
function pane(H, kind, dlg, f, o) {
  const live = P.mount(H, kind, dlg, {
    route: `builder/run/${kind.id}`, formula: o.formula, gate: o.gate,
    body: async () => ({ ...(await o.body()), params: paramsOf(f, kind, live.seed), preview: true }),
    key: () => JSON.stringify(f.form.values()),
    blocked: () => { const w = f.pending(); return w.length ? hintOf(w[0]) : ""; },
    onAnswer(r) { f.refusals([]); o.setError(""); if (kind.seeded) f.seedRow(); o.answered(r); },
    onError(e) { failed(f, o.setError, e); },
  });
  live.why = (g) => {
    const w = f.pending();
    return w.length ? (w[0].group ? w[0].hint : `${w[0].label || w[0].key} needs a value`) : g.disabled ? f.first() : "";
  };
  return live;
}

/* ---------------------------------------------------------------- on the shared frame */
function onFrame(H, kind, values, o = {}) {
  const S = H.shell(), route = `builder/run/${kind.id}`, short = kind.id.split(".").pop(), report = !(kind.produces || []).length;
  let f = null, live = null, g = { label: "Create", disabled: true }, fr = null;
  const title = dialogTitle(kind);
  // the frame's own preview is off: the pane previews (its update rule), and the viewport shows its ghosts
  const spec = {
    id: kind.id, title, route, results: o.results || ["new"], defaultResult: o.defaultResult, onlyNewReason: "Opens as a new document",
    preview: false, wide: true, hideResult: !o.results,
    get primary() { return g.label; },
    render(host, api) {
      fr = api.frame;
      const ghost = P.ghostOf(kind, (api.ed && api.ed.structure || {}).pbc);
      f = makeForm(H, kind, host, values, () => live && live.change(), () => S.sourceOf(api.d), () => (live ? live.seed : null),
        () => { live.seed = null; live.change(true); });
      const nm = fr.dlg.querySelector(".bld-name");
      if (nm && !o.results) nm.insertAdjacentHTML("afterend", '<p class="bp-new">Opens in a new tab</p>');
      const refresh = () => {
        if (fr.closed) return;
        const p = fr.current();
        if (!fr.nameTouched && p.name) fr.nameEl.value = p.name;
        fr.updateResult(p);
        if (!p.error) fr.validateName(); else fr.updateGo();
        grayWhy(fr.goBtn, live.why(g));
        P.reasonInView(fr.dlg, fr.goBtn);
      };
      live = pane(H, kind, fr.dlg, f, {
        body: async () => ({ source: await S.sourceOf(api.d) }), setError: (m) => fr.setError(m),
        gate: (x) => { g = o.gate ? o.gate(x) : x; refresh(); },
        answered(r) { fr.lastPreview = r; if (!report) api.setPreview({ ...r, outline_only: false }); },
        formula: () => P.formulaOf((api.ed && api.ed.structure || {}).symbols),
      });
      // §1.1: the result as ghosts on the open document only when it is the same object; a 0D result is framed
      // by its atoms (no vacuum box); a selection kind's touched atoms get the scene's halo
      spec.drawPreview = (r, a, core) => {
        const p = { kind: kind.id };
        if (ghost && r.preview) {
          // a molecule result on the document's own atoms (b20: the route boxes it again)
          p.atoms = P.registered(core.decodePacked(r.preview), api.ed && api.ed.structure);
          if ((p.atoms.pbc || []).some(Boolean) && r.cell) p.cell = r.cell;
        }
        const at = fieldsOf(kind).find((x) => x.type === "atoms"), sel = at ? f.form.values()[at.key] : null;
        if (Array.isArray(sel)) p.halo = sel.map((n) => n - 1);
        return o.drawPreview ? o.drawPreview(p, r, api, core) : p;
      };
      // after the frame has wired its own footer (render runs inside its constructor)
      if (report) { setTimeout(() => { if (!live.closed) P.reportFoot(H, fr.dlg, live, () => fr.discard("cancel")); }, 0); spec.go = async () => {}; }
      // B12: an atom chip follows the viewport selection while the dialog is open (not once typed by hand)
      api.onSel = () => host.querySelectorAll(".sf-field[data-type='atoms'] [data-sf-atoms]").forEach((c) => {
        const b = c.parentElement.querySelector("[data-sf-usesel]");
        if (b) b.click();
      });
      document.addEventListener("mace-selection", api.onSel);
      setTimeout(() => live.change(live.auto), 0);
    },
    onClose(api) { if (api.onSel) document.removeEventListener("mace-selection", api.onSel); if (live) live.close(); },
    params(api) {
      const v = valuesOf(f, kind), fo = P.formulaOfAnswer(kind, live && live.last, v);
      const name = fo ? P.nameOf(kind, fo, v) : `${stemOf(api.d.title)}_${short}`;
      return { params: paramsOf(f, kind, live ? live.seed : null), name, label: `${kind.title} of ${api.d.title}`, blocked: g.disabled,
        ...(o.params ? o.params(api, live) : {}) };
    },
  };
  return openBuilder(H, spec);
}

/* ---------------------------------------------------------------- without a document */
async function onPanel(H, kind, values, o = {}) {
  const S = H.shell(), route = `builder/run/${kind.id}`, id = `builder-${kind.id}`, report = !(kind.produces || []).length;
  const old = document.getElementById(id);
  if (old && old.open) { const x = old.querySelector(".bld-params input, .bld-params select, .bld-params textarea"); (x || old).focus(); return old; }
  if (old) old.remove();
  await css;
  const body = document.createElement("div");
  body.className = "bld-body";
  // B11: no Result row when New tab is the only result; the Name, prefilled from the preview
  body.innerHTML = `<fieldset class="bld-params"></fieldset><div class="bld-readout" aria-live="polite"></div>
    <div class="bld-error" role="alert" hidden></div>
    <div class="bld-out"><label class="bld-row bld-name"><span>Name</span><input type="text" spellcheck="false" autocomplete="off" aria-label="Name of the new document"></label>
      <p class="bp-new">Opens in a new tab</p></div>`;
  const foot = `<div class="bld-foot"><span class="bld-spacer"></span><button class="tb-btn-text" data-act="cancel">Cancel</button>
    <button class="tb-btn-text primary bld-go" data-act="go"><span class="bld-fill"></span><span class="bld-go-label">Create</span></button></div>`;
  let closed = false, busy = false, live = null, g = { label: "Create", disabled: true }, touched = false;
  const q = (s) => body.querySelector(s), err = q(".bld-error"), nameEl = q(".bld-name input");
  const setError = (m) => { err.hidden = !m; err.textContent = m || ""; };
  // b18: empty, with a placeholder, until a preview gives the formula; an untyped name follows the preview
  nameEl.placeholder = "Named from the preview";
  const nameFor = (r) => { const v = valuesOf(f, kind), fo = P.formulaOfAnswer(kind, r, v); return fo || (r && r.outline_only) ? P.nameOf(kind, fo || "structure", v) : ""; };
  // drawn before the panel opens, so the panel's first field takes the focus
  const title = dialogTitle(kind);
  const f = makeForm(H, kind, q(".bld-params"), values, () => live && live.change(), () => undefined, () => (live ? live.seed : null),
    () => { live.seed = null; live.change(true); });
  const dlg = panel(H, { id, title, body, foot, wide: true, resizable: true, onClose: () => { closed = true; if (live) live.close(); } });
  dlg.classList.add("builder-dialog");
  dlg.dataset.builder = kind.id;
  dlg.addEventListener("close", () => setTimeout(() => { if (!dlg.open) dlg.remove(); }, 0), { once: true });
  const go = dlg.querySelector(".bld-go"), label = go.querySelector(".bld-go-label");
  function gate() {
    if (busy || !live) return;
    // an untyped name of an earlier preview goes once the values differ from it and no preview is on its way
    // (Auto-update off, a hint, a refusal); the next preview names it again
    const st = live.el.querySelector(".bp-view").dataset.state;
    if (!touched && (st === "stale" || st === "hint")) nameEl.value = "";
    // an empty untyped name is the built structure's (Create (not previewed) names it from the result)
    const bad = (touched || nameEl.value !== "") && !P.nameOk(nameEl.value);
    nameEl.setAttribute("aria-invalid", String(bad));
    go.disabled = g.disabled || bad;
    label.textContent = g.label;
    grayWhy(go, live.why(g) || (bad ? "Name: letters, digits, _, . and - only, starting with a letter or digit" : ""));
    P.reasonInView(dlg, go);
  }
  live = pane(H, kind, dlg, f, {
    body: async () => ({}), setError, gate: (x) => { g = o.gate ? o.gate(x) : x; gate(); }, formula: () => "structure",
    answered(r) {
      dlg.dataset.previewN = String(r.n || 0);
      // an outline-only answer of a kind with no one-element formula: no formula rather than a stale one
      if (!touched) nameEl.value = nameFor(r);
      if (o.answered) o.answered(r);
      gate();
    },
  });
  nameEl.addEventListener("input", () => { touched = true; gate(); });
  const create = o.go || build;
  async function build() {
    if (busy || closed || report || go.disabled || f.pending().length) return;
    busy = true;
    go.disabled = true;
    let name = nameEl.value;
    try {
      const r = await ask(H, route, { params: paramsOf(f, kind, live.seed) }, undefined, (t) => {
        label.textContent = `Building… ${Math.round((t.progress || 0) * 100)}%`;
      });
      // not previewed and not named: the built structure's formula names it
      if (!name) name = P.nameOf(kind, ((r && (r.session || r.structure)) || {}).formula || "structure", valuesOf(f, kind));
      keep(kind, f.form.values());
      if (closed) { H.toast(`${title} ready`, "success", { label: "Open", run: () => openResult(H, S, null, r, name) }); return null; }
      f.refusals([]);
      setError("");
      dlg.close();
      if (r && r.on_finish_line) H.toast(r.on_finish_line, "info");   // what was saved (BK58)
      return await openResult(H, S, null, r, name);
    } catch (e) {
      if (closed) H.toast(`${title} failed: ${e.message}`, "error");
      else failed(f, setError, e);
      return null;
    } finally {
      busy = false;
      if (!closed) live.state();
    }
  }
  if (report) P.reportFoot(H, dlg, live, () => dlg.close());
  else {
    go.addEventListener("click", create);
    dlg.querySelector('[data-act="cancel"]').addEventListener("click", () => dlg.close());
  }
  dlg.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || e.shiftKey || e.ctrlKey || e.metaKey || !e.target || e.target.tagName !== "INPUT") return;
    e.preventDefault();
    e.target.dispatchEvent(new Event("change", { bubbles: true }));
    create();
  });
  dlg.__builder = { kind: kind.id, create, gate, live, params: () => paramsOf(f, kind, live.seed), preview: () => live.change(true) };
  live.change(live.auto);
  return dlg;
}
