/* Build Crystal… (crystal.build; BUILDER_UX_AUDIT.md §3, §4.0): the document-free builder panel on the frame's
 * classes (wide, resizable; the form left, the live preview pane right with its readout; Name · Cancel · Create):
 *  - Symmetry: the space group (a list grouped by crystal system, each group headed by the system's plain box,
 *    "Cubic, no symmetry (P1)", and a filter that takes a number or a symbol), its setting where it has two;
 *  - Lattice: a b c α β γ, the values the system fixes read-only with their reason ("= a (cubic)");
 *  - Atoms: one row per site (the element chip opens the periodic table; x y z; the position it sits on and its
 *    atom count); Add Atom puts a row on the first unused special position;
 *  - Special positions: the group's list; hovering or focusing a row marks that position in the preview (points
 *    as spheres, lines and planes as guides); a click puts the selected atom on it (a point) or keeps it on it (a
 *    line or plane: the free coordinates stay editable, the others follow); Show all positions marks every point;
 *  - Lower symmetry: Expand to P1 and Use a Subgroup… (the group's subgroup list, as Reduce Symmetry shows one: a
 *    row that needs another cell, origin or axes carries its tag and a second line with the atoms, its orientations
 *    and the new cell), each undoable in the dialog: the crystal is described in the chosen group, its site rows
 *    the group's; for a tagged row the lattice fields become the subgroup's cell and the readout names the change
 *    ("I4/mmm (No. 139), new cell: a′ = …"); Advanced has the orientation such a pick takes;
 *  - the preview updates as values change (builder_preview.js); a refusal shows under its field; the last values
 *    are kept in this browser once a crystal is created. */
import { panel, loadCss } from "./lazy_util.js";
import { openResult, fmtN } from "./builder_util.js";
import { dialogTitle } from "./builder_dialog.js";
import { grayWhy } from "../setup/schema_form.js";
import * as P from "./builder_preview.js";

const css = Promise.all([loadCss(import.meta.url, "../../css/dialogs.css"), loadCss(import.meta.url, "../../css/builders.css"),
  loadCss(import.meta.url, "../../css/builder_form.css"), P.css, loadCss(import.meta.url, "../../css/builder_crystal.css")]);
const KEY = "mace.gui.builder.crystal.build.v1";
const LAT = ["crystal.a", "crystal.b", "crystal.c", "crystal.alpha", "crystal.beta", "crystal.gamma"];
const NAMES = { "crystal.a": "a", "crystal.b": "b", "crystal.c": "c", "crystal.alpha": "α", "crystal.beta": "β", "crystal.gamma": "γ" };
// a refusal's field by its label and unit (U-061: "a must be at least 0.5 Å", "Merge distance must be at most 0.5 Å")
const FIELDS = { ...Object.fromEntries(Object.entries(NAMES).map(([k, n]) => [k, [n, LAT.indexOf(k) < 3 ? "Å" : "°"]])),
  "crystal.symprec": ["Merge distance", "Å"], "crystal.overlap": ["Overlap limit", ""], "crystal.sites": ["Sites", ""],
  "crystal.group": ["Space group", ""], "crystal.setting": ["Setting", ""] };
// the hints while the dialog is empty (mace.builder.crystal HINT_GROUP, HINT_ATOMS)
const HINT_GROUP = "Choose a space group", HINT_ATOMS = "Add an atom to see the crystal";
// mace.builder.crystal CHANGE_TAGS: a subgroup row's tag by the kind of its change of cell
const TAGS = { cell: "new cell", origin: "new origin", axes: "new axes" };
const plain = (s) => String(s || "").replace(/[₀-₉]/g, (d) => "0123456789"["₀₁₂₃₄₅₆₇₈₉".indexOf(d)]).replace(/[_\s]/g, "").toLowerCase();
const num = (x) => (x === "" || x === null || x === undefined ? null : Number(x));
const fmt = (x) => (Number.isFinite(x) ? String(Math.round(x * 1e6) / 1e6) : "");

/** A run route's answer: at once, or (202) its task's result. */
async function ask(H, route, body) {
  const r = await H.api(route, { body, withStatus: true });
  if (r.status === 202 && r.data && r.data.task) return H.shell().awaitTask(r.data.task);
  return r.data;
}

/** Open Build Crystal (a manifest entry). */
export async function open(H, kind) {
  const S = H.shell(), id = "builder-crystal.build", title = dialogTitle(kind);
  const old = document.getElementById(id);
  if (old && old.open) { (old.querySelector(".bc-sg") || old).focus(); return old; }
  if (old) old.remove();
  await css;
  const gf = ((kind.form && kind.form.fields) || []).find((f) => f.key === "crystal.group") || { choices: [], groups: [] };
  const labelOf = new Map((gf.choices || []).map((c) => [Number(c.value), c.label]));
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { saved = {}; }
  const st = { group: saved.group ?? null, setting: saved.setting || 1, box: saved.box || null, lat: { ...(saved.lat || {}) },
    rows: Array.isArray(saved.rows) ? saved.rows.map((r) => ({ el: r.el || "", f: (r.f || [0, 0, 0]).map(Number), lock: null })) : [],
    sel: 0, rep: null, rules: null, hover: null, showAll: !!saved.showAll, undo: [], subs: null, info: null, cell: null, shapes: [], note: null };
  const reports = new Map();
  const body = document.createElement("div");
  body.className = "bld-body bc-body";
  body.innerHTML = `<fieldset class="bld-params bc-form">
      <section class="bc-sec" data-sec="symmetry"><h3>Symmetry</h3>
        <div class="bld-row"><span>Space group</span><span class="bc-group"><input type="search" class="bc-filter" placeholder="Filter"
          aria-label="Filter the space groups" spellcheck="false" autocomplete="off"><select class="bc-sg" aria-label="Space group"></select></span></div>
        <label class="bld-row bc-setting-row" hidden><span>Setting</span><select class="bc-setting" aria-label="Setting">
          <option value="1">Setting 1</option><option value="2">Setting 2</option></select></label></section>
      <section class="bc-sec" data-sec="lattice"><h3>Lattice</h3><div class="bc-lat"></div></section>
      <section class="bc-sec" data-sec="atoms"><h3>Atoms</h3><table class="bc-atoms"><thead><tr><th>Element</th><th>x</th><th>y</th><th>z</th>
        <th>Position</th><th>Atoms</th><th><span class="sr-only">Remove</span></th></tr></thead><tbody></tbody></table>
        <button type="button" class="tb-btn-text bc-add">Add Atom</button></section>
      <section class="bc-sec" data-sec="positions"><div class="bc-sec-h"><h3>Special positions</h3><span class="su-switch bc-all">
        <input type="checkbox" role="switch" aria-label="Show all positions"${st.showAll ? " checked" : ""} aria-checked="${!!st.showAll}"><span aria-hidden="true">Show all positions</span></span></div>
        <ul class="bld-list bc-pos" role="listbox" aria-label="Special positions"></ul></section>
      <section class="bc-sec" data-sec="lower"><h3>Lower symmetry</h3><div class="bc-lower">
        <button type="button" class="tb-btn-text bc-p1">Expand to P1</button><button type="button" class="tb-btn-text bc-sub-btn" aria-expanded="false">Use a Subgroup…</button>
        <button type="button" class="tb-btn-text bc-undo" hidden>Undo</button></div>
        <div class="bc-subs" hidden><input type="search" class="bc-sub-filter" placeholder="Number or symbol" aria-label="Filter the subgroups" spellcheck="false">
          <ul class="bld-list bc-sub-list" role="listbox" aria-label="Subgroups"></ul><p class="bld-note bc-sub-note"></p></div></section>
      <details class="bc-adv"><summary>Advanced</summary><label class="bld-row"><span>Merge distance</span><span class="bld-inline">
        <input type="number" class="bc-symprec" step="any" min="0.000001" max="0.5" placeholder="0.001" aria-label="Merge distance"><span>Å</span></span></label>
        <label class="bld-row" title="A crystal with two atoms closer than this times the sum of their bond radii is refused (0 turns the check off)"><span>Overlap limit</span><span class="bld-inline">
        <input type="number" class="bc-overlap" step="0.05" min="0" max="1" placeholder="0.5" aria-label="Overlap limit"></span></label>
        <label class="bld-row" title="Which of a subgroup's equivalent orientations Use a Subgroup… takes (the tetragonal axis along a, b or c of a cubic crystal)"><span>Subgroup orientation</span><span class="bld-inline">
        <input type="number" class="bc-variant" step="1" min="1" placeholder="1" aria-label="Subgroup orientation"></span></label></details>
    </fieldset>
    <div class="bld-alert" role="alert" hidden><ul class="bld-refusals bc-top" hidden></ul></div>
    <div class="bld-readout" aria-live="polite"></div><div class="bld-error" role="alert" hidden></div>
    <div class="bld-out"><label class="bld-row bld-name"><span>Name</span><input type="text" spellcheck="false" autocomplete="off" aria-label="Name of the new document"></label>
      <p class="bp-new">Opens in a new tab</p></div>`;
  const foot = `<div class="bld-foot"><span class="bld-spacer"></span><button class="tb-btn-text" data-act="cancel">Cancel</button>
    <button class="tb-btn-text primary bld-go" data-act="go"><span class="bld-fill"></span><span class="bld-go-label">Create</span></button></div>`;
  const q = (s) => body.querySelector(s);
  const sg = q(".bc-sg"), filt = q(".bc-filter"), setSel = q(".bc-setting"), latBox = q(".bc-lat"), tbody = q(".bc-atoms tbody");
  const posList = q(".bc-pos"), err = q(".bld-error"), nameEl = q(".bld-name input"), top = q(".bc-top");
  let closed = false, busy = false, live = null, g = { label: "Create", disabled: true }, touched = false, refs = [];
  const dlg = panel(H, { id, title, body, foot, wide: true, resizable: true, onClose: () => { closed = true; if (live) live.close(); } });
  dlg.classList.add("builder-dialog", "bc-dialog");
  dlg.dataset.builder = kind.id;
  dlg.dataset.panel = "builder_crystal";
  dlg.addEventListener("close", () => setTimeout(() => { if (!dlg.open) dlg.remove(); }, 0), { once: true });
  const go = dlg.querySelector(".bld-go"), goLabel = go.querySelector(".bld-go-label");
  nameEl.placeholder = "Named from the preview";

  /* ---------------------------------------------------------------- the group list */
  function fillGroups() {
    const f = plain(filt.value);
    const hit = (n) => !f || String(n).startsWith(f) || plain(labelOf.get(n) || "").includes(f);
    const cur = st.box ? `box:${st.box}` : st.group ? String(st.group) : "";
    let html = `<option value=""${cur ? "" : " selected"} disabled>Choose a space group…</option>`;
    for (const grp of gf.groups || []) {
      const vals = grp.values.filter(hit), box = `${grp.label}, no symmetry (P1)`, boxHit = !f || plain(box).includes(f);
      if (!vals.length && !boxHit) continue;
      html += `<optgroup label="${H.esc(grp.label)}">` + (boxHit ? `<option value="box:${H.esc(grp.label)}">${H.esc(box)}</option>` : "")
        + vals.map((n) => `<option value="${n}">${H.esc(labelOf.get(n) || String(n))}</option>`).join("") + "</optgroup>";
    }
    sg.innerHTML = html;
    sg.value = cur;
    if (sg.value !== cur) sg.value = "";
  }
  filt.addEventListener("input", fillGroups);
  filt.addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    e.preventDefault();
    const first = [...sg.options].find((o) => o.value && !o.disabled);
    if (first) { sg.value = first.value; sg.dispatchEvent(new Event("change")); }
  });
  sg.addEventListener("change", () => {
    const v = sg.value;
    if (!v) return;
    effective();
    if (v.startsWith("box:")) { st.box = v.slice(4); st.group = 1; } else { st.box = null; st.group = Number(v); }
    st.setting = 1;
    st.note = null;
    st.rows.forEach((r) => { r.lock = null; });
    load();
  });
  setSel.addEventListener("change", () => { st.setting = Number(setSel.value); st.note = null; load(); });

  /** The positions report of a group (cached), with its subgroups when asked. */
  async function report(group, setting, subgroups = false) {
    const k = `${group}:${setting}:${subgroups}`;
    if (!reports.has(k)) {
      reports.set(k, ask(H, "builder/run/crystal.positions", { params: { "crystal.group": group, "crystal.setting": setting,
        "crystal.subgroups": subgroups }, preview: true }).then((r) => r.report, (e) => { reports.delete(k); throw e; }));
    }
    return reports.get(k);
  }
  /** After a new group or setting: its positions, its lattice rules (a box's: its system's), the form again. */
  async function load() {
    if (!st.group) { draw(); return; }
    try {
      const rep = await report(st.group, st.setting);
      if (closed) return;
      st.rep = rep;
      st.rules = st.box ? ((rep.boxes || []).find((b) => b.system === st.box) || rep.lattice).fields : rep.lattice.fields;
      if (!(rep.settings || [1]).includes(st.setting)) st.setting = 1;
      setError("");
    } catch (e) { setError(e.message); }
    draw();
  }

  /* ---------------------------------------------------------------- the lattice */
  /** The value a field has: typed where free, else the system's (the length it equals, or its angle). */
  function valueOf(k) {
    const r = st.rules && st.rules[k];
    if (!r || r.rule === "free") return num(st.lat[k]);
    return r.rule === "same" ? valueOf(r.ref) : Number(r.ref);
  }
  /** Before a change of group: the cell as it is, so the next group keeps it (a lower symmetry never changes it). */
  function effective() { if (st.rules) for (const k of LAT) { const v = valueOf(k); if (v !== null && Number.isFinite(v)) st.lat[k] = v; } }
  function drawLattice() {
    latBox.innerHTML = LAT.map((k) => {
      const r = st.rules && st.rules[k], fixed = r && r.rule !== "free", v = fixed ? valueOf(k) : st.lat[k];
      const unit = LAT.indexOf(k) < 3 ? "Å" : "°";
      return `<label class="bc-lf" data-key="${k}"><span class="bc-ln">${NAMES[k]}</span><span class="unit-in"><input class="field" type="number" step="any"
        data-k="${k}" value="${H.esc(v === null || v === undefined || !Number.isFinite(Number(v)) ? "" : fmt(Number(v)))}"${fixed ? " readonly tabindex=\"-1\"" : ""}
        aria-label="${NAMES[k]}"><span>${unit}</span></span>${fixed ? `<span class="bc-why">${H.esc(r.reason)}</span>` : ""}</label>`;
    }).join("");
    latBox.querySelectorAll("input:not([readonly])").forEach((inp) => inp.addEventListener("input", () => {
      st.lat[inp.dataset.k] = inp.value;
      latBox.querySelectorAll("input[readonly]").forEach((x) => { const v = valueOf(x.dataset.k); x.value = v === null ? "" : fmt(v); });
      change();
    }));
  }

  /* ---------------------------------------------------------------- the atoms */
  const sitesText = () => st.rows.filter((r) => r.el).map((r) => `${r.el} ${r.f.map((x) => fmt(Number(x))).join(" ")}`).join("\n");
  function rowHtml(r, i) {
    const info = st.info && st.info.sites && st.info.sites[st.rows.slice(0, i).filter((x) => x.el).length];
    const p = info && info.position !== null && info.position !== undefined && st.rep ? st.rep.positions[info.position] : null;
    const at = p ? `${p.multiplicity}${p.letter} · ${p.site_symmetry || "?"}` : "—";
    const color = window.MACE && window.MACE.elementColor ? window.MACE.elementColor(r.el) : "";
    const piv = r.lock !== null && st.rep ? pivots(st.rep.positions[r.lock]) : null;
    const chip = r.el ? `<button type="button" class="sf-chip sf-el bc-el" aria-label="Atom ${i + 1}: ${H.esc(r.el)}, change"><span class="sf-el-dot"
      style="background:${H.esc(color)}" aria-hidden="true"></span>${H.esc(r.el)} <span aria-hidden="true">▾</span></button>`
      : `<button type="button" class="sf-chip sf-el sf-empty bc-el" aria-label="Atom ${i + 1}: no element, pick">Pick…</button>`;
    return `<tr data-i="${i}" aria-selected="${i === st.sel}"><td>${chip}</td>${[0, 1, 2].map((k) => `<td><input class="field bc-xyz" type="number" step="any"
      data-c="${k}" value="${H.esc(fmt(Number(r.f[k])))}" aria-label="Atom ${i + 1} ${"xyz"[k]}"${piv && !piv.includes(k) ? " readonly" : ""}></td>`).join("")}
      <td class="bc-at">${H.esc(at)}</td><td class="bc-n">${info ? fmtN(info.multiplicity) : "—"}</td>
      <td><button type="button" class="icon-btn sm bc-rm" aria-label="Remove atom ${i + 1}">${H.icon("x")}</button></td></tr>`;
  }
  function drawAtoms() {
    tbody.innerHTML = st.rows.map(rowHtml).join("");
    q(".bc-add").disabled = !st.rep;
    grayWhy(q(".bc-add"), st.rep ? "" : `${HINT_GROUP} first.`);
  }
  const rowOf = (e) => { const tr = e.target.closest("tr[data-i]"); return tr ? Number(tr.dataset.i) : -1; };
  tbody.addEventListener("focusin", (e) => { const i = rowOf(e); if (i >= 0 && i !== st.sel) { st.sel = i; tbody.querySelectorAll("tr").forEach((t) => t.setAttribute("aria-selected", String(Number(t.dataset.i) === i))); } });
  tbody.addEventListener("click", (e) => {
    const i = rowOf(e);
    if (i < 0) return;
    if (e.target.closest(".bc-rm")) { st.rows.splice(i, 1); st.sel = Math.max(0, Math.min(st.sel, st.rows.length - 1)); drawAtoms(); change(); return; }
    if (e.target.closest(".bc-el")) pick(i, e.target.closest(".bc-el"));
  });
  tbody.addEventListener("input", (e) => {
    const i = rowOf(e), c = e.target.dataset && e.target.dataset.c;
    if (i < 0 || c === undefined) return;
    const r = st.rows[i];
    r.f[Number(c)] = num(e.target.value) ?? 0;
    if (r.lock !== null) { onVariety(r, st.rep.positions[r.lock]); tbody.querySelectorAll(`tr[data-i="${i}"] input[readonly]`).forEach((x) => { x.value = fmt(r.f[Number(x.dataset.c)]); }); }
    change();
  });
  function pick(i, anchor) {
    S.pickElement(anchor, (sym) => { if (!sym || closed) return; st.rows[i].el = sym; drawAtoms(); change(); }, { recent: true });
  }
  q(".bc-add").addEventListener("click", () => {
    if (!st.rep) return;
    const used = st.rows.map((r) => r.f.map((x) => fmt(Number(x))).join(" "));
    const p = st.rep.positions.find((x) => x.dimension === 0 && !used.includes(x.representative.map(fmt).join(" "))) || st.rep.positions[st.rep.positions.length - 1];
    st.rows.push({ el: "", f: p.representative.slice(), lock: null });
    st.sel = st.rows.length - 1;
    drawAtoms();
    const chip = tbody.querySelector(`tr[data-i="${st.sel}"] .bc-el`);
    if (chip) pick(st.sel, chip);
    change();
  });

  /* ---------------------------------------------------------------- the special positions */
  /** A line's or a plane's free coordinates (its pivot columns: x of "x, x, z" is 0, z is 2). */
  const pivots = (p) => (p.directions || []).map((d) => d.findIndex((x) => Math.abs(x - 1) < 1e-9));
  /** The atom kept on a variety: its free coordinates as typed, the others from them. */
  function onVariety(r, p) {
    const pv = pivots(p), lam = pv.map((c) => Number(r.f[c]) - p.representative[c]);
    r.f = [0, 1, 2].map((k) => p.representative[k] + p.directions.reduce((t, d, j) => t + d[k] * lam[j], 0));
  }
  const posText = (p) => `${p.multiplicity}${p.letter || ""}`;
  function drawPositions() {
    posList.innerHTML = st.rep ? st.rep.positions.map((p, i) => `<li role="option" tabindex="0" data-p="${i}" data-dim="${p.dimension}"><b>${H.esc(posText(p))}</b>
      <span class="bc-ss">${H.esc(p.site_symmetry || "")}</span><span class="sub">${H.esc(p.coordinates)}</span></li>`).join("")
      : `<li class="bld-empty" id="bc-pos-none" role="option" aria-disabled="true" title="${HINT_GROUP}" aria-describedby="bc-pos-none">${HINT_GROUP}</li>`;
  }
  const hover = (i) => { if (st.hover !== i) { st.hover = i; marks(); } };
  posList.addEventListener("mouseover", (e) => { const li = e.target.closest("li[data-p]"); if (li) hover(Number(li.dataset.p)); });
  posList.addEventListener("mouseleave", () => hover(null));
  posList.addEventListener("focusin", (e) => { const li = e.target.closest("li[data-p]"); if (li) hover(Number(li.dataset.p)); });
  posList.addEventListener("focusout", () => hover(null));
  const use = (li) => {
    const p = st.rep.positions[Number(li.dataset.p)], r = st.rows[st.sel];
    if (!r) return;
    if (p.dimension === 0) { r.f = p.representative.slice(); r.lock = null; } else if (p.dimension === 3) r.lock = null;
    else { r.lock = Number(li.dataset.p); onVariety(r, p); }
    drawAtoms();
    change();
  };
  posList.addEventListener("click", (e) => { const li = e.target.closest("li[data-p]"); if (li) use(li); });
  posList.addEventListener("keydown", (e) => { const li = e.target.closest("li[data-p]"); if (li && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); use(li); } });
  q(".bc-all input").addEventListener("change", (e) => { st.showAll = e.target.checked; e.target.setAttribute("aria-checked", String(st.showAll)); marks(); });

  /** The marks on the preview viewer: the hovered position (and every point with Show all positions). */
  function marks() {
    const M = window.MACE, pane = live && live.el;
    const v = pane && pane.dataset.drawn === "atoms" && M && M.viewer ? M.viewer("bld-preview-gl") : null;
    if (!v) { if (pane) pane.dataset.marked = "0"; return; }
    st.shapes.splice(0).forEach((x) => v.removeShape(x));
    const cell = (live.structure && live.structure.cell) || st.cell;
    if (st.rep && cell) {
      const cart = (f) => { const c = [0, 1, 2].map((k) => f[0] * cell[0][k] + f[1] * cell[1][k] + f[2] * cell[2][k]); return { x: c[0], y: c[1], z: c[2] }; };
      const draw = (p, color, opacity) => {
        // a point's mark is larger than an atom, so an occupied position shows as a halo around its atoms
        if (p.dimension === 0) p.orbit.forEach((f) => st.shapes.push(v.addSphere({ center: cart(f), radius: 0.62, color, opacity })));
        for (const gd of p.guides || []) {
          if (p.dimension === 1) { const s = segment(gd.point, gd.directions[0]); if (s) st.shapes.push(v.addCylinder({ start: cart(s[0]), end: cart(s[1]), radius: 0.1, color, opacity: Math.min(1, opacity + 0.25), fromCap: 1, toCap: 1 })); }
          else { const poly = polygon(gd.point, gd.directions); if (poly) st.shapes.push(v.addCustom(mesh(poly.map(cart), color, opacity * 0.6))); }
        }
      };
      if (st.showAll) st.rep.positions.forEach((p) => { if (p.dimension === 0) draw(p, M.cssVar("--text-3"), 0.35); });
      if (st.hover !== null && st.rep.positions[st.hover]) draw(st.rep.positions[st.hover], M.cssVar("--accent"), 0.55);
    }
    pane.dataset.marked = String(st.shapes.length);
    v.render();
  }

  /* ---------------------------------------------------------------- lower symmetry */
  const snapshot = () => ({ group: st.group, setting: st.setting, box: st.box, lat: { ...st.lat }, note: st.note,
    rows: st.rows.map((r) => ({ el: r.el, f: r.f.slice(), lock: null })) });
  /** Describe the crystal in a subgroup: `pick`: which row of that number (the .k of its key), `variant`: which of
   * its orientations. A row that changes the cell answers with the subgroup's cell (lattice_as) and the change. */
  async function lower(group, setting, pick = 1, variant = 1) {
    if (blocked()) return;
    effective();
    const as = { "crystal.as_group": group, "crystal.as_setting": setting };
    if (pick > 1) as["crystal.as_pick"] = pick;
    if (variant !== 1) as["crystal.as_variant"] = variant;
    try {
      const r = await ask(H, `builder/run/${kind.id}`, { params: { ...params(), ...as }, preview: true });
      if (closed) return;
      const i = r.info || {};
      st.undo.push(snapshot());
      st.group = group; st.setting = setting; st.box = null;
      if (Array.isArray(i.lattice_as)) LAT.forEach((k, j) => { st.lat[k] = i.lattice_as[j]; });
      st.note = i.cell_change ? { group, setting, kind: i.cell_change.kind, text: i.cell_change.text } : null;
      refs = []; place();
      st.rows = (i.sites_as || []).map((line) => { const t = line.split(/\s+/); return { el: t[0], f: t.slice(1, 4).map(frac), lock: null }; });
      st.sel = 0;
      q(".bc-subs").hidden = true;
      q(".bc-sub-btn").setAttribute("aria-expanded", "false");
      await load();
    } catch (e) { failed(e); }
  }
  const frac = (t) => (t.includes("/") ? Number(t.split("/")[0]) / Number(t.split("/")[1]) : Number(t));
  q(".bc-p1").addEventListener("click", () => lower(1, 1));
  q(".bc-undo").addEventListener("click", () => { const s = st.undo.pop(); if (!s) return; Object.assign(st, s); load(); });
  const subList = q(".bc-sub-list");
  q(".bc-sub-btn").addEventListener("click", async () => {
    const box = q(".bc-subs"), open = box.hidden;
    box.hidden = !open;
    q(".bc-sub-btn").setAttribute("aria-expanded", String(open));
    if (!open || !st.group) return;
    try {
      const rep = await report(st.group, st.setting, true);
      st.subs = rep.subgroups || [];
      q(".bc-sub-note").textContent = rep.subgroup_note || "";
      drawSubs();
    } catch (e) { setError(e.message); }
  });
  function drawSubs() {
    const f = plain(q(".bc-sub-filter").value);
    const n0 = Number(dlg.dataset.previewN) || 0;
    // a row that changes the cell: its tag beside the index and its second line (the atoms, the orientations, then
    // the cell, which an ellipsis may cut: the line is whole in its title), as Reduce Symmetry's rows
    const line = (x) => [n0 ? `${fmtN(n0)} → ${fmtN(Math.round(n0 * x.cell.atoms_ratio))} atoms` : "",
      x.variants > 1 ? `${x.variants} orientations` : "", x.cell.text].filter(Boolean).join(" · ");
    // the group itself (index 1) is no subgroup to describe the crystal in (U-061)
    subList.innerHTML = (st.subs || []).filter((x) => x.index !== 1 && (!f || String(x.group).startsWith(f) || plain(x.symbol).includes(f))).map((x) => {
      const same = x.cell === "same", s = same ? (x.settings.includes(st.setting) ? st.setting : x.settings[0]) : x.setting;
      return `<li role="option" tabindex="0" data-g="${x.group}" data-s="${s}" data-key="${H.esc(x.key)}" data-pick="${Number(String(x.key).split(".")[1]) || 1}">${
        same ? `<b>${x.group}</b> ${H.esc(x.symbol)}`
          : `<span class="bld-term"><span><b>${x.group}</b> ${H.esc(x.symbol)}</span><span class="sub br-cell" title="${H.esc(line(x))}">${H.esc(line(x))}</span></span>`}
        <span class="sub">index ${x.index}${same && x.settings.length === 1 && x.settings[0] === 2 ? " · setting 2" : ""}${
  same ? "" : ` · <span class="br-tag">${TAGS[x.cell.kind] || TAGS.cell}</span>`}</span></li>`;
    }).join("");
  }
  q(".bc-sub-filter").addEventListener("input", drawSubs);
  const pickSub = (li) => lower(Number(li.dataset.g), Number(li.dataset.s), Number(li.dataset.pick) || 1, num(q(".bc-variant").value) || 1);
  subList.addEventListener("click", (e) => { const li = e.target.closest("li[data-g]"); if (li) pickSub(li); });
  subList.addEventListener("keydown", (e) => { const li = e.target.closest("li[data-g]"); if (li && e.key === "Enter") { e.preventDefault(); pickSub(li); } });
  q(".bc-symprec").addEventListener("input", change);
  if (saved.symprec) q(".bc-symprec").value = saved.symprec;
  q(".bc-overlap").addEventListener("input", change);
  if (saved.overlap) q(".bc-overlap").value = saved.overlap;

  /* ---------------------------------------------------------------- the request, the pane, Create */
  function params() {
    const p = { "crystal.group": st.group, "crystal.setting": st.setting, "crystal.sites": sitesText() };
    for (const k of LAT) {
      const r = st.rules && st.rules[k], v = st.box ? valueOf(k) : r && r.rule === "free" ? num(st.lat[k]) : null;
      if (v !== null && v !== undefined && Number.isFinite(v)) p[k] = v;
    }
    const sp = num(q(".bc-symprec").value);
    if (sp !== null) p["crystal.symprec"] = sp;
    const ov = num(q(".bc-overlap").value);
    if (ov !== null) p["crystal.overlap"] = ov;
    return p;
  }
  function blocked() {
    if (!st.group) return HINT_GROUP;
    if (!st.rules) return "Loading the space group…";
    const miss = LAT.find((k) => st.rules[k] && st.rules[k].rule === "free" && num(st.lat[k]) === null);
    if (miss) return `Enter ${NAMES[miss]}`;
    if (!st.rows.length) return HINT_ATOMS;
    const i = st.rows.findIndex((r) => !r.el);
    return i >= 0 ? `Choose an element for atom ${i + 1}` : "";
  }
  const setError = (m) => { err.hidden = !m; err.textContent = m || ""; };
  /** Each refusal under its field (B9): a lattice value under it, the sites under the table, the merge distance in
   * Advanced (opened), the rest on top; while Create is grayed a reason is in view (F456-184). */
  function place() {
    body.querySelectorAll(".bld-field-refusal").forEach((x) => x.remove());
    const rest = [], said = new Set();
    for (const r of refs) {
      const k = r.axis || "";
      if (k && said.has(k)) continue;                // one line per field: its first refusal (U-061)
      const at = LAT.includes(k) ? latBox.querySelector(`[data-key="${k}"]`) : k === "crystal.sites" || k === "crystal.overlap" ? q('[data-sec="atoms"]')
        : k === "crystal.group" || k === "crystal.setting" ? q('[data-sec="symmetry"]') : k.startsWith("crystal.as_") ? q('[data-sec="lower"]')
        : k === "crystal.symprec" ? q(".bc-adv") : null;
      if (!at) { rest.push(r); continue; }
      said.add(k);
      if (at.tagName === "DETAILS") at.open = true;
      const p = document.createElement("p");
      p.className = "bld-field-refusal";
      p.setAttribute("role", "alert");
      const [label, unit] = FIELDS[k] || [k.replace(/^crystal\.as_/, "Subgroup "), ""];
      p.textContent = P.fieldSentence(k, label, unit, r.reason);
      at.appendChild(p);
    }
    top.innerHTML = rest.map((r) => `<li>${H.esc(r.reason)}</li>`).join("");
    top.hidden = top.parentElement.hidden = !rest.length;
    P.reasonInView(dlg, go);
  }
  function failed(e) {
    const rs = e && e.data && e.data.refusals;
    if (rs && rs.length) { refs = rs; setError(""); } else { refs = []; setError(e.message); }
    place();
  }
  live = P.mount(H, kind, dlg, {
    route: `builder/run/${kind.id}`, formula: () => "crystal",
    body: async () => ({ params: params(), preview: true }),
    key: () => JSON.stringify(params()),
    blocked,
    onAnswer(r) { refs = []; place(); setError(""); dlg.dataset.previewN = String(r.n || 0); st.info = r.info || null; st.cell = r.cell || null; drawAtoms(); groupLine(); if (!touched) nameEl.value = nameFor(r); gate(); },
    onError: failed,
    gate: (x) => { g = x; gate(); },
  });
  /** The readout's space-group line: the group the crystal is described in, with its number. */
  function groupLine() {
    const ro = live.el.querySelector(".bld-readout"), i = st.info;
    if (!ro || !i || !i.symbol) return;
    const p = document.createElement("p");
    p.className = "bc-sg-line";
    // after a subgroup that changed the cell: what the pick did, until the group or its setting is chosen anew
    const n = st.note && st.note.group === st.group && st.note.setting === st.setting ? st.note : null;
    p.textContent = `${i.as_symbol || i.symbol} (No. ${i.as_group || i.group})${n ? `, ${TAGS[n.kind] || TAGS.cell}: ${n.text}` : ""}`;
    ro.appendChild(p);
  }
  const nameFor = (r) => { const fo = P.formulaOfAnswer(kind, r, params()); return fo ? P.nameOf(kind, fo, params()) : ""; };
  // a new drawing of the pane clears its shapes: the marks again after it
  const drawPane = live.draw.bind(live);
  live.draw = async (r) => { await drawPane(r); st.shapes = []; marks(); };
  function gate() {
    if (busy || !live) return;
    const view = live.el.querySelector(".bp-view").dataset.state;
    if (!touched && (view === "stale" || view === "hint")) nameEl.value = "";
    const bad = (touched || nameEl.value !== "") && !P.nameOk(nameEl.value);
    nameEl.setAttribute("aria-invalid", String(bad));
    go.disabled = g.disabled || bad;
    goLabel.textContent = g.label;
    const why = blocked() || (g.disabled && refs[0] ? refs[0].reason : "") || (bad ? "Name: letters, digits, _, . and - only, starting with a letter or digit" : "");
    grayWhy(go, why);
    P.reasonInView(dlg, go);
  }
  nameEl.addEventListener("input", () => { touched = true; gate(); });
  function change() { if (live) live.change(); }
  function draw() {
    fillGroups();
    const two = !!(st.rep && (st.rep.settings || []).includes(2) && !st.box);
    q(".bc-setting-row").hidden = !two;
    setSel.value = String(st.setting);
    drawLattice();
    drawAtoms();
    drawPositions();
    q(".bc-undo").hidden = !st.undo.length;
    q(".bc-p1").disabled = q(".bc-sub-btn").disabled = !st.group || st.group === 1;
    const lower = !st.group ? `${HINT_GROUP} first.` : st.group === 1 ? "The crystal is in P1 already." : "";
    grayWhy(q(".bc-p1"), lower);
    grayWhy(q(".bc-sub-btn"), lower);
    if (!q(".bc-subs").hidden) { q(".bc-subs").hidden = true; q(".bc-sub-btn").setAttribute("aria-expanded", "false"); }
    marks();
    change();
  }
  async function create() {
    if (busy || closed || go.disabled || blocked()) return null;
    busy = true;
    go.disabled = true;
    let name = nameEl.value;
    try {
      const r = await ask(H, `builder/run/${kind.id}`, { params: params() });
      if (!name) name = P.nameOf(kind, ((r && (r.session || r.structure)) || {}).formula || "crystal", params());
      try {
        localStorage.setItem(KEY, JSON.stringify({ group: st.group, setting: st.setting, box: st.box, lat: st.lat, showAll: st.showAll,
          symprec: q(".bc-symprec").value, overlap: q(".bc-overlap").value, rows: st.rows.map((x) => ({ el: x.el, f: x.f })) }));
      } catch (e) { /* private window */ }
      if (closed) { H.toast(`${title} ready`, "success", { label: "Open", run: () => openResult(H, S, null, r, name) }); return null; }
      dlg.close();
      return await openResult(H, S, null, r, name);
    } catch (e) {
      if (closed) H.toast(`${title} failed: ${e.message}`, "error"); else failed(e);
      return null;
    } finally {
      busy = false;
      if (!closed) live.state();
    }
  }
  go.addEventListener("click", create);
  dlg.querySelector('[data-act="cancel"]').addEventListener("click", () => dlg.close());
  dlg.__builder = { kind: kind.id, create, preview: () => live.change(true), state: st };
  await load();
  (st.group ? (q(".bc-lat input:not([readonly])") || sg) : sg).focus();
  return dlg;
}

/** The part of the line p + λd inside the cell [0, 1]³ (fractional), or null. */
function segment(p, d) {
  let lo = -Infinity, hi = Infinity;
  for (let k = 0; k < 3; k++) {
    if (Math.abs(d[k]) < 1e-9) { if (p[k] < -1e-9 || p[k] > 1 + 1e-9) return null; continue; }
    const a = -p[k] / d[k], b = (1 - p[k]) / d[k];
    lo = Math.max(lo, Math.min(a, b));
    hi = Math.min(hi, Math.max(a, b));
  }
  if (!(hi - lo > 1e-6)) return null;
  return [lo, hi].map((t) => [0, 1, 2].map((k) => p[k] + t * d[k]));
}

/** The plane through p along d1, d2 cut by the cell [0, 1]³: its corners in order (fractional), or null. */
function polygon(p, dirs) {
  const [u, w] = dirs, n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], c0 = dot(n, p), pts = [];
  const corners = [0, 1].flatMap((i) => [0, 1].flatMap((j) => [0, 1].map((k) => [i, j, k])));
  for (const a of corners) for (const b of corners) {
    if (dot(a.map((x, k) => b[k] - x), [1, 1, 1]) !== 1 || a.some((x, k) => b[k] < x)) continue;     // the 12 edges, each once
    const da = dot(n, a) - c0, db = dot(n, b) - c0;
    if (da * db > 1e-12 || Math.abs(da - db) < 1e-12) continue;
    const t = da / (da - db), x = a.map((v, k) => v + t * (b[k] - v));
    if (!pts.some((y) => Math.hypot(y[0] - x[0], y[1] - x[1], y[2] - x[2]) < 1e-9)) pts.push(x);
  }
  if (pts.length < 3) return null;
  const m = [0, 1, 2].map((k) => pts.reduce((t, x) => t + x[k], 0) / pts.length);
  const ang = (x) => Math.atan2(dot(x.map((v, k) => v - m[k]), w), dot(x.map((v, k) => v - m[k]), u));
  return pts.sort((a, b) => ang(a) - ang(b));
}

/** A flat polygon as 3Dmol's custom shape (a fan of triangles, both faces). */
function mesh(pts, color, opacity) {
  const a = pts[0], b = pts[1], c = pts[2];
  const e1 = [b.x - a.x, b.y - a.y, b.z - a.z], e2 = [c.x - a.x, c.y - a.y, c.z - a.z];
  const nx = e1[1] * e2[2] - e1[2] * e2[1], ny = e1[2] * e2[0] - e1[0] * e2[2], nz = e1[0] * e2[1] - e1[1] * e2[0], l = Math.hypot(nx, ny, nz) || 1;
  const faces = [];
  for (let i = 1; i + 1 < pts.length; i++) faces.push(0, i, i + 1, 0, i + 1, i);
  return { vertexArr: pts, normalArr: pts.map(() => ({ x: nx / l, y: ny / l, z: nz / l })), faceArr: faces, color, opacity };
}
