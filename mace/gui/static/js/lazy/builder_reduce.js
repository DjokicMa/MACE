/* Build › Reduce Symmetry… (crystal.reduce's panel; BUILDER BK109): the generic dialog (builder_dialog.js) on the open
 * 3D structure, as Symmetrize… is, with:
 *  - the group spglib finds now and its site count;
 *  - Reduce to: the subgroups in the chosen cell (the group found, then by index, P1 last and preselected), a filter
 *    that takes a number or a symbol, and the muted line about the rows that change the cell. Such a row carries
 *    a tag beside its index (new cell, new origin or new axes) and a second line: "N → N′ atoms", how many
 *    orientations the subgroup has here, and the subgroup's cell in this one's vectors; the chosen row's cell is
 *    written out under the readout ("New cell: a′ = …; origin …");
 *  - Cell: This cell · Primitive · Conventional; Repeat: n1 × n2 × n3 (Matrix shows the kind's own 3 × 3 field for
 *    any other repeat), which repeats the chosen cell so that subgroups with a larger cell are listed; Show: All ·
 *    In this cell (the kind's own fields; a change refreshes the list);
 *  - Orientation, for a chosen row that has more than one ("1 of 3": the kind's reduce.variant; the other
 *    orientations move the structure as a row that changes the cell does);
 *  - the readout "K sites → k sites, n atoms" ("N → N′ atoms" where the cell changes) and the line about what the
 *    chosen group is used for;
 *  - Result: This structure (the default, one undo step "Reduce symmetry to <symbol>": the editor's declare_group,
 *    with the repeat and the matrix and shift of the kind's own answer, after which the Inspector shows the
 *    declared group and no "Lower than" warning) or New tab (<name>_reduce, already repeated and in the subgroup's
 *    cell, whose first step declares the same group). */
import { loadCss } from "./lazy_util.js";
import { open as openDialog } from "./builder_dialog.js";
import { fmtN, stemOf } from "./builder_util.js";
import { moreHtml } from "../setup/section_tier.js";

// mace.builder.crystal SUBGROUP_NOTE (the kind's answer carries it; this is the text before the first answer)
const NOTE = "Rows marked new cell, new origin or new axes move the structure into the subgroup's standard cell. Subgroups with a larger cell appear after a repeat.";
const USE = "Saves as a symmetrized CIF and calculation setups of this structure use the chosen group";
const plain = (s) => String(s || "").replace(/[₀-₉]/g, (d) => "0123456789"["₀₁₂₃₄₅₆₇₈₉".indexOf(d)]).replace(/[_\s]/g, "").toLowerCase();
const sites = (n) => `${fmtN(n)} site${n === 1 ? "" : "s"}`;
const fire = (el, ...types) => types.forEach((t) => el.dispatchEvent(new Event(t, { bubbles: true })));

/** Open Reduce Symmetry (a manifest entry). */
export async function open(H, kind) {
  await loadCss(import.meta.url, "../../css/builder_crystal.css");
  // a repeat and an orientation belong to one structure and one row: the dialog does not start from the last ones
  try {
    const K = `mace.gui.builder.${kind.id}.v1`, v = JSON.parse(localStorage.getItem(K) || "{}") || {};
    if ("reduce.repeat" in v || "reduce.variant" in v) {
      delete v["reduce.repeat"];
      delete v["reduce.variant"];
      localStorage.setItem(K, JSON.stringify(v));
    }
  } catch (e) { /* private window */ }
  const st = { r: null, rows: [], filter: "", matrix: false, focus: null };
  const fieldRow = (fr, key) => fr.params.querySelector(`.sf-field[data-key="${key}"]`);
  const groupRow = (fr) => fieldRow(fr, "reduce.group");
  const select = (fr) => { const r = groupRow(fr); return r && r.querySelector("select"); };
  /** The kind's own Repeat field: its nine cells, and its value as rows of integers (null: not set, or the
   * identity, which repeats nothing). */
  const repeatParts = (fr) => { const r = fieldRow(fr, "reduce.repeat"); return r ? [...r.querySelectorAll(".sf-grid [data-part]")] : []; };
  const repeatOf = (fr) => {
    const v = repeatParts(fr).map((p) => p.value.trim());
    if (v.length !== 9 || v.some((x) => x === "" || !Number.isInteger(Number(x)))) return null;
    const m = [0, 1, 2].map((i) => v.slice(3 * i, 3 * i + 3).map(Number));
    return m.every((row, i) => row.every((x, j) => x === (i === j ? 1 : 0))) ? null : m;
  };
  /** The kind's own Orientation field (reduce.variant; not shown: the panel's control is its face). */
  const variantInput = (fr) => { const r = fieldRow(fr, "reduce.variant"); return r && r.querySelector("[data-part]"); };
  const variantOf = (fr) => { const i = variantInput(fr), v = i ? Number(i.value) : 1; return Number.isInteger(v) && v >= 1 ? v : 1; };
  const setVariant = (fr, k) => { const i = variantInput(fr); if (i) { i.value = k === 1 ? "" : String(k); fire(i, "input", "change"); } };
  /** The list's rows from the kind's own control (a select, or segments when the cell has 2-4 groups):
   * {i: its option or segment, key: the row's key, n, symbol, index, s2: setting 2 only, tag: "new cell" … for a row
   * that changes the cell, on, off}; the label is mace.builder.crystal's _reduce_label. */
  function rowsOf(fr) {
    const row = groupRow(fr), sel = row && row.querySelector("select");
    const items = !row ? [] : sel ? [...sel.options].filter((o) => o.value !== "").map((o) => [o.value, o.textContent, o.selected, o.disabled])
      : [...row.querySelectorAll("[data-seg-i]")].map((b) => [b.dataset.segI, b.textContent, b.getAttribute("aria-checked") === "true",
        b.getAttribute("aria-disabled") === "true"]);
    // the answer's rows are the list's, in its order: a row's key and its orientations, and for one that changes the
    // cell its cell text and its atoms (an answer for another list, while a new one is on its way, is not used)
    const more = (st.r && st.r.info && st.r.info.rows) || [], fits = more.length === items.length;
    return items.map(([i, text, on, off], at) => {
      const m = /^(\d+) · (.+?) \(index (\d+)\)( \(setting 2\))?(?:, (new cell|new origin|new axes)(?:, [\d,]+ atoms)?)?$/.exec(String(text).trim());
      if (!m) return { i, key: "", n: 0, symbol: String(text).trim(), index: 0, s2: false, tag: "", on, off: true };
      const x = fits && more[at] && String(more[at].key).split(".")[0] === m[1] ? more[at] : null;
      return { i, key: x ? x.key : m[1], n: Number(m[1]), symbol: m[2], index: Number(m[3]), s2: !!m[4], tag: m[5] || "", on, off,
        text: (x && x.text) || "", atoms: x && x.atoms != null ? x.atoms : null, variants: (x && x.variants) || 1 };
    });
  }
  const chosen = () => st.rows.find((x) => x.on) || st.rows[st.rows.length - 1] || null;
  /** The panel's own params: the name of a new tab and the in-place step. The step takes the repeat and, for a row
   * that changes the cell or another orientation, the setting, matrix and shift of the kind's own answer for these
   * values; until that answer is in there is no step. */
  const own = (api) => {
    const c = chosen(), v = st.fr ? cellOf(st.fr) : "keep";
    const name = `${stemOf(api.d.title)}_reduce`;
    if (!c || !c.n) return { name, inPlace: undefined };
    const info = (st.r && st.r.info) || {}, rep = st.fr ? repeatOf(st.fr) : null, variant = st.fr ? variantOf(st.fr) : 1;
    const fresh = info.key === c.key && JSON.stringify(info.repeat || null) === JSON.stringify(rep) && (info.variant || 1) === variant;
    const ch = fresh ? info.cell_change : null;
    if ((c.tag && !ch) || ((rep || variant > 1) && !fresh)) return { name, inPlace: undefined };
    const args = { number: c.n, setting: ch ? info.setting : c.s2 ? 2 : 1, cell: v };
    if (rep) args.repeat = rep;
    if (ch) Object.assign(args, { matrix: ch.matrix, shift: ch.shift });
    return { name, inPlace: { op: "declare_group", args, label: `Reduce symmetry to ${c.symbol}` } };
  };
  const opts = {
    results: ["inplace", "new"],
    defaultResult: "inplace",
    drawPreview(p, r) {
      st.r = r;
      paint();
      // the frame made its params before this answer was known: they are made again now, so This structure is
      // offered for a row that changes the cell as soon as its matrix is known
      if (st.fr && !st.fr.closed) st.fr.updateResult(st.fr.current());
      return p;
    },
    params: own,
  };
  const fr = await openDialog(H, kind, opts);
  if (!fr || !fr.dlg) return fr;
  st.fr = fr;
  fr.dlg.dataset.panel = "builder_reduce";
  fr.dlg.classList.add("br-dialog");
  // above the kind's form: the group found and the list; below it: the orientation, the readout and what the group
  // is used for
  fr.params.insertAdjacentHTML("afterbegin", `<div class="br-head"><p class="br-found" aria-live="polite"></p>
      <div class="bld-row br-to"><span>Reduce to</span><div class="br-pick"><input type="search" class="br-filter" placeholder="Number or symbol"
        aria-label="Filter the subgroups" spellcheck="false"><ul class="bld-list br-list" role="listbox" aria-label="Reduce to"></ul>
        <p class="bld-field-refusal br-ref" role="alert" hidden></p><p class="bld-note br-note">${H.esc(NOTE)}</p></div></div></div>`);
  fr.params.insertAdjacentHTML("beforeend", `<label class="bld-row br-orient" hidden><span>Orientation</span><select aria-label="Orientation"
      title="The same subgroup in the structure's equivalent orientations"></select></label>
    <p class="br-sites" aria-live="polite"></p><p class="bld-note br-change" aria-live="polite"></p><p class="bld-note br-use"></p>`);
  fr.params.querySelector(".br-use").textContent = USE;
  const list = fr.params.querySelector(".br-list"), filt = fr.params.querySelector(".br-filter");
  const orient = fr.params.querySelector(".br-orient"), osel = orient.querySelector("select");
  filt.addEventListener("input", () => { st.filter = plain(filt.value); paint(); });
  osel.addEventListener("change", () => setVariant(fr, Number(osel.value) || 1));
  const pick = (li) => {
    const row = st.rows.find((x) => x.i === li.dataset.i);
    if (!row || row.off) return;
    // another row starts in its first orientation
    if (!row.on && variantOf(fr) !== 1) setVariant(fr, 1);
    // the setting the row needs (Advanced), then the group: the form's own controls, so the preview follows
    // (a row that changes the cell starts in setting 1; Setting 2 under Advanced then gives its other setting)
    const seg = fr.params.querySelector(`.sf-field[data-key="reduce.setting"] [data-seg-i="${row.s2 ? 1 : 0}"]`);
    if (seg && seg.getAttribute("aria-checked") !== "true") seg.click();
    const now = select(fr), r = groupRow(fr);
    if (now) {
      now.value = row.i;
      now.dispatchEvent(new Event("change", { bubbles: true }));
    } else {
      const b = r && r.querySelector(`[data-seg-i="${row.i}"]`);
      if (b && b.getAttribute("aria-checked") !== "true") b.click();
    }
    paint();
  };
  list.addEventListener("click", (e) => { const li = e.target.closest("li[data-i]"); if (li) pick(li); });
  list.addEventListener("keydown", (e) => { const li = e.target.closest("li[data-i]"); if (li && e.key === "Enter") { e.preventDefault(); pick(li); } });
  // the form draws again when the cell or the repeat changes (the list depends on them): the list follows
  new MutationObserver(() => paint()).observe(fr.params.querySelector(".bld-form"), { childList: true, subtree: true });
  // after This structure: the declared group is the document's, so no "Lower than" against the group it had; P1
  // declared is P1 editing, the document's mode (the server has turned symmetry-aware editing off)
  const after = (ed, number) => {
    ed.referenceGroup = null;
    if (number === 1) return H.editor().E.api.setMode(ed, "p1");
    return null;
  };
  fr.spec.afterInPlace = (ed) => { const c = chosen(); return after(ed, c ? c.n : 0); };
  // New tab: the new document's first step declares the same group (its cell is already the chosen one, repeated, or
  // the subgroup's own for a row that changes it)
  const create = fr.create.bind(fr);
  fr.create = async (p) => {
    const nd = await create(p), ip = p && p.inPlace;
    if (nd && ip && ip.args) {
      const { E } = H.editor(), e = E.edOf(nd);
      try {
        if (e) {
          // (the identity for a row that changed the cell: the op then knows the cell is a subgroup's, where the
          // group spglib's operations show is not the structure's own, and keeps the declaration)
          const { number, setting, matrix } = ip.args;
          const args = { number, setting, cell: "keep" };
          if (matrix) Object.assign(args, { matrix: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], shift: [0, 0, 0] });
          await E.api.edit(e, "declare_group", args, { label: ip.label, wait: true });
          await after(e, ip.args.number);
        }
      } catch (err) { H.toast(`Reduce Symmetry: ${err.message}`, "error"); }
    }
    return nd;
  };
  // pick: by group number (the first row of that number), or by a row's key ("166.2")
  fr.dlg.__reduce = { state: st, pick: (n) => {
    const li = list.querySelector(String(n).includes(".") ? `li[data-key="${n}"]` : `li[data-n="${n}"]`);
    if (li) pick(li);
    return !!li;
  } };
  paint();
  return fr;

  function cellOf(f) {
    const seg = f.params.querySelector('.sf-field[data-key="reduce.cell"] [aria-checked="true"]');
    return ["keep", "primitive", "conventional"][seg ? Number(seg.dataset.segI) : 0] || "keep";
  }

  /** Repeat: three multiples beside the kind's own 3 × 3 field, which stays the value: typing a multiple writes the
   * diagonal matrix into it (an empty one is 1; all empty is no repeat), Matrix shows the field itself for any
   * other repeat. Made again after each draw of the form. */
  function repeatRow(f) {
    const row = fieldRow(f, "reduce.repeat"), ctl = row && row.querySelector(".sf-ctl"), parts = repeatParts(f);
    if (!ctl || parts.length !== 9) return;
    const vals = parts.map((p) => p.value.trim());
    if (vals.some((v, i) => i % 4 && v !== "" && Number(v) !== 0)) st.matrix = true;      // no plain repeat: shown as it is
    row.classList.toggle("br-matrix", st.matrix);
    if (row.querySelector(".br-rep")) return;
    ctl.insertAdjacentHTML("afterbegin", `<span class="bld-inline br-rep">${[0, 1, 2].map((i) => `<input type="number" min="1" max="30" step="1" data-n="${i}"
      placeholder="1" aria-label="Repeat along ${"abc"[i]}" value="${H.esc(vals[4 * i])}">`).join('<span aria-hidden="true">×</span>')}</span>`);
    ctl.querySelector(".sf-grid").insertAdjacentHTML("afterend", `<button type="button" class="tb-btn-text br-rep-mode" title="${st.matrix ? "Three multiples, one per cell vector"
      : "A 3 × 3 integer matrix: the new cell vectors as its rows times the cell"}">${st.matrix ? "Diagonal" : "Matrix"}</button>`);
    const ins = [...ctl.querySelectorAll(".br-rep input")];
    const write = (commit) => {
      const n = ins.map((x) => x.value.trim()), any = n.some(Boolean);
      parts.forEach((p, i) => { p.value = !any ? "" : i % 4 ? "0" : n[i / 4] || "1"; });
      fire(parts[0], ...(commit ? ["input", "change"] : ["input"]));
    };
    ins.forEach((x, i) => {
      x.addEventListener("input", (e) => { e.stopPropagation(); write(false); });
      x.addEventListener("change", (e) => { e.stopPropagation(); write(true); });
      x.addEventListener("focus", () => { st.focus = i; });
      x.addEventListener("blur", () => { if (x.isConnected && st.focus === i) st.focus = null; });
    });
    // the form was drawn again while a multiple had the focus (the list followed the repeat): the focus stays
    if (st.focus !== null && !st.matrix && ins[st.focus]) ins[st.focus].focus({ preventScroll: true });
    ctl.querySelector(".br-rep-mode").addEventListener("click", () => {
      st.matrix = !st.matrix;
      st.focus = null;
      if (!st.matrix && parts.some((p, i) => i % 4 && p.value.trim() !== "" && Number(p.value) !== 0)) {
        // back to three multiples: the matrix keeps its diagonal
        parts.forEach((p, i) => { p.value = i % 4 ? "0" : p.value.trim() || "1"; });
        fire(parts[0], "input", "change");
      }
      row.querySelectorAll(".br-rep, .br-rep-mode").forEach((x) => x.remove());
      repeatRow(f);
    });
  }

  /** The kind's Orientation field is not shown in the form (the panel's control is its face), so the section's
   * "N more in Advanced" leaves it out. */
  function advancedCount(f) {
    const vr = fieldRow(f, "reduce.variant"), sec = vr && vr.closest(".sf-sec[data-su-tier]");
    const more = sec && sec.querySelector(":scope > .tier-more");
    if (!more || more.dataset.br || vr.classList.contains("changed") || vr.hidden) return;
    const n = Number(more.dataset.n) - 1;
    if (n > 0) {
      more.insertAdjacentHTML("afterend", moreHtml(n));
      more.nextElementSibling.dataset.br = "1";
    }
    more.remove();
  }

  function paint() {
    if (!st.fr || st.fr.closed) return;
    const f = st.fr, row = groupRow(f);
    repeatRow(f);
    advancedCount(f);
    st.rows = rowsOf(f);
    const ed = H.editor().ed, y = (ed && ed.structure && ed.structure.symmetry) || {};
    const info = (st.r && st.r.info) || {}, found = info.found;
    const head = f.params.querySelector(".br-found");
    if (found) head.innerHTML = `Found now: <b>${H.esc(found.symbol)}</b> (No. ${found.group}) · ${sites(found.sites)}`;
    else if (y.available) head.innerHTML = `Found now: <b>${H.esc(y.international)}</b> (No. ${y.number}) · ${sites(new Set(y.equivalent_atoms).size)}`;
    const keep = list.scrollTop;
    const n0 = found && st.r && info.cell_change ? info.cell_change.atoms[0] : st.r && st.r.n;
    // a row that changes the cell: its second line (the atoms, the orientations, then the cell, which an ellipsis
    // may cut: the line is whole in its title, and the chosen row's cell is written out under the readout) and its tag
    const line = (x) => [x.atoms != null && n0 ? `${fmtN(n0)} → ${fmtN(x.atoms)} atoms` : "",
      x.variants > 1 ? `${x.variants} orientations` : "", x.text].filter(Boolean).join(" · ");
    list.innerHTML = st.rows.filter((x) => !st.filter || String(x.n).startsWith(st.filter) || plain(x.symbol).includes(st.filter)).map((x) =>
      `<li role="option" tabindex="0" data-i="${H.esc(x.i)}" data-n="${x.n}" data-key="${H.esc(x.key)}" aria-selected="${x.on}"${x.off ? ' aria-disabled="true"' : ""}>
        ${x.tag ? `<span class="bld-term"><span><b>${x.n}</b> ${H.esc(x.symbol)}</span><span class="sub br-cell" title="${H.esc(line(x))}">${H.esc(line(x))}</span></span>`
    : `<b>${x.n}</b> ${H.esc(x.symbol)}`}<span class="sub">${x.index === 1 ? "found" : `index ${x.index}`}${x.s2 ? " · setting 2" : ""}${
  x.tag ? ` · <span class="br-tag">${x.tag}</span>` : ""}</span></li>`).join("")
      || '<li class="bld-empty" role="option" aria-disabled="true">No subgroup matches</li>';
    list.scrollTop = keep;
    f.params.querySelector(".br-note").textContent = info.subgroup_note || NOTE;
    // the group and the orientation are this panel's controls: their refusals (a group the new cell does not have,
    // R-cry-6; an orientation the row does not have) show under the list
    const vrow = fieldRow(f, "reduce.variant");
    const why = (row && row.querySelector(".bld-field-refusal")) || (vrow && vrow.querySelector(".bld-field-refusal"));
    const ref = f.params.querySelector(".br-ref");
    ref.textContent = why ? why.textContent : "";
    ref.hidden = !why;
    // Orientation: for a chosen row with more than one (the answer's count for this row, else the list's)
    const c = chosen(), k = c ? (info.key === c.key && info.variants) || c.variants || 1 : 1, v = variantOf(f);
    orient.hidden = !(c && k > 1);
    if (!orient.hidden) {
      if (osel.options.length !== k) osel.innerHTML = Array.from({ length: k }, (_, i) => `<option value="${i + 1}">${i + 1} of ${k}</option>`).join("");
      osel.value = String(Math.min(v, k));
    }
    // an orientation the chosen row does not have (the list changed under it): the first one again
    if (c && v > k) setVariant(f, 1);
    const out = f.params.querySelector(".br-sites"), r = st.r;
    const ch = info.cell_change;
    out.textContent = !(r && found && Array.isArray(info.sites)) ? ""
      : `${sites(found.sites)} → ${sites(info.sites.length)}, ${ch ? `${fmtN(ch.atoms[0])} → ${fmtN(ch.atoms[1])}` : fmtN(r.n || 0)} atoms`;
    f.params.querySelector(".br-change").textContent = r && ch ? `${{ cell: "New cell", origin: "New origin", axes: "New axes" }[ch.kind] || "New cell"}: ${ch.text}` : "";
  }
}
