/* Set Composition…'s panel (nano.compose; BUILDER BK109, the kind's declared panel): the generic dialog
 * (builder_dialog.js) on the open particle, wire or tube, with
 *  - Composition: the mode and its fields; the fractions of Random alloy and Janus as one row per element (the
 *    element chip that opens the periodic table, a percent box) with "Add Element", written into the field as
 *    Au=0.5, Pd=0.5;
 *  - Shells: the structure's shells from the center outward (shell, layer, atoms, distance, coordination and an
 *    element chip per shell), a thin rule between layers; hovering a row halos its atoms in the viewport, and
 *    changing a chip switches the mode to By shell with the shells' current elements and the new one written;
 *  - Picked atoms: the selection chip of the form (B12), which follows the viewport selection;
 *  - the preview as ghosts on the document; the readout (the summary's clauses) gives each element's count and
 *    achieved fraction;
 *  - Result: This structure (the default, one undo step named after the dialog) or New tab, remembered. */
import { open as openDialog, dialogTitle } from "./builder_dialog.js";
import { fmtN } from "./builder_util.js";
import { loadCss } from "./lazy_util.js";

const css = loadCss(import.meta.url, "../../css/builder_compose.css");
const elColor = (s) => (window.MACE && typeof window.MACE.elementColor === "function" ? window.MACE.elementColor(s) || "" : "");
const idOf = (key) => "sf-" + key.replace(/[^A-Za-z0-9_-]/g, "_");

/** "Au=0.5, Pd=0.5" → [["Au", 50], ["Pd", 50]] (percent); a token it cannot read is left out. */
export function parseRatio(text) {
  const out = [];
  for (const t of String(text || "").split(/[\s,;]+/).filter(Boolean)) {
    const [el, v] = t.split("=");
    const x = Number(v);
    if (el && v !== undefined && Number.isFinite(x)) out.push([el, Math.round(x * 1e6) / 1e4]);
  }
  return out;
}

/** [["Au", 50], ["Pd", 50]] → "Au=0.5, Pd=0.5" (the rows with a number only); "" for none. */
export function ratioText(rows) {
  return rows.filter(([el, p]) => el && Number.isFinite(p) && p !== null)
    .map(([el, p]) => `${el}=${Math.round(p * 1e4) / 1e6}`).join(", ");
}

/** The By shell entries ("2: Pt; 5: Pd") for the shells' current single elements (those that differ from the structure's) and the
 * chips changed here (`over`: shell number → element). */
export function assignText(shells, over) {
  const lines = [];
  for (const s of shells) {
    const now = over[s.number] || (s.now && !/\s/.test(s.now) ? s.now : "");
    if (now && (over[s.number] || now !== s.element)) lines.push(`${s.number}: ${now}`);
  }
  return lines.join("; ");
}

const chip = (el, attrs, empty = "Pick…") => `<button type="button" class="sf-chip sf-el${el ? "" : " sf-empty"}" ${attrs}>`
  + (el ? `<span class="sf-el-dot" style="background:${elColor(el)}" aria-hidden="true"></span>${el}` : empty)
  + ' <span aria-hidden="true">▾</span></button>';

/** Open nano.compose (a manifest entry) in this panel. */
export async function open(H, kind) {
  await css;
  const S = H.shell(), title = dialogTitle(kind);
  const st = { info: null, result: null, hover: null, over: {}, fr: null, rows: null };
  const opts = {
    results: ["new", "inplace"],
    // This structure is the default for an edit of the open structure, as Symmetrize and the fragment kinds
    defaultResult: "inplace",
    drawPreview(p, r, api, core) {
      st.result = r && r.preview ? core.decodePacked(r.preview) : null;
      st.info = (r && r.info) || st.info;
      if (st.hover) p.halo = st.hover;
      if (st.fr) shells();
      const fr = api.frame;
      if (fr && !fr.closed && !fr.busy) setTimeout(() => { if (!fr.closed && !fr.busy) { fr.updateResult(fr.current()); fr.updateGo(); } }, 0);
      return p;
    },
    params(api, live) {
      const fresh = !!live && live.el.querySelector(".bp-view").dataset.state === "fresh";
      const s = fresh ? st.result : null, host = api.ed && api.ed.structure, fr = api.frame;
      const op = { op: "set_atoms", args: null, label: title };
      // This structure takes the preview's elements on the document's own positions: it waits for a fresh preview
      if (!host || !s || s.numbers.length !== host.numbers.length) {
        return (fr.effective || fr.result) === "inplace" ? { inPlace: op, blocked: true } : { inPlace: op };
      }
      const cart = host.cart || [];
      return { n: s.numbers.length, inPlace: { ...op, args: { numbers: s.numbers, positions: cart, kept: cart.map((_, i) => i) } } };
    },
  };
  const fr = await openDialog(H, kind, opts);
  if (!fr || !fr.dlg) return fr;
  st.fr = fr;
  fr.dlg.dataset.panel = "builder_compose";
  const box = fr.params, form = box.querySelector(".bld-form");
  const row = (key) => box.querySelector(`.sf-field[data-key="${CSS.escape(key)}"]`);
  const input = (key) => box.querySelector(`#${idOf(key)}`);
  const set = (key, value) => {
    const i = input(key);
    if (!i) return;
    i.value = value;
    i.dispatchEvent(new Event("input", { bubbles: true }));
    i.dispatchEvent(new Event("change", { bubbles: true }));
  };
  const modeField = ((kind.form && kind.form.fields) || []).find((f) => f.key === "compose.mode");
  const setMode = (mode) => {
    const i = input("compose.mode");
    if (!i) return;
    const vals = ((modeField && modeField.choices) || []).map((c) => c.value);
    const opt = [...(i.options || [])].find((o) => o.value === mode) || (i.options || [])[vals.indexOf(mode)];
    if (opt && i.value !== opt.value) set("compose.mode", opt.value);
  };

  /* ---- the fractions: one row per element */
  const host = (H.editor().ed || {}).structure || {};
  const own = [...new Set(host.symbols || [])];
  function ratioRows() {
    const r = row("compose.ratio"), i = input("compose.ratio");
    if (!r || !i || r.querySelector(".bco-ratio")) return;
    i.classList.add("bco-hidden");
    // a value written into the field from elsewhere (the last values, a recipe) redraws the rows from it
    i.addEventListener("input", () => {
      if (st.own) return;
      st.rows = parseRatio(i.value);
      const w = r.querySelector(".bco-ratio");
      if (w) drawRatio(w);
    });
    if (!st.rows) {
      const given = parseRatio(i.value);
      st.rows = given.length ? given : own.map((el) => [el, null]);
    }
    const wrap = document.createElement("div");
    wrap.className = "bco-ratio";
    i.insertAdjacentElement("afterend", wrap);
    drawRatio(wrap);
  }
  function drawRatio(wrap) {
    const sum = st.rows.reduce((a, [, p]) => a + (Number.isFinite(p) && p !== null ? p : 0), 0);
    wrap.innerHTML = st.rows.map(([el, p], k) => `<div class="bco-rrow" data-k="${k}">${chip(el, `data-bco-el="${k}" aria-label="Element ${k + 1}: ${el || "not set"}, change"`)}`
      + `<input type="number" class="bco-pct" min="0" max="100" step="any" inputmode="decimal" value="${p === null || p === undefined ? "" : p}"`
      + ` aria-label="${el || "Element"} percent"><span class="bco-unit">%</span>`
      + `<button type="button" class="tb-btn-text bco-del" data-bco-del="${k}" aria-label="Remove ${el || "this element"}">×</button></div>`).join("")
      + `<div class="bco-rfoot"><button type="button" class="tb-btn-text sf-chip-add" data-bco-add>Add Element</button>`
      + `<span class="bco-sum${Math.abs(sum - 100) > 0.1 ? " bco-off" : ""}">Sum ${(Math.round(sum * 10) / 10).toFixed(1)} %</span></div>`;
    const write = () => { st.own = true; set("compose.ratio", ratioText(st.rows)); st.own = false; drawRatio(wrap); };
    wrap.querySelectorAll("[data-bco-el]").forEach((b) => b.addEventListener("click", () => S.pickElement(b, (el) => {
      st.rows[+b.dataset.bcoEl][0] = el; write();
    }, { recent: true })));
    wrap.querySelectorAll(".bco-pct").forEach((x) => x.addEventListener("change", () => {
      const k = +x.closest(".bco-rrow").dataset.k, v = x.value === "" ? null : Number(x.value);
      st.rows[k][1] = Number.isFinite(v) ? v : null; write();
    }));
    wrap.querySelectorAll("[data-bco-del]").forEach((b) => b.addEventListener("click", () => { st.rows.splice(+b.dataset.bcoDel, 1); write(); }));
    wrap.querySelector("[data-bco-add]").addEventListener("click", (e) => S.pickElement(e.currentTarget, (el) => {
      st.rows.push([el, null]); write();
      const last = wrap.querySelector(".bco-rrow:last-of-type .bco-pct");
      if (last) last.focus();
    }, { recent: true }));
  }
  // a new drawing of the form (a segment, a refreshed form) draws the rows again
  new MutationObserver(() => ratioRows()).observe(form, { childList: true, subtree: true });
  ratioRows();

  /* ---- the Shells table */
  const sec = document.createElement("section");
  sec.className = "sf-sec bco-shells";
  sec.innerHTML = '<div class="sf-sec-h"><h4>Shells</h4></div><div class="bco-table"><p class="bld-hint">The shells appear with the preview</p></div>';
  form.insertAdjacentElement("afterend", sec);
  const table = sec.querySelector(".bco-table");
  let drawn = "";
  function shells() {
    const list = (st.info && st.info.shells) || [];
    const key = JSON.stringify(list.map((s) => [s.number, s.layer, s.atoms, s.now, st.over[s.number] || ""]));
    if (key === drawn) return;
    drawn = key;
    if (!list.length) { table.innerHTML = '<p class="bld-hint">The shells appear with the preview</p>'; return; }
    const layers = new Set(list.map((s) => s.layer)).size;
    table.dataset.shells = String(list.length);
    table.dataset.layers = String(layers);
    const rows = list.map((s, k) => {
      const now = st.over[s.number] || s.now || s.element, one = !/\s/.test(now);
      const rule = k && list[k - 1].layer !== s.layer ? " bco-rule" : "";
      return `<tr class="bco-row${rule}" data-shell="${s.number}"><td>${s.number}</td><td>${s.layer}</td><td>${fmtN(s.atoms)}</td>`
        + `<td>${s.distance.toFixed(2)}</td><td>${s.coordination}</td>`
        + `<td>${chip(one ? now : "", `data-bco-shell="${s.number}" aria-label="Shell ${s.number}: ${now}, change" title="${one ? now : now.split(/\s+/).join(", ")}"`, "Mixed")}</td></tr>`;
    }).join("");
    table.innerHTML = `<table class="bco-list"><caption>${fmtN(list.length)} shells in ${fmtN(layers)} layers, from the center outward</caption>`
      + "<thead><tr><th scope=\"col\">Shell</th><th scope=\"col\">Layer</th><th scope=\"col\">Atoms</th><th scope=\"col\">Distance (Å)</th>"
      + `<th scope="col">Neighbors</th><th scope="col">Element</th></tr></thead><tbody>${rows}</tbody></table>`;
    table.querySelectorAll(".bco-row").forEach((tr) => {
      const s = list.find((x) => x.number === +tr.dataset.shell);
      tr.addEventListener("mouseenter", () => halo(s.indices));
      tr.addEventListener("mouseleave", () => halo(null));
    });
    table.querySelectorAll("[data-bco-shell]").forEach((b) => b.addEventListener("click", () => S.pickElement(b, (el) => {
      st.over[+b.dataset.bcoShell] = el;
      setMode("shells");
      setTimeout(() => set("compose.assign", assignText(list, st.over)), 0);
    }, { recent: true })));
  }
  function halo(indices) {
    st.hover = indices && indices.length ? indices : null;
    table.dataset.hover = st.hover ? String(st.hover.length) : "";
    if (fr.lastPreview && !fr.closed) fr.drawPreview(fr.lastPreview);
  }
  // a chip changed in By shell is kept; another mode starts the chips from the preview again
  box.addEventListener("change", (e) => {
    if (e.target && e.target.id === idOf("compose.mode") && !/shells/.test(selectedMode())) st.over = {};
    setTimeout(dropHidden, 0);
  });
  // a value left in a field another mode hides (or the selection chip filled while hidden) is reset: the build
  // refuses a value of a field that does not apply
  function dropHidden() {
    for (let k = 0; k < 20; k++) {
      const b = box.querySelector(".sf-field[hidden] [data-sf-reset]");
      if (!b) return;
      b.click();
    }
  }
  const onSel = () => setTimeout(dropHidden, 0);
  document.addEventListener("mace-selection", onSel);
  fr.dlg.addEventListener("close", () => document.removeEventListener("mace-selection", onSel), { once: true });
  const selectedMode = () => {
    const i = input("compose.mode"), vals = ((modeField && modeField.choices) || []).map((c) => c.value);
    if (!i) return "";
    return vals.includes(i.value) ? i.value : vals[+i.value] || "";
  };

  return fr;
}
