/* The Inspector's "Range & boundary" and "Rendering" groups (polish A5, A6):
 * the drawn document's own values (viewport/display_state.js), with the
 * Settings › Viewport defaults behind them. A value that differs from the
 * default shows a dot after its label (click: back to the default); each
 * group has Reset and Save as Default. Changes are live: inputs settle for
 * 120 ms, the view redraws at most once per frame.
 *
 * Rendering holds two dropdowns (1.1.7, viewport/presets.js): Style (how
 * atoms are drawn and colored) and Lighting. Each applies only its own keys,
 * so they combine freely; each has a Custom, the user's own look, saved
 * (Settings styleCustom / renderCustom) whenever one of its values is edited.
 * Style heads the group "Atoms" (U-215): Style, Atom style, Atom colors, Element colors and Atom size, the two
 * lists of all documents moved in from Display.
 *
 * 1.1.6: Range starts with the N × M × L cells picker (js/cells_picker.js; it
 * replaced the 2×2×2 and 3×3×3 buttons); the fractional from/to rows, Cell +
 * 10%, bonded atoms outside and the finer lighting are tagged
 * data-tier="advanced" (the Inspector's Advanced tab, js/inspector_tiers.js).
 * The optimization view repeats whole cells only: its Range is the picker. */
import * as DS from "./display_state.js";
import { LIGHTING, STYLES, options as presetOptions, byId } from "./presets.js";
import * as settings from "../settings.js";
import * as G from "../geom/core.js";
import { autoOutline } from "./rendering.js";
import { cellsPicker } from "../cells_picker.js";
import * as SA from "./spin_arrows.js";

const NUM = (x) => String(+Number(x).toFixed(3));
const LARGE = 20000, REFUSE = 200000;
// an atom list's slot in the Atoms group (createDisplayPanel): taken off the page, it parks its list at once
let parkList = null;
if (!customElements.get("mace-atom-list")) {
  customElements.define("mace-atom-list", class extends HTMLElement {
    connectedCallback() { this.style.display = "contents"; }        // the list lays out as the row's own field
    disconnectedCallback() { const x = this.firstElementChild; if (x && parkList) parkList(x); }
  });
}

export function createDisplayPanel(deps) {
  const { esc, icon } = deps;
  const doc = () => deps.doc();
  const val = (k) => DS.of(doc())[k];
  // the swatch of an unset outline color: what is drawn (rendering.js autoOutline)
  const autoOutlineHex = () => autoOutline(val("background"), val("backgroundColor"), deps.cssColor("--text"));
  let rangeEl = null, renderEl = null, timer = 0;
  // the note under a dropdown after Custom was chosen with no custom look saved yet (cleared by the next edit)
  const customNote = { render: "", style: "" };
  // each dropdown's preset key, its Custom's setting, and the keys its presets and Custom set
  const PRESET = {
    render: { key: "renderPreset", saved: "renderCustom", table: DS.PRESETS, keys: DS.GROUPS.render.filter((k) => k !== "renderPreset") },
    style: { key: "stylePreset", saved: "styleCustom", table: DS.STYLE_PRESETS, keys: DS.GROUPS.style.filter((k) => k !== "stylePreset" && !DS.POLY_KEYS.includes(k)) },
  };
  /* Display's two atom lists (index.html #opt-style, #opt-colors: one control each, for all documents; the classic
   * views and the commands read them by id) sit in the Atoms group of a structure or optimization view, labeled, each
   * in a <mace-atom-list> slot. They go back to the parking place before the group is redrawn, and when the Inspector
   * takes the group off the page the slot's disconnectedCallback parks its list inside that very call, so a list
   * never leaves the document, not even for the rest of the task. */
  const ATOM_LISTS = { "opt-style": "Atom style", "opt-colors": "Element colors" };
  let lists = null;
  parkList = (el) => deps.park(el);
  function atomLists() {
    if (lists) return lists;
    const els = Object.keys(ATOM_LISTS).map((id) => document.getElementById(id)).filter(Boolean);
    if (!els.length) return [];
    lists = els;
    const grp = els[0].parentElement;
    for (const el of els) { el.classList.add("field"); deps.park(el); }
    // their toolbar group is left empty: it goes, so Display's row keeps its spacing
    if (grp && grp.classList.contains("tb-group") && !grp.children.length) grp.remove();
    return lists;
  }
  const listsHere = () => { const d = doc(); return d && (d.kind === "structure" || d.kind === "trajectory") ? atomLists() : []; };
  const groupOf = (k) => (PRESET.render.keys.includes(k) ? "render" : PRESET.style.keys.includes(k) ? "style" : null);
  // Custom is the user's own look: saved whenever one of its values is edited,
  // so choosing Custom again after a named preset brings it back
  const savedCustom = (g) => { const c = settings.get(PRESET[g].saved); return c && typeof c === "object" ? c : null; };
  function rememberCustom(g) {
    const v = DS.of(doc());
    settings.set(PRESET[g].saved, Object.fromEntries(PRESET[g].keys.map((k) => [k, v[k]])));
  }
  /* Why a style cannot apply to this document ("" when it can), the grayed option's tooltip: polyhedra are the
   * structure view's; Magnetic needs the run's Mulliken spin moments for exactly the drawn atoms. */
  const VIEW_NAME = { trajectory: "the optimization view", freq: "the mode view", volume: "the volume view" };
  function unavailable(p, d) {
    if (!p || !p.needs || !d) return "";
    if (p.needs === "polyhedra" && d.kind !== "structure") return `Polyhedra are drawn in the structure view only, not in ${VIEW_NAME[d.kind] || "this view"}`;
    if (p.needs === "spins") return spinWhy(deps.spins ? deps.spins(d) : { state: "none" });
    // the protein cartoon (1.1.7): a document with chain and residue names, in the structure view
    if (p.needs === "residues") return d.kind === "structure" && deps.residues && deps.residues(d) ? "" : NEEDS_NAMES;
    return "";
  }
  /* The spin moments' state (shell.js spinsOf: no file, no output beside it, no ALPHA-BETA block, a closed shell,
   * another atom count) in one sentence without the file's name. */
  function spinWhy(sp) {
    if (!sp || sp.state === "ok") return "";
    if (sp.state === "loading") return "Reading the spin moments…";
    const why = String(sp.reason || ""), m = /for (\d+) atoms, not the (\d+) drawn/.exec(why);
    if (sp.state === "mismatch" && m) return `The spin moments of the CRYSTAL run are for ${m[1]} atoms, not the ${m[2]} drawn here.`;
    // only a run known to be closed-shell (shell.js: every moment zero; related.py: the output says RESTRICTED CLOSED
    // SHELL); an output without the spin block whose run is spin-polarized, or not said, needs the moments
    if (/ is a closed-shell run\b/.test(why)) return "The CRYSTAL run of this structure is closed-shell: every spin moment is zero.";
    return "Needs the spin moments of a CRYSTAL run of this structure.";
  }

  const dot = (k) => (DS.isOverride(doc(), k)
    ? `<button type="button" class="ovr-dot" data-unset="${k}" title="Changed for this document. Click to use the default." aria-label="Use the default for this value"></button>` : "");
  const lab = (k, text, forId) => `<label class="dp-lbl"${forId ? ` for="${forId}"` : ""}>${esc(text)}${dot(k)}</label>`;
  const slider = (k, text, min, max, step, pct = false) => {
    const v = Number(val(k));
    return `<div class="ins-row dp-row" data-key="${k}">${lab(k, text, `dp-${k}`)}<span class="dp-slide"><input type="range" id="dp-${k}" data-k="${k}" min="${min}" max="${max}" step="${step}" value="${v}">` +
      `<output>${pct ? Math.round(v * 100) + " %" : NUM(v)}</output></span></div>`;
  };
  const set = (k, v) => { const d = doc(); if (d) DS.set(d, k, v); };

  /* ---------------------------------------------------------------- Range & boundary */
  /* What the structure view drew last (scene.js's "mace-scene": its atom count and level of detail), for the
   * document and range it was drawn with: Range reads it once drawn; before the first draw, and while a large
   * structure is simplified, the estimate stands. */
  let drawnLast = null;
  const rangeKey = (d) => JSON.stringify([DS.drawRange(d), !!DS.of(d).showBoundary]);
  document.addEventListener("mace-scene", (e) => {
    const d = doc();
    drawnLast = d && e.detail ? { d, key: rangeKey(d), n: e.detail.n, lod: e.detail.lod } : null;
    const el = rangeEl && rangeEl.isConnected ? rangeEl.querySelector(".dp-est") : null;
    if (el) { const t = estText(); el.textContent = t.text; el.classList.toggle("warn", t.warn); }
  });
  function estText() {
    const d = doc(), s = deps.structure();
    const est = s && d ? G.estimateCount(s, DS.drawRange(d), !!val("showBoundary")) : 0, big = est > LARGE;
    const n = !big && s && d && drawnLast && drawnLast.d === d && drawnLast.key === rangeKey(d) && drawnLast.lod < 4 ? drawnLast.n : null;
    if (n === null) return { text: `≈ ${est.toLocaleString("en-US")} atoms drawn${big ? " (Large: simplified drawing)" : ""}`, warn: big };
    const cell = (s.numbers || s.frac).length;
    return { text: `${n.toLocaleString("en-US")} atom${n === 1 ? "" : "s"} drawn (${cell.toLocaleString("en-US")} in the cell)`, warn: false };
  }
  function rangeHtml() {
    const d = doc(), s = deps.structure(), pbc = (s && s.pbc) || [true, true, true];
    const r = DS.rangeOf(d);
    // the optimization view (app.js drawOpt) repeats whole cells: the picker, and nothing it cannot draw
    if (d && d.kind === "trajectory") {
      return `<div class="dp-group" data-group="range"><div class="dp-cells"></div>
        <p class="insp-hint">The optimization view repeats whole cells of the run, each step moving every image as its atom.</p></div>`;
    }
    const rows = [0, 1, 2].map((k) => `<div class="ins-row dp-axis" data-tier="advanced" data-axis="${k}"><span class="dp-ax">${"abc"[k]}</span>` +
      (pbc[k] ? `<label>from <input class="field dp-num" type="number" step="0.1" min="-5" max="10" data-lo="${k}" value="${NUM(r.lo[k])}" aria-label="Range ${"abc"[k]} from"></label>` +
        `<label>to <input class="field dp-num" type="number" step="0.1" min="-5" max="10" data-hi="${k}" value="${NUM(r.hi[k])}" aria-label="Range ${"abc"[k]} to"></label>`
        : `<span class="insp-hint">Not periodic</span>`) + `</div>`).join("");
    const est = estText();
    const b = deps.bonded();
    let note = "";
    if (val("bondedOutside") !== "off" && b) {
      if (b.allExtended) note = "This structure has no discrete molecules; nothing to complete.";
      else if (b.extended) note = `This structure is an extended network (${b.extended.dim}D)${b.extended.axes && b.extended.axes !== "oblique" ? ` in ${b.extended.axes}` : ""}: only discrete molecules are completed.`;
      if (b.truncated) note += (note ? " " : "") + "Stopped at 50 000 atoms.";
    }
    return `<div class="dp-group" data-group="range">
      <div class="dp-sub">Range${DS.isOverride(d, "displayLo") || DS.isOverride(d, "displayHi")
        ? `<button type="button" class="ovr-dot" data-unset="range" title="Changed for this document. Click to use the default." aria-label="Use the default range"></button>` : ""}</div>
      <div class="dp-cells"></div>${rows}
      <div class="ins-row dp-quick"><button type="button" class="tb-btn-text sm" data-quick="unit">Unit Cell</button>
        <button type="button" class="tb-btn-text sm" data-quick="cell10" data-tier="advanced" title="Range −0.1 to 1.1 on each periodic axis">Cell + 10%</button></div>
      <p class="insp-hint dp-est${est.warn ? " warn" : ""}" aria-live="polite">${esc(est.text)}</p>
      <p class="set-err dp-range-err" role="alert"></p>
      <div class="ins-row dp-boundary" title="Also draw atoms on the faces, edges and corners of the range.">${dot("showBoundary")}</div>
      <div class="ins-row dp-row" data-tier="advanced" data-key="bondedOutside">${lab("bondedOutside", "Bonded atoms outside", "dp-bondedOutside")}
        <select class="field" id="dp-bondedOutside" data-k="bondedOutside" title="Draw atoms outside the range that are bonded to atoms inside it (one shell), or complete every discrete molecule that crosses the range.">
        ${[["off", "None"], ["neighbors", "Bonded Neighbors"], ["molecules", "Whole Molecules"]].map(([o, t]) => `<option value="${o}"${val("bondedOutside") === o ? " selected" : ""}>${t}</option>`).join("")}</select></div>
      <p class="insp-hint dp-bonded-note" data-tier="advanced"${note ? "" : " hidden"}>${esc(note)}</p>
      <div class="ins-row end dp-foot"><button type="button" class="tb-btn-text sm" data-reset-group="range">Reset</button>
        <button type="button" class="tb-btn-text sm" data-save-group="range">Save as Default</button></div></div>`;
  }

  /* ---------------------------------------------------------------- Rendering: Style, then Lighting */
  function presetSelect(g, label, table) {
    const k = PRESET[g].key, cur = val(k), d = doc();
    const opts = presetOptions(table).map(([o, t]) => {
      const p = byId(table, o), why = unavailable(p, d), help = p ? p.help : `Your own ${g === "style" ? "style" : "lighting"}: edit any value below and it is kept as Custom`;
      return `<option value="${o}"${cur === o ? " selected" : ""}${why ? " disabled" : ""} title="${esc(why || help)}">${esc(t)}${why ? " (unavailable)" : ""}</option>`;
    }).join("");
    const curP = byId(table, cur);
    return `<div class="ins-row dp-row" data-key="${k}">${lab(k, label, `dp-${k}`)}
        <select class="field" id="dp-${k}" data-k="${k}" title="${esc(`${curP ? curP.help + ". " : ""}Custom is your own look: edit any value below and it is kept as Custom; choose Custom to bring it back`)}">${opts}</select></div>`;
  }
  /* Atom colors (1.1.7): the document's atomColor, one of the Style values (editing it makes the Style Custom);
   * Spin Moment, Chain and Residue are grayed, with what they need, on a document without it */
  const COLORS = [["scheme", "Color Scheme"], ["vesta", "VESTA"], ["gray", "Grayscale"], ["spin", "Spin Moment"], ["chain", "Chain"], ["residue", "Residue"],
    ["ss", "Secondary Structure"], ["position", "Position in Chain"], ["bfactor", "B-factor"], ["custom", "Custom Chain Colors"]];
  const NEEDS_NAMES = "Needs chain and residue names (a PDB or mmCIF file)";
  const NEEDS_B = "Needs B-factors (a PDB or mmCIF file)";
  const BIO = ["chain", "residue", "ss", "position", "bfactor", "custom"];
  function colorWhy(o, d) {
    if (!d) return "";
    if (o === "spin") return unavailable({ needs: "spins" }, d);
    const r = BIO.includes(o) && deps.residues ? deps.residues(d) : null;
    if (BIO.includes(o) && !r) return NEEDS_NAMES;
    // B-factors: read from the file the document was opened from (an edit's new names carry none)
    return o === "bfactor" && !(Array.isArray(r.b) && r.b.length === r.of.length) ? NEEDS_B : "";
  }
  function colorSelect() {
    const d = doc(), cur = val("atomColor");
    const opts = COLORS.map(([o, t]) => {
      const why = colorWhy(o, d);
      return `<option value="${o}"${cur === o ? " selected" : ""}${why ? ` disabled title="${esc(why)}"` : ""}>${esc(t)}${why ? " (unavailable)" : ""}</option>`;
    }).join("");
    return `<div class="ins-row dp-row" data-key="atomColor">${lab("atomColor", "Atom colors", "dp-atomColor")}
        <select class="field" id="dp-atomColor" data-k="atomColor" title="How atoms are colored in this document">${opts}</select></div>`;
  }
  /* Spin arrows (MAG-SPEC §4.5): the document's own spins on the 3D view (viewport/spin_arrows.js), on by default;
   * grayed with its reason when the document has none: the reason is its tooltip and its accessible description (a
   * hidden paragraph), never a standing one (U-215), and the toggle sits under the Atoms group, beside Polyhedra. The structure view's
   * editor document is the one the arrows belong to. */
  function spinEd() {
    const E = window.__maceEd, d = doc(), ed = E && E.active ? E.active() : null;
    return ed && d && ed.doc === d && d.kind === "structure" ? ed : null;
  }
  function spinArrowsRow() {
    const ed = spinEd();
    if (!ed) return "";
    const why = SA.switchReason(window.MACE, ed), on = !why && SA.arrowsOn(ed);
    return `<div class="ins-row dp-row" data-key="spinArrows"><label class="tog"${why ? ` title="${esc(why)}"` : ""}><input type="checkbox" data-spin-arrows${on ? " checked" : ""}${why ? ' disabled aria-describedby="dp-spin-why"' : ""}><span>Spin arrows</span></label></div>
      ${why ? `<p class="insp-hint" id="dp-spin-why" hidden>${esc(why)}</p>` : ""}`;
  }
  document.addEventListener("mace-spin-arrows", () => { if (renderEl && renderEl.isConnected) refresh(); });
  // a magnetic order set or cleared in the Setup pane: the switch is offered while one is set
  window.addEventListener("mace-magnetic-pattern", () => { if (renderEl && renderEl.isConnected) refresh(); });
  function styleHtml() {
    const d = doc();
    const cur = byId(STYLES, val("stylePreset")), curWhy = unavailable(cur, d);
    // a grayed-out style says what it needs in its own tooltip; only the chosen one that cannot apply says it here
    const sp = val("atomColor") === "spin" && d && deps.spins ? deps.spins(d) : null;
    const info = curWhy ? `${cur.label} cannot apply here. ${curWhy}${/[.…]$/.test(curWhy) ? "" : "."}` : sp && sp.state === "ok"
      ? `Colored by the Mulliken spin moments in ${sp.source}: blue spin down, white none, red spin up (±${+sp.max.toFixed(2)} μB at full color).` : "";
    // the Atoms group (U-215): how atoms are drawn, colored and sized, with Display's two lists for all documents
    const lists = listsHere();
    const listRow = (id) => (lists.some((x) => x.id === id) ? `<div class="ins-row dp-row" data-list="${id}"><label class="dp-lbl" for="${id}">${esc(ATOM_LISTS[id])}</label><mace-atom-list></mace-atom-list></div>` : "");
    return `<div class="dp-group" data-group="style">
      <div class="dp-atoms" role="group" aria-labelledby="dp-atoms-h"><div class="dp-sub" id="dp-atoms-h">Atoms</div>
      ${presetSelect("style", "Style", STYLES)}
      <p class="insp-hint dp-style-custom-note"${customNote.style ? "" : " hidden"}>${esc(customNote.style)}</p>
      <p class="insp-hint dp-style-info"${info ? "" : " hidden"}>${esc(info)}</p>
      ${listRow("opt-style")}${colorSelect()}${listRow("opt-colors")}
      ${lists.length ? `<p class="insp-hint">${lists.length > 1 ? "Atom style and Element colors apply" : `${esc(ATOM_LISTS[lists[0].id])} applies`} to every document.</p>` : ""}
      ${slider("atomScale", "Atom size", 0.1, 1, 0.05)}</div>
      ${spinArrowsRow()}
      ${!d || d.kind === "structure" ? `<div class="ins-row dp-row" data-key="showPolyhedra"><label class="tog"><input type="checkbox" data-k="showPolyhedra"${val("showPolyhedra") ? " checked" : ""}><span>Polyhedra</span></label>${dot("showPolyhedra")}</div>${val("showPolyhedra") ? polyHtml() : ""}` : ""}
      ${slider("bondRadius", "Bond radius", 0.03, 0.4, 0.01)}
      <div class="ins-row end dp-foot"><button type="button" class="tb-btn-text sm" data-reset-group="style">Reset</button>
        <button type="button" class="tb-btn-text sm" data-save-group="style">Save as Default</button></div></div>`;
  }
  /* The polyhedra's own controls (1.1.6), under the Polyhedra checkbox while it is on: which elements are
   * centers (the candidates the 3D view found; checked: drawn), face opacity, edges, and the center atom. */
  function polyHtml() {
    const p = deps.polyhedra ? deps.polyhedra() : null;
    const cand = (p && p.candidates) || [], cur = new Set((p && p.centers) || []);
    const left = ((p && p.spacers) || []).filter((el) => !cur.has(el));
    const chips = cand.length
      ? cand.map((el) => `<label class="tog dp-poly-el"><input type="checkbox" data-poly-center="${esc(el)}"${cur.has(el) ? " checked" : ""}><span>${esc(el)}</span></label>`).join("")
      : `<span class="insp-hint">${p && p.skipped ? "Off above 2,000 drawn atoms" : p && p.candidates ? "No cation here has 4 to 12 anion ligands" : "Finding the centers…"}</span>`;
    const ca = val("polyCenterAtom");
    return `<div class="dp-poly" data-sub="poly">
      <div class="ins-row dp-row" data-key="polyCenters">${lab("polyCenters", "Centers")}<span class="dp-poly-centers" title="The cations a polyhedron is drawn around: each has 4 to 12 anion ligands (O, N, F, Cl, S…)">${chips}</span></div>
      <p class="insp-hint dp-poly-note"${left.length && val("polyCenters") === "auto" ? "" : " hidden"}>${esc(left.join(", "))} left out: ${left.length > 1 ? "their polyhedra share" : "its polyhedra share"} faces with smaller ones (an A site), so ${left.length > 1 ? "they are" : "it is"} drawn as ${left.length > 1 ? "balls" : "a ball"}, as in VESTA. Check ${left.length > 1 ? "them" : "it"} to draw ${left.length > 1 ? "their" : "its"} polyhedra.</p>
      ${slider("polyOpacity", "Face opacity", 0.1, 1, 0.05, true)}
      <div class="ins-row dp-row" data-key="polyEdges"><label class="tog"><input type="checkbox" data-k="polyEdges"${val("polyEdges") !== false ? " checked" : ""}><span>Edges</span></label>${dot("polyEdges")}</div>
      <div class="ins-row dp-row" data-key="polyCenterAtom">${lab("polyCenterAtom", "Center atom", "dp-polyCenterAtom")}
        <select class="field" id="dp-polyCenterAtom" data-k="polyCenterAtom" title="The atom inside each polyhedron">
        ${[["small", "Small"], ["hidden", "Hidden"], ["full", "Full Size"]].map(([o, t]) => `<option value="${o}"${ca === o ? " selected" : ""}>${t}</option>`).join("")}</select></div></div>`;
  }
  function renderHtml() {
    const dir = val("lightDirection");
    const bg = val("background");
    return styleHtml() + `<div class="dp-group" data-group="render">
      ${presetSelect("render", "Lighting", LIGHTING)}
      <p class="insp-hint dp-custom-note"${customNote.render ? "" : " hidden"}>${esc(customNote.render)}</p>
      ${slider("depthCue", "Depth cueing", 0, 1, 0.05, true)}
      <p class="insp-hint">How much the farthest atoms fade toward the background. 0 is off.</p>
      <div data-tier="advanced">${slider("lightStrength", "Light strength", 0.3, 1.6, 0.05)}
      <div class="ins-row dp-row" data-key="lightDirection">${lab("lightDirection", "Light direction")}<span class="segment" role="radiogroup" aria-label="Light direction">
        ${[["front", "Front"], ["upper-left", "Upper Left"], ["top", "Top"]].map(([o, t]) => `<button type="button" role="radio" data-dir="${o}" aria-checked="${dir === o}">${t}</button>`).join("")}</span></div>
      <p class="insp-hint dp-dir-note" hidden></p>
      ${slider("ambient", "Ambient light", 0, 0.6, 0.05, true)}
      <p class="insp-hint">Light from all directions: lifts the shaded side of every atom.</p>
      ${slider("shininess", "Shininess", 0, 1, 0.05, true)}
      <p class="insp-hint">A glossy highlight on every atom.</p>
      ${slider("ambientOcclusion", "Ambient occlusion", 0, 1, 0.05)}
      <p class="insp-hint dp-ao-note">Darkens creases and contacts between atoms. Costs frame time on large structures.</p>
      <div class="ins-row dp-row" data-key="outline"><label class="tog"><input type="checkbox" data-k="outline"${val("outline") ? " checked" : ""}><span>Outline</span></label>${dot("outline")}</div>
      ${slider("outlineWidth", "Outline width", 0.02, 0.3, 0.01)}
      <div class="ins-row dp-row" data-key="outlineColor">${lab("outlineColor", "Outline color", "dp-outlineColor")}<input type="color" id="dp-outlineColor" data-k="outlineColor" value="${/^#[0-9a-f]{6}$/i.test(val("outlineColor")) ? val("outlineColor") : autoOutlineHex()}">
        <button type="button" class="tb-btn-text sm" data-theme-outline>Theme</button></div></div>
      <div class="ins-row dp-row" data-key="background">${lab("background", "Background", "dp-background")}
        <select class="field" id="dp-background" data-k="background">${[["theme", "Theme"], ["white", "White"], ["black", "Black"], ["custom", "Custom"]]
          .map(([o, t]) => `<option value="${o}"${bg === o ? " selected" : ""}>${t}</option>`).join("")}</select>
        <input type="color" data-k="backgroundColor" aria-label="Custom background color" value="${/^#[0-9a-f]{6}$/i.test(val("backgroundColor")) ? val("backgroundColor") : "#ffffff"}"${bg === "custom" ? "" : " hidden"}></div>
      <p class="insp-hint">Export SVG draws flat colors: lighting, depth cueing and outline apply to PNG only.</p>
      <div class="ins-row end dp-foot"><button type="button" class="tb-btn-text sm" data-reset-group="render">Reset</button>
        <button type="button" class="tb-btn-text sm" data-save-group="render">Save as Default</button></div></div>`;
  }

  /* ---------------------------------------------------------------- events */
  function wire(el) {
    el.addEventListener("input", (e) => {
      const t = e.target;
      if (t.type === "range" && t.dataset.k) {
        const k = t.dataset.k, pct = ["depthCue", "ambient", "shininess", "polyOpacity"].includes(k);
        t.nextElementSibling.textContent = pct ? Math.round(t.value * 100) + " %" : NUM(t.value);
        clearTimeout(timer);
        timer = setTimeout(() => edit(k, Number(t.value)), 120);
      }
    });
    el.addEventListener("change", (e) => {
      const t = e.target;
      if (t.dataset.lo !== undefined || t.dataset.hi !== undefined) return rangeInput();
      if (t.dataset.polyCenter !== undefined) return polyCenters(el);
      if (t.dataset.spinArrows !== undefined) { const ed = spinEd(); if (ed) { SA.setArrowsOn(ed, t.checked); window.__maceEd.redraw(); } return; }
      const k = t.dataset.k;
      if (!k) return;
      if (t.type === "checkbox") edit(k, t.checked);
      else if (t.type === "range") { clearTimeout(timer); edit(k, Number(t.value)); }
      else if (k === "renderPreset") applyPreset("render", t.value);
      else if (k === "stylePreset") applyPreset("style", t.value);
      else edit(k, t.value);
    });
    el.addEventListener("click", (e) => {
      const t = e.target;
      const un = t.closest("[data-unset]");
      if (un) { const d = doc(); if (!d) return; if (un.dataset.unset === "range") DS.reset(d, ["displayLo", "displayHi"]); else DS.reset(d, [un.dataset.unset]); return; }
      const q = t.closest("[data-quick]");
      if (q) {
        const d = doc(); if (!d) return;
        const v = q.dataset.quick;
        if (v === "unit") DS.set(d, { displayLo: [0, 0, 0], displayHi: [1, 1, 1] });
        else if (v === "cell10") DS.set(d, { displayLo: [-0.1, -0.1, -0.1], displayHi: [1.1, 1.1, 1.1] });
        else DS.setCells(d, Number(v));
        return;
      }
      const dir = t.closest("[data-dir]");
      if (dir) return lightDirection(dir.dataset.dir);
      if (t.closest("[data-theme-outline]")) return edit("outlineColor", "");
      const rg = t.closest("[data-reset-group]");
      if (rg) { const d = doc(); if (d) DS.reset(d, rg.dataset.resetGroup); return; }
      const sg = t.closest("[data-save-group]");
      if (sg) {
        const d = doc(); if (!d) return;
        DS.saveAsDefault(d, sg.dataset.saveGroup);
        deps.saved("Saved as the default for new documents and documents you have not changed");
      }
    });
  }
  function edit(k, v) {
    const d = doc();
    if (!d) return;
    // a style or lighting field edited after a preset: that dropdown becomes Custom
    const g = groupOf(k), pk = g && PRESET[g].key;
    if (g) customNote[g] = "";
    if (g && val(pk) !== "custom") DS.set(d, { [k]: v, [pk]: "custom" });
    else DS.set(d, k, v);
    if (g) rememberCustom(g);
  }
  function applyPreset(g, name) {
    const d = doc();
    if (!d) return;
    const P = PRESET[g];
    if (name === "custom") {
      // the saved custom look; none yet: Custom starts from what is drawn now, and says so
      const c = savedCustom(g);
      const pairs = c ? Object.fromEntries(P.keys.filter((k) => k in c).map((k) => [k, c[k]])) : {};
      customNote[g] = c ? "" : `No custom ${g === "style" ? "style" : "look"} saved yet: Custom starts from the current view. Change any value below to make it yours.`;
      DS.set(d, { ...pairs, [P.key]: "custom" });
      if (!c && renderEl) refresh();          // the values did not change: show the note anyway
      return;
    }
    if (!P.table[name]) return;
    customNote[g] = "";
    DS.set(d, { ...P.table[name], [P.key]: name });
  }
  /** The checked center elements: "auto" when they are the default ones, else "Ti,Si" ("" for none). */
  function polyCenters(el) {
    const p = deps.polyhedra ? deps.polyhedra() : null;
    const on = [...el.querySelectorAll("[data-poly-center]")].filter((x) => x.checked).map((x) => x.dataset.polyCenter);
    const auto = (p && p.auto) || [];
    edit("polyCenters", on.length === auto.length && on.every((x) => auto.includes(x)) ? "auto" : on.join(","));
  }
  function lightDirection(dir) {
    const d = doc();
    if (!d) return;
    const pairs = { lightDirection: dir };
    let raised = false;
    // an off-axis light leaves a dark crescent without some ambient light
    if (dir !== "front" && Number(val("ambient")) < 0.15) { pairs.ambient = 0.15; raised = true; }
    if (val("renderPreset") !== "custom") pairs.renderPreset = "custom";
    customNote.render = "";
    DS.set(d, pairs);
    rememberCustom("render");
    const n = renderEl && renderEl.querySelector(".dp-dir-note");
    if (n) { n.hidden = !raised; n.textContent = raised ? "Ambient raised to 15% so the shaded side stays visible" : ""; }
  }
  function rangeInput() {
    const d = doc();
    if (!d || !rangeEl) return;
    const r = DS.rangeOf(d), err = rangeEl.querySelector(".dp-range-err");
    const lo = r.lo.slice(), hi = r.hi.slice();
    rangeEl.querySelectorAll("[data-lo]").forEach((x) => { lo[+x.dataset.lo] = Number(x.value); });
    rangeEl.querySelectorAll("[data-hi]").forEach((x) => { hi[+x.dataset.hi] = Number(x.value); });
    const bad = [...lo, ...hi].some((x) => !Number.isFinite(x) || x < -5 || x > 10) || lo.some((x, k) => hi[k] - x < 0.05);
    if (bad) { err.textContent = "Each axis: from −5 to 10, the end at least 0.05 above the start"; return; }
    const s = deps.structure();
    const est = s ? G.estimateCount(s, { lo, hi }, !!val("showBoundary")) : 0;
    if (est > REFUSE) { err.textContent = `Too many atoms to draw (≈ ${est.toLocaleString("en-US")}); narrow the range`; return; }
    err.textContent = "";
    DS.set(d, { displayLo: lo, displayHi: hi });
  }

  /* ---------------------------------------------------------------- the two groups */
  function range() {
    rangeEl = document.createElement("div");
    rangeEl.className = "dp";
    fill(rangeEl, rangeHtml);
    wire(rangeEl);
    return rangeEl;
  }
  function render() {
    renderEl = document.createElement("div");
    renderEl.className = "dp";
    fill(renderEl, renderHtml);
    wire(renderEl);
    return renderEl;
  }
  function fill(el, html) {
    // the moved Boundary atoms checkbox (one control, the classic views read it) goes back to its parking place first
    const box = deps.boundaryLabel();
    if (box && el.contains(box)) deps.park(box);
    // so do the Atoms group's two lists; a list that had the focus keeps it
    const ae = document.activeElement, keep = lists && lists.includes(ae) ? ae : null;
    for (const x of lists || []) if (el.contains(x)) deps.park(x);
    el.innerHTML = html();
    const slot = el.querySelector(".dp-boundary");
    if (slot && box) slot.prepend(box);
    for (const x of lists || []) { const slot = el.querySelector(`[data-list="${x.id}"] mace-atom-list`); if (slot) slot.appendChild(x); }
    if (keep && keep.isConnected) keep.focus();
    const cs = el.querySelector(".dp-cells");
    if (cs) mountCells(cs);
  }
  /* the N × M × L picker: whole cells from 0 along a, b and c (a fractional range shows as its rounded cells) */
  function mountCells(slot) {
    const d = doc(), s = deps.structure();
    if (!d || !s) return;
    const r = DS.rangeOf(d), cells = r.hi.map((x, k) => Math.max(1, Math.round(x - r.lo[k])));
    const pick = cellsPicker({ id: "dp-cells", cells, pbc: s.pbc || [true, true, true], repeatNonPeriodic: d.kind === "structure",
      label: "Cells", onChange: (c) => { const dd = doc(); if (dd) DS.setCells(dd, c); } });
    if (pick) slot.replaceChildren(pick);
  }
  /** Redraw both groups with the drawn document's values (a field being typed in keeps its text). */
  function refresh() {
    for (const [el, html] of [[rangeEl, rangeHtml], [renderEl, renderHtml]]) {
      if (!el || !el.isConnected) continue;
      const ae = document.activeElement;
      if (ae && el.contains(ae) && ae.matches("input[type=number]")) {
        const est = el.querySelector(".dp-est");
        if (est) { const tmp = document.createElement("div"); tmp.innerHTML = html(); est.replaceWith(tmp.querySelector(".dp-est")); }
        continue;
      }
      const focusKey = ae && el.contains(ae) ? (ae.dataset.k || ae.dataset.dir || ae.dataset.quick || "") : "";
      fill(el, html);
      if (focusKey) { const f = el.querySelector(`[data-k="${focusKey}"], [data-dir="${focusKey}"], [data-quick="${focusKey}"]`); if (f) f.focus(); }
    }
  }
  return { range, render, refresh };
}
