/* The band structure / DOS figure (plot.js draws it, the Publication Figure's mace plotting draws
 * the same one): the plotly traces and layout from the arrays mace plotting's readers return
 * (mace/gui/results.py band_data, dos_data). No DOM here: plot.js passes what it reads from the page
 * (the tokens, the spin pair, the settings, the pane's width) in `env`, and node runs this module for
 * tests/test_plotly_bands.py, which compares it with mace/plotting/plotly_bands.py, its port for
 * mace plotting. A change here is a change there.
 *
 * env = { css(name): a token as the band plots draw it in the look's preset, look: the style (lookOf: the
 *   presets.py STYLE_OPTIONS names), tone: "light" | "dark" (the plot's background), paper: {paper_bgcolor,
 *   plot_bgcolor}, presets: plotpresets.js (or null), elementColors, width: the pane's width in px, marginR:
 *   the right margin as drawn, height: the pane's height in px (where a DOS-alone legend fits; default 420),
 *   fermiKey: an "E_F" legend entry for the dotted line (mace plotting's files,
 *   which have no note line above them) } */
import { ENERGY_UNITS, PHONON_UNITS, legendTop, legendSide } from "../plotbase.js";
import * as L from "../labels.js";
import * as K from "../kpath.js";
import * as PX from "../plotpresets.js";

/* A band / DOS plot's options as a new document opens with them (plot.js DEFAULTS.bands is this object) */
export const FIGURE_DEFAULTS = { emin: -6, emax: 6, shift: 0, spin: "both", width: 1.5, hidden: null, kpath: null,
  // the plot's own style (Plot options › Style; null: Settings), by the presets.py STYLE_OPTIONS names
  style: null, spin_colors: null, spin_up_color: null, spin_down_color: null, band_color: null, band_style: null, spin_down_style: null, dos_colors: null, dos_spin: null, dos_total: null, dos_smooth: null,
  // Reference and Labels (the toolbar's menus): the energy zero (null: auto), the dotted E_F line, the k-point labels and the spin words;
  // a fort.25: electronic or phonon (null: from the run) and which of its runs (null: the last)
  reference: null, fermi_line: true, k_labels: true, spin_labels: true, f25_domain: null, f25_run: null, coop: null,
  // a phonon plot's frequency window on the readers' eV scale (null: the frequencies' own range), shown in its unit
  fmin: null, fmax: null,
  // the run's other half drawn with it when results.partners finds one (Plot options › Band structure + DOS)
  auto_pair: true };
/** The figure's env from what a page has: `page` = {css: a token as the plots draw it (name => value), presets
 *  (plotpresets.js), tone ("light" | "dark"), paper ({paper_bgcolor, plot_bgcolor}), elementColors}, each but css a
 *  value or a function that returns it; `look`: the plot's style (lookOf: the STYLE_OPTIONS names); `size` =
 *  {width, height, marginR}: the pane's px; `fermiKey`: an "E_F" legend entry for the dotted line. */
export function figureEnv(page, look, size, fermiKey = false) {
  const val = (v) => (typeof v === "function" ? v() : v);
  const s = size || {};
  return { css: page.css, look, tone: val(page.tone), paper: val(page.paper), presets: val(page.presets),
    elementColors: val(page.elementColors), width: s.width || 900, height: s.height || 420,
    marginR: Number.isFinite(s.marginR) ? s.marginR : 14, fermiKey };
}
/** The band, DOS or band + DOS figure ({traces, layout, legendBase, absShown, dosMode}) of a payload {band, dos}
 *  (results.py band_data, dos_data) on any page: `o` over FIGURE_DEFAULTS, the env from figureEnv. */
export function figure(payload, look, size, page, o = {}) {
  return bandFigure(payload.band || null, payload.dos || null, { ...FIGURE_DEFAULTS, ...o }, figureEnv(page, look, size));
}

export const PAL =(css) => Array.from({ length: 10 }, (_, k) => css(`--plot-${k + 1}`));
// mace plotting's reader names the zone center Γ (a bare G of MACE's default paths too, B1): GAMMA is left over
// from an edited path; a bare G stays G (seekpath's tI2/mC2 G is not the center)
export const kLabel = (l) => String(l || "").replace(/GAMMA/g, "Γ");
const DASH_WORD = { dash: "dashed", dot: "dotted", dashdot: "dash-dot", solid: "solid" };
export const dashWord = (d) => DASH_WORD[d] || d;

/** A plot's style (presets.py STYLE_OPTIONS names): its own choice (`o`, the plot's options) over `base`
 *  (the user's defaults: Settings, or mace plotting's flags). */
export function lookOf(o, base, PP) {
  const out = {};
  for (const opt of PP.STYLE_OPTIONS) {
    const v = o ? o[opt.name] : undefined;
    out[opt.name] = v !== null && v !== undefined ? v : base && base[opt.name] !== null && base[opt.name] !== undefined ? base[opt.name] : opt.default;
  }
  return out;
}
/** The look's preset id (band family) and spin pair {up, down, dash, style, bands}: `band` (the figure's
 *  bands, or null) decides Band style Auto (presets.py band_style). */
export function lookParts(env, band = null) {
  const PP = env.presets, look = env.look || {};
  const preset = PP ? PP.resolveId(look.style || "default", "band") : "default";
  const spin = PP ? { ...PP.spinColors(preset, "band", env.tone || "light", look.spin_colors, look.spin_up_color, look.spin_down_color), dash: look.spin_down_style || "dash" } : null;
  // a run that is not spin-polarized: its one set of bands and one-sided DOS total in the band style's
  // color: single the pair's first color (or Band color), overlay the first color, ink the plot's ink
  if (spin) {
    spin.style = PP.bandStyle(look.band_style, band);
    const custom = look.band_color;
    spin.bands = spin.style === "ink" ? PP.bandColor(preset, "band", env.tone || "light", null, (env.css && (env.css("--plot-ink") || env.css("--text"))) || undefined)   // undefined: bandColor's own black
      : spin.style === "single" && /^#[0-9a-f]{6}$/i.test(custom || "") ? custom.toLowerCase() : spin.up;
  }
  return { preset, spin, look };
}

/* How a DOS is drawn (Settings › Plots): which projections and in which colors (DOS colors: auto, total,
   by element, by orbital, element × orbital, plotpresets.js dosStyles, as mace plotting --dos-colors) and
   how the two spins sit: "mirrored" (spin down on the left), "overlaid" (both on the right, down in spin
   down's line style) or "one" (one-sided); a COOP/COHP payload: "signed" (both spins with their own sign on one
   axis, down in spin down's line style) or "one". Spin DOS Auto (B2, one rule with mace plotting): a
   spin-polarized run mirrored, a closed-shell run one-sided. With both spins drawn every projection is
   solid (spin down is the dashed line); an element's orbitals are shaded by their weight in the window. */
export function dosLook(dos, env, o = {}) {
  const css = env.css, pal = PAL(css), PP = env.presets, { preset, look } = lookParts(env);
  const labels = dos.projections.map((p) => p.label);
  const bg = css("--plot-bg") || "#ffffff";
  const want = look.dos_spin || "auto";
  // a COOP/COHP payload is signed whatever the setting (as mace plotting --coop): both spins on one axis, β dashed
  const side = dos.coop ? (dos.spin_polarized ? "signed" : "one")
    : want === "auto" ? (dos.spin_polarized ? "mirrored" : "one") : want === "overlaid" ? (dos.spin_polarized ? "overlaid" : "one") : "mirrored";
  const ef = dos.fermi || 0, shift = o.shift || 0;
  const emin = Number.isFinite(o.emin) ? o.emin : -6, emax = Number.isFinite(o.emax) ? o.emax : 6;
  const weights = PP ? PP.dosWeights(dos.energy, dos.projections, ef + shift + emin, ef + shift + emax) : {};
  const out = PP ? PP.dosStyles(labels, { mode: look.dos_colors || "auto", elementColors: env.elementColors || {},
    preset, showTotal: look.dos_total !== false, bg, palette: pal.slice(1).concat(pal[0]),
    spin: side !== "one", weights })
    : { mode: "total", lines: labels.map((l, k) => ({ label: l, name: l, total: l === "Total", color: l === "Total" ? css("--text") : pal[(k + 1) % pal.length], dash: "solid", show: true })) };
  out.side = side;
  out.byLabel = Object.fromEntries(out.lines.map((l) => [l.label, l]));
  // the projections drawn by default (o.hidden not set): the 2-4 carrying the DOS in the window; the
  // rest are hidden, listed in Plot options › Projections (pickProjections, one rule with mace plotting)
  const pk = PX.pickProjections(out.lines, weights);
  out.order = pk.order;
  out.hidden = Array.isArray(o.hidden) ? o.hidden.slice() : pk.order.filter((l) => !pk.shown.includes(l));
  // DOS colors Auto: the projections in the preset's projection colors, largest first, clear of the
  // spin pair's hues when both spins are drawn (Print grayscale keeps its grays). The light theme's pair decides
  // which colors stay, so a series keeps its hue in every theme, made readable on the plot's background
  if (PP && (look.dos_colors || "auto") === "auto") {
    const sp = lookParts({ ...env, tone: "light" }).spin, ppal = PX.projectionPalette(preset, side !== "one" && sp ? [sp.up, sp.down] : null, bg);
    if (ppal) pk.order.forEach((l, k) => { out.byLabel[l].color = ppal[k % ppal.length]; out.byLabel[l].dash = "solid"; });
  }
  return out;
}
// an alpha = beta run's DOS is the summed total (results.py dos_data spin_summed): drawn with both
// spins, each side holds half of it; a closed-shell (one-block) run drawn mirrored on request: spin
// down is spin up's mirror image
export const upOf = (dos, p, side) => (dos.spin_summed && side && side !== "one" ? p.up.map((v) => v / 2) : p.up);
export const downOf = (dos, p) => (dos.spin_polarized && p.down ? p.down : p.up.map((v) => (dos.spin_summed ? -v / 2 : -v)));
export function dosRange(dos, lo, hi, opts, look) {
  let m = 0;
  const projs = dos.projections
    .filter((p) => !(((look ? look.hidden : opts.hidden) || []).includes(p.label) || (look && look.byLabel[p.label] && !look.byLabel[p.label].show)))
    .map((p) => [upOf(dos, p, look ? look.side : null), downOf(dos, p)]);
  dos.energy.forEach((e, i) => {
    if (e < lo || e > hi) return;
    projs.forEach(([up, down]) => {
      if (opts.spin !== "down") m = Math.max(m, Math.abs(up[i] || 0));
      if ((!look || look.side !== "one") && opts.spin !== "up") m = Math.max(m, Math.abs(down[i] || 0));
    });
  });
  m = m > 0 ? m * 1.08 : 1;
  const side = look ? look.side : dos.coop ? "signed" : dos.spin_polarized ? "mirrored" : "one";
  // one spin shown alone is drawn on the positive side (spin down too: its magnitudes)
  if (side === "mirrored") return opts.spin === "both" ? [-m, m] : [0, m];
  return dos.coop ? [-m, m] : [0, m];   // a COOP/COHP payload is signed (antibonding below zero), also closed-shell
}
// Band and DOS lines keep every point (line.simplify: false, as mace plotting's): plotly simplifies at the
// 1x layout size, so a 300 dpi export showed straight facets along curved bands (1.1.6 review M3)
/* A Fermi shift s moves the data by -s: the energy zero is E_F + s (or E_vac + s on the vacuum scale)
   and the dotted line, which stays put, marks E_F + s (labels.js, as mace plotting labels both) */
export const shiftText = L.shiftText;
export const energyTitle = L.energyTitle;

export function joinBands(x, bands, shift) {
  const xs = [], ys = [], idx = [];
  bands.forEach((b, k) => { for (let i = 0; i < x.length; i++) { xs.push(x[i]); ys.push(b[i] === null ? null : b[i] - shift); idx.push(k); } xs.push(null); ys.push(null); idx.push(-1); });
  return { xs, ys, idx };
}
/* k-path tick labels that never overlap: ticks at the same k (a writer that repeats a break's
   point) become one "A|B" label; a label too close to its neighbor for both to fit (seekpath's
   Y and F₀ 0.04 Å⁻¹ apart) drops to a second row instead of overlapping or turning the axis's
   labels sideways. Widths are estimated from the text at the axis font size. */
export const TICK_FONT = 12;
export function labelWidth(html) {
  const sub = (html.match(/<sub>(.*?)<\/sub>/g) || []).join("").replace(/<[^>]+>/g, "").length;
  const main = html.replace(/<sub>.*?<\/sub>/g, "").replace(/<[^>]+>/g, "").length;
  return (main * 0.62 + sub * 0.45) * TICK_FONT + 6;
}
export function kTicks(ticks, labels, range, widthPx) {
  const vals = [], text = [];
  ticks.forEach((t, i) => {
    const lab = kLabel(labels[i]), k = vals.length - 1;
    if (k >= 0 && Math.abs(t - vals[k]) < 1e-5) { if (text[k] !== lab) text[k] = `${text[k]}|${lab}`; return; }
    vals.push(t); text.push(lab);
  });
  const [x0, x1] = range[0] <= range[1] ? range : [range[1], range[0]], span = x1 - x0 || 1;
  const right = [-Infinity, -Infinity];
  let rows = 1;
  const out = text.map((lab, i) => {
    if (vals[i] < x0 - 1e-9 || vals[i] > x1 + 1e-9 || !lab) return lab;
    const px = ((vals[i] - x0) / span) * widthPx, half = labelWidth(lab) / 2;
    let row = px - half >= right[0] + 4 ? 0 : px - half >= right[1] + 4 ? 1 : right[0] <= right[1] ? 0 : 1;
    right[row] = px + half;
    if (row) rows = 2;
    return row ? ` <br>${lab}` : lab;     // plotly drops an empty first line: a no-break space holds it
  });
  return { vals, text: out, rows };
}
/** The band panel's k ticks for a pane `width` px wide whose right margin is `r`. */
export function bandTickLayout(band, range, dos, width, r = 14) {
  const t = tickLayout(band, range, dos, width, r), rec = BOTTOM_EXTRA.get(dos || band);
  if (!rec) return t;
  const rows = (t["margin.b"] - 42) / 15 + 1, out = { ...t, "margin.b": t["margin.b"] + rec.extra + (rows - rec.rows) * (rec.rowH - 15) };
  if (dos && rec.standoff !== null) out["xaxis2.title.standoff"] = rec.standoff + (rows - 1) * rec.rowH;
  for (const n of rec.notes) out[`annotations[${n.i}].yshift`] = n.yshift - (rows - rec.rows) * rec.rowH;
  return out;
}
function tickLayout(band, range, dos, width, r = 14) {
  const w = Math.max(200, ((width || 900) - 58 - r) * (dos ? 0.7 : 1));
  const t = kTicks(band.ticks, band.labels, range, w);
  return { "xaxis.tickvals": t.vals, "xaxis.ticktext": t.text, "margin.b": 42 + (t.rows - 1) * 15 };
}
/* What a payload's last figure needs below its k labels' rows (a Plot style's larger text, the notes under the DOS
   panel) and its DOS axis title's standoff, by its DOS payload (else its bands): the plot document calls bandTickLayout
   again on every resize (fitLegends), whose rows may differ, so the margin and the title follow them */
const BOTTOM_EXTRA = new WeakMap();

/* ------------------------------------------------------------ the k-path as edited (kpath_editor.js)
   The computed path comes from the tick labels ("A|L" is a jump); each segment is the data
   between its two ticks. An edited path lays those slices out again in its order, reversed
   where it says so, with a gap at each jump; hidden segments are left out. */
export function pathSegments(band) {
  const labs = band.labels.map((l, i) => l || `P${i + 1}`), tokens = [];
  labs.forEach((l) => { const [a, b] = String(l).split("|"); if (b !== undefined) tokens.push(a, "|", b); else tokens.push(a); });
  const segs = K.fromTokens(tokens);
  return segs.length === band.ticks.length - 1 ? segs : null;
}
export function sliceOf(band, n) {
  // CRYSTAL: the tick's point ends a segment; after a jump the next segment starts one point (and a null) later
  const near = (t) => { let best = -1, bd = Infinity; band.x.forEach((x, i) => { if (x !== null && Math.abs(x - t) < bd) { bd = Math.abs(x - t); best = i; } }); return best; };
  let a = near(band.ticks[n]);
  const b = near(band.ticks[n + 1]);
  if (n > 0 && String(band.labels[n]).includes("|")) { a += 1; while (a < b && band.x[a] === null) a += 1; }
  return [a, b];
}
/** The band data along the edited path `edit` (null: the computed one, unchanged). */
export function editedBand(band, edit) {
  if (!band || !edit) return band;
  const computed = pathSegments(band);
  if (!computed) return band;
  const used = new Set(), x = [], up = band.up.map(() => []), down = band.down ? band.down.map(() => []) : null;
  const ticks = [], labels = [];
  let x0 = 0, prev = null;
  const segX = {};
  edit.forEach((s, ei) => {
    if (s.hidden) return;
    let n = computed.findIndex((c, i) => !used.has(i) && K.canonical(c.from) === K.canonical(s.from) && K.canonical(c.to) === K.canonical(s.to)), rev = false;
    if (n < 0) { n = computed.findIndex((c, i) => !used.has(i) && K.canonical(c.from) === K.canonical(s.to) && K.canonical(c.to) === K.canonical(s.from)); rev = n >= 0; }
    if (n < 0) return;                         // not a segment of these data (a preset of another path)
    used.add(n);
    const [a, b] = sliceOf(band, n);
    let idx = []; for (let i = a; i <= b; i++) if (band.x[i] !== null) idx.push(i);
    if (rev) idx = idx.reverse();
    const xa = band.x[idx[0]];
    const cont = prev && K.joined(prev, s);
    if (prev && !cont) {                      // a jump: a gap, one tick for both labels
      x.push(null); up.forEach((u) => u.push(null)); if (down) down.forEach((u) => u.push(null));
      labels[labels.length - 1] = `${labels[labels.length - 1]}|${K.display(s.from)}`;
    }
    if (!prev) { ticks.push(0); labels.push(K.display(s.from)); }
    idx.forEach((i, k) => {
      if (cont && k === 0) return;            // the shared point is already there
      x.push(x0 + Math.abs(band.x[i] - xa));
      band.up.forEach((col, j) => up[j].push(col[i]));
      if (down) band.down.forEach((col, j) => down[j].push(col[i]));
    });
    const xs0 = x0;
    x0 += Math.abs(band.x[idx[idx.length - 1]] - xa);
    segX[ei] = [xs0, x0];
    ticks.push(x0); labels.push(K.display(s.to));
    prev = s;
  });
  return x.length ? { ...band, x, up, down, ticks, labels, edited: true, segX } : band;
}

/* ------------------------------------------------------------ the legend (1.1.6 design)
   Two titled groups: Spin (keys in the colors and line styles drawn: spin up in the pair's first color,
   spin down in its second and line style; a closed-shell run "α = β (closed shell)" in the band color)
   and Projections (color swatches only). Band + DOS drawn in different colors or styles (Band style
   Single/Ink or a Band color beside a DOS in the pair): the bands get a Bands group of their own. A band plot alone: one line above
   the frame; a DOS alone: inside the plot where it covers no curve, else right of it; band + DOS: right
   of the plot. Keys are legend-only entries (meta "key-..."): a click on them hides nothing. */
export const GROUP_TITLE = (css) => ({ size: 11, color: css("--text-2") });
/** The window a phonon plot opens with (eV, the readers' scale): the frequencies' range with 5% around it
 *  (a negative one, an unstable mode, stays in), never narrower than 1 meV. The DOS counts where it has states
 *  (its grid runs to the PDOS input's upper limit, often far above the top mode; plotly_bands.phonon_window). */
export function phononWindow(band, dos) {
  let lo = Infinity, hi = -Infinity;
  const take = (v) => { if (v !== null && Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } };
  if (band) for (const c of (band.up || []).concat(band.down || [])) for (const v of c) take(v);
  if (dos) {
    const e = dos.energy || [], cols = (dos.projections || []).flatMap((p) => [p.up, p.down]).filter((c) => c);
    const held = e.filter((v, k) => cols.some((c) => c[k]));
    for (const v of held.length ? held : e) take(v);
  }
  if (!(lo <= hi)) return [0, 0.1];
  const pad = Math.max(0.05 * (hi - lo), 0.001);
  return [Math.min(lo, 0) - pad, hi + pad];
}
/** The Spin group's keys: [{name, dash, color}] for a figure that draws both spins (o.spin: one of them) or one
 *  closed-shell set (`closed`: its words); `spin`: the pair drawn {up, down, bands} (the keys' colors). */
export function spinKeys(spin2, o, spinDash, closed, spin = null) {
  if (!spin2) return [{ name: closed || "α = β (closed shell)", dash: "solid", closed: true, color: spin ? spin.bands : undefined }];
  const out = [];
  if (o.spin !== "down") out.push({ name: "spin up (α)", dash: "solid", color: spin ? spin.up : undefined });
  if (o.spin !== "up") out.push({ name: "spin down (β)", dash: spinDash, color: spin ? spin.down : undefined });
  return out;
}
// the key of Band style Overlay's dashed line (the same bands, drawn over themselves for a metal)
export const OVERLAY_KEY = "same bands: no gap at E<sub>F</sub>";
/** A band + DOS figure's legend keys: {spin, bands}: the DOS's keys as the Spin group and, when the bands
 *  are drawn in other colors or line styles, the bands' own keys (else bands null: one shared group). `dspin`: the
 *  DOS keys' colors (a COOP/COHP's: its curves' ink, the keys telling the spins apart by line style only). */
export function halfKeys(band, dos, side, o, spin, closedWords, dspin = spin) {
  const bk = band ? spinKeys(!!band.spin_polarized, o, spin.dash, closedWords, spin) : null;
  // a closed-shell Overlay (a metal): the dashed line drawn over the bands has a key of its own
  if (bk && !band.spin_polarized && spin.style === "overlay") bk.push({ name: OVERLAY_KEY, dash: spin.dash === "solid" ? "dash" : spin.dash, color: spin.down });
  if (!dos) return { spin: bk, bands: null };
  const dk = spinKeys(side !== "one", o, spin.dash, closedWords, dspin);
  if (!bk) return { spin: dk, bands: null };
  // a closed-shell Overlay draws the pair itself: it matches a DOS drawn in the pair
  const same = (!band.spin_polarized && spin.style === "overlay" && side !== "one" && !dos.coop)
    || (bk.length === dk.length && bk.every((k, i) => k.color === dk[i].color && k.dash === dk[i].dash));
  return same ? { spin: band.spin_polarized || side === "one" ? bk : dk, bands: null } : { spin: dk, bands: bk };
}
/** A COOP/COHP payload whose two spins carry the same curves (α = β: a non-magnetic run) as one set (spin_identical):
 *  no β curve is drawn or named; any other payload as it is (plotly_bands.coop_one_set). */
export function coopOneSet(dos) {
  if (!dos || !dos.coop || !dos.spin_polarized) return dos;
  const eq = (u, d) => (u === null || d === null || u === undefined || d === undefined ? u === d : Math.abs(u - d) <= 1e-9 + 1e-6 * Math.abs(u));
  const same = dos.projections.every((p) => !p.down || (p.down.length === p.up.length && p.up.every((u, i) => eq(u, p.down[i]))));
  return same ? { ...dos, spin_polarized: false, spin_identical: true, projections: dos.projections.map((p) => ({ ...p, down: null })) } : dos;
}
/** A DOS smoothing width (eV) in the plot's unit (`f`: the unit per eV, `unit`: its label): as set on an eV
 *  axis, else to three significant digits: "0.05 eV", "24.2 cm⁻¹" (plotly_bands.sigma_text). */
export function sigmaText(sigmaEv, f, unit) {
  return `${f && f !== 1 ? Number((sigmaEv * f).toPrecision(3)) : sigmaEv} ${unit || "eV"}`;
}
/** The DOS-alone legend's box as a fraction of the plot {fw, fh}: from its entries and their words. */
export function legendBox(names, groups, width, height) {
  const chars = Math.max(0, ...names.map((n) => String(n).replace(/<[^>]+>/g, "").length));
  const wpx = 46 + 6.6 * chars, hpx = 10 + 19 * (names.length + groups);
  const pw = Math.max(100, (width || 520) - 72), ph = Math.max(100, (height || 420) - 52);
  return { fw: Math.min(0.9, wpx / pw), fh: Math.min(0.9, hpx / ph) };
}

// px: a DOS panel beside the bands narrower than this gets at most 3 ticks (plotly_bands.NARROW_PANEL)
export const NARROW_PANEL = 140;
/** A band + DOS figure's DOS axis without the tick at its left edge (the seam): its own ticks (a mirrored DOS's), else
 *  the steps a DOS alone gets (plotpresets.js niceStep), each tick within 4 % of the axis's span from the edge left out;
 *  labels with a true minus, never turned; at most 3 in a panel under NARROW_PANEL px (`panelPx`: its width), every
 *  other one, zero kept, and with ticks on both sides of zero one on each side (a signed COOP's antibonding side, a
 *  mirrored DOS's spin down). The 0 tick at the edge stays when half its label fits in `zeroRoom` px (the seam's gap
 *  less half the band panel's last k label). */
export function seamTicks(a, panelPx = Infinity, zeroRoom = 0) {
  const [lo, hi] = a.range, span = Math.abs(hi - lo) || 1;
  let vals = a.tickvals, text = a.ticktext;
  if (!vals) {
    const step = PX.niceStep(Math.max(Math.abs(lo), Math.abs(hi)));
    vals = [];
    for (let k = Math.ceil(lo / step - 1e-9); k <= Math.floor(hi / step + 1e-9); k++) vals.push(Math.floor(k * step * 1e6 + 0.5) / 1e6);
    text = vals.map((v) => `${v}`);
  }
  let keep = vals.map((v, i) => i).filter((i) => vals[i] - lo > 0.04 * span || (vals[i] === 0 && labelWidth(String(text[i])) / 2 <= zeroRoom));
  if (panelPx < NARROW_PANEL && keep.length > 3) {
    const z = Math.max(0, keep.findIndex((i) => vals[i] === 0)), s = Math.ceil(keep.length / 3);
    const picked = keep.filter((i, j) => (((j - z) % s) + s) % s === 0).slice(0, 3);
    const v = (i) => vals[i];
    // zero and its two neighbors: one label on each side of zero
    keep = v(keep[0]) < 0 && v(keep[keep.length - 1]) > 0 && v(keep[z]) === 0 && !(v(picked[0]) < 0 && v(picked[picked.length - 1]) > 0)
      ? keep.slice(z - 1, z + 2) : picked;
  }
  a.tickvals = keep.map((i) => vals[i]);
  a.ticktext = keep.map((i) => String(text[i]).replace(/-/g, "−"));
  a.tickangle = 0;
}
/** The legend entry of the shaded energies outside the DOS window (CRYSTAL computed no DOS there: no data, not zero
 *  states), in the region's own fill. */
const noDataKey = (ink, grid) => {
  const t = PX.DOS_LAYOUT.no_data;
  return { x: [null], y: [null], xaxis: "x", yaxis: "y", mode: "markers", type: "scatter", meta: "key-no-data",
    name: (t.charAt(0).toUpperCase() + t.slice(1)).replace(" (", "<br>("), legend: "legend", legendrank: 5100, hoverinfo: "skip",
    showlegend: true, marker: { symbol: "square", size: 11, color: PX.rgba(ink, 0.05), line: { color: grid, width: 1 } } };
};

/** The widest tick label plotly is likely to print on a linear axis over [lo, hi] (about 6 steps of 1, 2 or 5 × 10ⁿ),
 *  with a true minus (plotly_bands.tick_guess). */
export function tickGuess(lo, hi) {
  const a = Math.min(lo, hi), b = Math.max(lo, hi), raw = (b - a || 1) / 6, p = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw * (1 - 1e-9));
  const d = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  let best = "";
  for (let k = Math.ceil(a / step - 1e-9); k <= Math.floor(b / step + 1e-9); k++) {
    const v = k * step, s = (Math.abs(v) < 1e-12 ? 0 : v).toFixed(d).replace("-", "−");
    if (labelWidth(s) > labelWidth(best)) best = s;
  }
  return best;
}
/** The margins a figure's text needs (U-132; plotly_bands.style_margins). With a Plot style other than the default
 *  (its text font_delta larger, its ticks maybe outside) or with notes under the DOS panel: each titled axis's title
 *  stands 0.4 × its size off its tick labels (plotly's title.standoff: the title then follows the labels' depth, so a
 *  wide label never meets it); left = the widest energy tick label + 1.6 × the axis title's size + 8 px and bottom =
 *  the k labels' `rows` + 1.6 × the title's size + 8 px, each with the outside ticks' length, never less than before;
 *  plotpresets.js styleFigure later adds 3 and 2 × a font delta over 2, which is taken off here. The default style
 *  without notes keeps plotly's placement and margins, but a DOS axis beside two rows of k labels has its title below them. Returns {base, line}: where the notes under the DOS panel's axis title
 *  start (px below the frame, as drawn) and their line. */
export function styleMargins(lay, preset, PP, rows, yr, notes = 0, dosAxis = null) {
  const pr = PP && preset && preset !== "default" ? PP.get(preset, "band") : null;
  if (!pr && !notes) {
    // the default style: plotly's placement and margins; beside the bands, a second row of k labels puts the DOS title
    // under it (the k labels' margin has room for both)
    const fit = { base: lay.margin.b, line: 13, rows, rowH: 15, standoff: dosAxis === "xaxis2" ? Math.round(0.4 * 14) : null };
    if (fit.standoff !== null && rows > 1 && lay.xaxis2 && lay.xaxis2.title) lay.xaxis2.title = { ...lay.xaxis2.title, standoff: fit.standoff + (rows - 1) * 15 };
    return fit;
  }
  const fd = pr ? pr.font_delta || 0 : 0, tick = pr ? 13 + fd : TICK_FONT, title = 14 + fd;
  const len = pr && pr.ticks === "outside" ? Math.round(4 * pr.frame) : 0, push = fd > 2 ? fd : 0;
  const standoff = Math.round(0.4 * title);
  for (const k of Object.keys(lay)) {
    // the DOS axis beside the bands: its title below the k labels' rows too (they share the bottom margin)
    const off = k === "xaxis2" && dosAxis === "xaxis2" ? (rows - 1) * Math.ceil(1.25 * tick) : 0;
    if (/^[xy]axis\d*$/.test(k) && lay[k] && lay[k].title && (pr || k === dosAxis)) lay[k].title = { ...lay[k].title, standoff: standoff + off };
  }
  const below = Math.ceil(rows * 1.25 * tick + 1.6 * title + 8 + len);
  if (pr) lay.margin.l = Math.max(lay.margin.l, Math.ceil((labelWidth(tickGuess(yr[0], yr[1])) * tick) / TICK_FONT + 1.6 * title + 8 + len) - 3 * push);
  lay.margin.b = Math.max(lay.margin.b, below - 2 * push);
  return { base: below - 6, line: 13 + fd, rows, rowH: Math.ceil(1.25 * tick), standoff };
}
/** How an axis prints its numbers (plotly_bands.axis_numbers): never an SI prefix ("10k" meV, "100μ" states/eV); a
 *  linear axis plain numbers ("−5000"), a log axis powers of ten at the decades, horizontal. */
export const AXIS_NUMBERS = (log) => (log ? { exponentformat: "power", showexponent: "all", dtick: 1, tickangle: 0 } : { exponentformat: "none" });
/** The figure: {traces, layout, legendBase, absShown, dosMode}. `band`, `dos`: the readers' data
 *  (either may be null); `o`: the plot's options (plot.js DEFAULTS.bands). */
export function bandFigure(band, dos, o, env) {
  const dos0 = dos;
  dos = coopOneSet(dos);   // a COOP/COHP whose α and β curves are the same: one set
  const css = env.css, pal = PAL(css), parts = lookParts(env, band);
  // the spin pair and spin down's line style (the look's Color pair, the plot style's scheme by default; β dashed)
  const spin = parts.spin || { up: css("--accent"), down: pal[0], dash: "dash", style: "ink", bands: css("--plot-ink") || css("--text") };
  let absShown = false, dosMode = null;
  // the API's energies as they come (results.py, mace plotting's readers): E - E_F, or with a POTC run
  // E - E_vac with E_F at the vacuum shift (fermi), as mace plotting draws them; nothing is recomputed
  // here. The dotted line marks E_F; a Fermi shift s moves the data by -s, so the axis reads E - (E_F + s)
  // a phonon fort.25 (domain "phonon"): frequencies on the readers' eV scale with no Fermi level, shown in cm⁻¹ (or THz,
  // meV); the DOS in states per unit of frequency; no E_F line, no shift, the window the frequencies' own
  const ph = ((band || dos).domain === "phonon");
  const ref = (band || dos).reference, ef = ph ? 0 : (band || dos).fermi || 0, shift = ph ? 0 : o.shift || 0;
  // in the chosen unit (plotkit)
  // a frequency unit (cm⁻¹, THz) on an electronic plot: eV, the factor and the label alike
  const uName = ph ? (PHONON_UNITS[o.unit] ? o.unit : "cm-1") : ENERGY_UNITS[o.unit] ? o.unit : "eV";
  const f = (ph ? PHONON_UNITS : ENERGY_UNITS)[uName] || 1, unit = L.unit(uName) || "eV";
  // the DOS in states per unit of the energy axis (a phonon DOS per unit of frequency); a COOP/COHP keeps its own axis
  const ds = dos && dos.coop ? 1 : 1 / f;
  const tf = (y) => (y === null ? null : y * f);
  // Plot options › Reference/Labels: the dotted E_F line (and its key), the k-point labels, the spin halves' words
  const efUnknown = !ph && (band || dos).fermi_known === false, showEf = !ph && !efUnknown && o.fermi_line !== false, showK = o.k_labels !== false, showSpin = o.spin_labels !== false;
  // the energy (or frequency) axis is never logarithmic: band energies are signed, so Log Y is the DOS axis
  // (Log DOS on a band + DOS plot) and a band plot alone has none (1.1.6; a saved ylog no longer folds |E|)
  const logE = false;
  const lg = (ys) => (logE ? ys.map((y) => (y === null || y === 0 ? null : Math.abs(y))) : ys);
  absShown = logE;
  const grid = css("--line"), traces = [], shapes = [], annotations = [], keys = [];
  const ink = css("--plot-ink") || css("--text");
  const yr = o.yr || (ph ? phononWindow(band, dos).map((v) => v * f) : [(ef + o.emin) * f, (ef + o.emax) * f]);   // the window is around E_F (mace plotting's too)
  // E_F dotted: a dashed line would read as spin down
  const fermiLine = { color: css("--text-2"), width: 1.2, dash: "dot" };
  const lay = {
    // the legends sit outside the data, in the top and right margins that fitLegends sizes to the
    // legends as drawn (a DOS alone: inside the plot when it covers no curve)
    margin: { l: 58, r: 14, t: 10, b: 42, autoexpand: false }, showlegend: true, hovermode: "closest", dragmode: "zoom",
    legend: legendTop(), ...(env.paper || {}),
    font: { color: css("--text"), size: 12, family: css("--font-sans") },
    modebar: { bgcolor: "rgba(0,0,0,0)", color: css("--text-2"), activecolor: css("--accent") },
    yaxis: { title: { text: efUnknown ? `Energy (${unit}), ${L.SYMBOLS.E_F} not known` : `${logE ? "|" : ""}${ph ? "Frequency" : energyTitle(ref, shift, (band || dos).fermi_label)}${logE ? "|" : ""} (${unit})` },
      type: logE ? "log" : "linear", range: logE ? undefined : yr, autorange: logE ? true : undefined,
      gridcolor: grid, zeroline: false, linecolor: grid, mirror: true, showline: true, ...AXIS_NUMBERS(logE),
      showspikes: true, spikemode: "across", spikethickness: 1, spikecolor: css("--text-3"), spikedash: "dot" },
  };
  const look = dos ? dosLook(dos, env, o) : null, side = look ? look.side : null;
  if (band) {
    lay.xaxis = { domain: dos ? [0, 0.7] : [0, 1],
      range: [band.ticks[0], band.ticks[band.ticks.length - 1]], showgrid: true, gridcolor: css("--border-strong"), zeroline: false,
      showline: true, mirror: true, linecolor: grid, showspikes: true, spikemode: "across", spikethickness: 1,
      spikecolor: css("--text-3"), spikedash: "dot", tickangle: 0 };
    // spin up solid and spin down dashed (Settings › Plots › Spin down line), in the spin pair of the plot style
    const accent = spin.up, downCol = spin.down;
    if (o.xr) lay.xaxis.range = o.xr;
    const tl = tickLayout(band, lay.xaxis.range, dos, env.width, env.marginR);
    lay.xaxis.tickvals = tl["xaxis.tickvals"]; lay.xaxis.ticktext = showK ? tl["xaxis.ticktext"] : tl["xaxis.ticktext"].map(() => ""); lay.margin.b = showK ? tl["margin.b"] : 42;
    // beta over alpha, dashed (as mace plotting draws them): where the two coincide the line reads
    // alternately in both colors, so a spin-polarized run never looks closed-shell; a non-magnetic run
    // (alpha = beta within 10 meV) comes as one set and is drawn once whichever spin is chosen. The
    // legend's Spin keys name them (below)
    if (o.spin !== "down" || !band.spin_polarized) {
      const up = joinBands(band.x, band.up, shift);
      up.ys = lg(up.ys.map(tf));
      traces.push({ x: up.xs, y: up.ys, customdata: up.idx, xaxis: "x", yaxis: "y", mode: "lines", type: "scatter",
        name: band.spin_polarized ? "spin up (α)" : band.spin_identical ? "α = β (non-magnetic)" : "bands",
        showlegend: false, meta: "up", legendrank: 1,
        line: { color: band.spin_polarized ? accent : spin.bands, width: o.width, simplify: false }, hoverinfo: "none" });
      // Band style overlay (a closed-shell run): the same bands again, dashed, in the pair's second color
      if (!band.spin_polarized && spin.style === "overlay") {
        traces.push({ x: up.xs, y: up.ys, customdata: up.idx, xaxis: "x", yaxis: "y", mode: "lines", type: "scatter",
          name: "bands (overlay)", showlegend: false, meta: "overlay", legendrank: 2,
          line: { color: downCol, width: o.width, dash: spin.dash === "solid" ? "dash" : spin.dash, simplify: false }, hoverinfo: "none" });
      }
    }
    if (band.spin_polarized && band.down && o.spin !== "up") {
      const dn = joinBands(band.x, band.down, shift);
      dn.ys = lg(dn.ys.map(tf));
      traces.push({ x: dn.xs, y: dn.ys, customdata: dn.idx, xaxis: "x", yaxis: "y", mode: "lines", type: "scatter",
        name: "spin down (β)", showlegend: false, meta: "down", legendrank: 2,
        line: { color: downCol, width: o.width, dash: spin.dash, simplify: false }, hoverinfo: "none" });
    }
    if (!logE && showEf) shapes.push({ type: "line", xref: "x domain", x0: 0, x1: 1, yref: "y", y0: ef * f, y1: ef * f, editable: true, name: "fermi",
      line: { ...fermiLine } });
  }
  const PP = env.presets;
  const smooth = PX.smoothSigma(parts.look && parts.look.dos_smooth);
  let curves = [], coopInk = null;
  const under = [];
  if (dos) {
    const ax = band ? "xaxis2" : "xaxis", xr = band ? "x2" : "x";
    const dlog = !!o.ylog;
    lay[ax] = { domain: band ? [0.73, 1] : [0, 1], title: { text: dos.axis_title || (dlog ? `|DOS| (states/${unit}, log)` : `DOS (states/${unit})`) }, gridcolor: grid,
      zeroline: true, zerolinecolor: ink, zerolinewidth: 1.2, showline: true, mirror: true, linecolor: grid, ...AXIS_NUMBERS(dlog),
      type: dlog ? "log" : "linear", range: dlog ? undefined : dosRange(dos, shift + yr[0] / f, shift + yr[1] / f, o, look).map((v) => v * ds), autorange: dlog ? true : undefined };
    if (dlog) absShown = true;
    if (!band && o.xr) lay[ax].range = o.xr;
    // a mirrored DOS: magnitudes on both sides of zero
    if (side === "mirrored" && !dlog && lay[ax].range[0] < 0 && lay[ax].range[1] > 0) {
      const tk = PX.mirroredTicks(lay[ax].range[0], lay[ax].range[1]);
      lay[ax].tickvals = tk.vals; lay[ax].ticktext = tk.text;
    }
    // a band + DOS figure: no DOS tick label at the panels' seam, where it crowds the band panel's last k label
    if (band && !dlog) {
      // the plot's width; the band panel's last k label, centered on the seam's left side, 3 % of it away
      const W = (env.width || 900) - 58 - (env.marginR ?? 14);
      const at = (lay.xaxis.tickvals || []).findIndex((v) => Math.abs(v - lay.xaxis.range[1]) < 1e-9);
      const lastK = at >= 0 ? String(lay.xaxis.ticktext[at] || "").split("<br>").pop().trim() : "";
      seamTicks(lay[ax], W * 0.27, 0.03 * W - (lastK ? labelWidth(lastK) / 2 : 0) - 2);
    }
    dosMode = look.mode;
    const dl = "legend", both = side !== "one";
    const fills = PX.spinFills(spin, parts.preset), nfill = PX.neutralFill(spin.bands, parts.preset);
    const ys = dos.energy.map((e) => tf(e - shift));
    const sm = (xs) => (smooth ? PX.gaussSmooth(xs, dos.energy, smooth) : xs);
    // Log DOS: a zero (a gap) is no point, and the total is not filled: plotly joins a "tozerox" fill's
    // segments across the gap (a wedge drawn over the gap), and zero is off a log axis anyway.
    const dx0 = (xs) => (o.ylog ? xs.map((v) => (v === null || v === 0 ? null : Math.abs(v))) : xs);
    const dx = ds !== 1 ? (xs) => dx0(xs).map((v) => (v === null ? null : v * ds)) : dx0;
    const pos = (xs) => xs.map((v) => (v === null ? null : Math.abs(v)));
    // the total first (its fill under the projections), then the projections drawn (look.hidden: the rest)
    const drawn = dos.projections.map((p, k) => [p, k]).filter(([p]) => {
      const st = look.byLabel[p.label];
      return st && st.show && !look.hidden.includes(p.label);
    });
    drawn.sort((a, b) => (look.byLabel[b[0].label].total ? 1 : 0) - (look.byLabel[a[0].label].total ? 1 : 0));
    // a COOP/COHP's spin keys tell α from β by line style alone, in the curve's own ink (the plot's ink for several)
    if (dos.coop) coopInk = drawn.length === 1 ? look.byLabel[drawn[0][0].label].color : ink;
    drawn.forEach(([p, k]) => {
      const st = look.byLabel[p.label], total = st.total, lw = total ? o.width + 0.2 : o.width - 0.2;
      // the total in the spin pair (both spins) or the neutral band color, lightly filled in its own color; the projections in their DOS colors
      const col = total ? (both ? spin.up : spin.bands) : st.color, dcol = total && both ? spin.down : col;
      const dash = st.dash || "solid", name = st.name;
      if (o.spin !== "down") {
        const x = dx(sm(upOf(dos, p, side)));
        traces.push({ x, y: ys, xaxis: xr, yaxis: "y", mode: "lines", type: "scatter", meta: "dos",
          name: both ? `${name} ↑` : name, legendgroup: p.label, legend: dl, showlegend: false, legendrank: 10 + k,
          line: { color: col, width: lw, dash, simplify: false },
          fill: total && !o.ylog ? "tozerox" : "none", fillcolor: total && !o.ylog ? (both ? fills.up : nfill) : undefined, hoverinfo: "none" });
        curves.push([x, ys]);
      }
      // spin down: mirrored (projections in their color, dashed; the total filled in spin down's color) or
      // overlaid on the right in spin down's line style
      if (both && o.spin !== "up") {
        // overlaid, or mirrored with spin down shown alone: on the positive side
        const alone = side === "mirrored" && o.spin === "down";
        const x = dx(sm(side === "overlaid" || alone ? pos(downOf(dos, p)) : downOf(dos, p)));
        const mir = total && side === "mirrored" && !o.ylog;
        traces.push({ x, y: ys, xaxis: xr, yaxis: "y", mode: "lines", type: "scatter",
          meta: "dos", name: `${name} ↓`, legendgroup: p.label, legend: dl, showlegend: false, legendrank: 10 + k,
          line: { color: dcol, width: lw, dash: dash === "solid" ? spin.dash : dash, simplify: false },
          opacity: side === "overlaid" && dash !== "solid" ? 0.65 : undefined,
          fill: mir ? "tozerox" : "none", fillcolor: mir ? fills.down : undefined, hoverinfo: "none" });
        curves.push([x, ys]);
      }
    });
    // the Projections group: a swatch each (the total's in its neutral fill), largest first
    const rank = Object.fromEntries((look.order || []).map((l, i) => [l, i]));
    const sw = drawn.slice().sort((a, b) => {
      const ta = look.byLabel[a[0].label].total, tb = look.byLabel[b[0].label].total;
      if (ta !== tb) return ta ? -1 : 1;
      return (rank[a[0].label] ?? 999) - (rank[b[0].label] ?? 999) || a[1] - b[1];
    });
    sw.forEach(([p], i) => {
      const st = look.byLabel[p.label];
      const fill = st.total ? (both ? PX.rgba(ink, 0.12) : PX.rgba(spin.bands, 0.22)) : st.color;
      const edge = st.total ? (both ? css("--border-strong") : spin.bands) : st.color;
      keys.push({ x: [null], y: [null], xaxis: "x", yaxis: "y", mode: "markers", type: "scatter", name: st.name, meta: "key-proj",
        legend: "legend", legendgroup: "proj", legendrank: 100 + i, customdata: [p.label], hoverinfo: "skip", showlegend: true,
        marker: { symbol: "square", size: 11, color: fill, line: { color: edge, width: 1 } },
        legendgrouptitle: i === 0 ? { text: ph ? "Phonon DOS" : dos.coop ? "Interactions" : "Projections", font: GROUP_TITLE(css) } : undefined });
    });
    // which half is which: words over a mirrored DOS
    if (side === "mirrored" && o.spin === "both" && !dlog && showSpin) {
      // each beside the zero line, on its own side: they never overlap in a narrow DOS panel
      const r = lay[ax].range, z = (0 - r[0]) / (r[1] - r[0]);
      annotations.push({ xref: `${xr} domain`, yref: "paper", x: z, y: 1, xanchor: "left", xshift: 3, yanchor: "bottom", showarrow: false,
        text: "<b>↑ up</b>", font: { size: 11, color: spin.up }, name: "spin-up-label" });
      annotations.push({ xref: `${xr} domain`, yref: "paper", x: z, y: 1, xanchor: "right", xshift: -3, yanchor: "bottom", showarrow: false,
        text: "<b>down ↓</b>", font: { size: 11, color: spin.down }, name: "spin-down-label" });
      // in a narrow pane the modebar (top right, on hover) would cover the words: they get the row below it
      lay.margin.t = Math.max(lay.margin.t, (env.width || 900) < 640 ? 46 : 24);
    }
    if (!logE && showEf) shapes.push({ type: "line", xref: `${xr} domain`, x0: 0, x1: 1, yref: "y", y0: ef * f, y1: ef * f, editable: !band, name: "fermi2",
      line: { ...fermiLine } });
    // CRYSTAL computed the DOS between dos.window's energies only: beyond them is no data (not zero
    // states), shaded lightly and, on a DOS alone, said so
    const y0 = Math.min(yr[0], yr[1]), y1 = Math.max(yr[0], yr[1]);
    const win = dos.window ? dos.window.map((w) => (w - shift) * f) : null;
    const gaps = PX.dosWindowGaps(win, y0, y1);
    // beside a band panel the region is named in the legend, the DOS panel being too narrow for the words
    // (a phonon band + DOS: a note under the DOS panel, the legend beside it being the phonon DOS's alone)
    if (band && gaps.length) {
      if (ph) under.push({ text: PX.DOS_LAYOUT.no_data, name: "no-data-note" });
      else keys.push(noDataKey(ink, grid));
    }
    gaps.forEach(([g0, g1]) => {
      shapes.push({ type: "rect", xref: `${xr} domain`, x0: 0, x1: 1, yref: "y", y0: g0, y1: g1, line: { width: 0 },
        fillcolor: PX.rgba(ink, 0.05), layer: "below", name: "no-data" });
      if (!band && g1 - g0 >= 0.06 * (y1 - y0)) {
        const low = g0 <= y0;
        annotations.push({ xref: `${xr} domain`, yref: "y", x: 0.5, y: low ? g1 : g0, xanchor: "center", yanchor: low ? "top" : "bottom",
          showarrow: false, text: PX.DOS_LAYOUT.no_data, font: { size: 9, color: css("--text-3") }, name: "no-data" });
      }
    });
    // the smoothing is said in the plot (display only), its width in the axis's unit: the sigma is set in eV and
    // applied on the readers' eV scale (dos.energy), a phonon DOS's too; 0.003 eV reads 24.2 cm⁻¹ on a cm⁻¹ axis
    // (a note under the DOS panel's axis title, never inside the frame)
    if (smooth) {
      const sig = sigmaText(smooth, f, unit);
      under.push({ text: band ? `smoothed, σ = ${sig}` : `Gaussian smoothing σ = ${sig} (display only)`, name: "dos-smooth" });
    }
    under.forEach((u) => { u.xref = `${xr} domain`; });
  }
  // the Spin group (keys in the colors and line styles drawn) and, beside it, the bands' own group when
  // the bands are drawn otherwise than the DOS; phonons have no spin: no Spin group (the DOS's own group only)
  const closedWords = (band && !band.spin_polarized && band.spin_identical) || (dos && !dos.spin_polarized && (dos.spin_summed || (dos.coop && dos.spin_identical)))
    ? "α = β (non-magnetic)" : "α = β (closed shell)";
  const hk = ph ? { spin: [], bands: null }
    : halfKeys(band, dos, side, o, spin, closedWords, coopInk ? { ...spin, up: coopInk, down: coopInk, bands: coopInk } : spin);
  const grouped = !!dos;
  const keyOf = (k, i, group, title, meta) => ({ x: [null], y: [null], xaxis: "x", yaxis: "y", mode: "lines", type: "scatter", name: k.name, meta,
    legend: "legend", legendgroup: grouped ? group : undefined, legendrank: (group === "bands" ? 50 : 1) + i, hoverinfo: "skip", showlegend: true,
    line: { color: k.color || ink, width: 2, dash: k.dash },
    legendgrouptitle: grouped && i === 0 ? { text: title, font: GROUP_TITLE(css) } : undefined });
  keys.unshift(...hk.spin.map((k, i) => keyOf(k, i, "spin", "Spin", "key-spin")),
    ...(hk.bands || []).map((k, i) => keyOf(k, i, "bands", "Bands", "key-band")));
  // mace plotting's files have no note line above them: the dotted line gets a legend entry of its own
  if (env.fermiKey && !logE && showEf) {
    keys.push({ x: [null], y: [null], xaxis: "x", yaxis: "y", mode: "lines", type: "scatter", meta: "key-fermi",
      name: L.fermiKey(shift, (band || dos).fermi_label),
      legend: "legend", line: { ...fermiLine }, hoverinfo: "skip", legendrank: 5000 });
  }
  traces.push(...keys);
  // where the legend goes
  if (!dos) {
    // a phonon dispersion alone: one set of branches, no legend
    lay.legend = ph ? legendTop() : legendTop({ title: { text: "Spin", side: "left", font: GROUP_TITLE(css) } });
    if (!keys.length) lay.showlegend = false;
  } else if (band) {
    lay.legend = legendSide({ traceorder: "grouped", tracegroupgap: 8 });
  } else {
    const groups = new Set(keys.map((k) => k.legendgroup).filter(Boolean)).size;
    const box = legendBox(keys.map((k) => k.name), groups, env.width, env.height);
    // a COOP/COHP's legend sits outside the frame (its curves cross the whole signed axis)
    const spot = lay.xaxis.range && !dos.coop ? PX.legendSpot(curves, lay.xaxis.range, yr, box.fw, box.fh) : "outside";
    if (spot === "outside") lay.legend = legendSide({ traceorder: "grouped", tracegroupgap: 8 });
    else lay.legend = { orientation: "v", x: 0.99, xanchor: "right", y: spot === "top" ? 0.99 : smooth ? 0.08 : 0.01, yanchor: spot === "top" ? "top" : "bottom",
      font: { size: 11 }, traceorder: "grouped", tracegroupgap: 8, bgcolor: PX.rgba(css("--plot-bg") || "#ffffff", 0.88), bordercolor: grid, borderwidth: 1 };
  }
  // the margins the plot style's text needs, then the notes under the DOS panel's axis title: below the frame, the
  // bottom margin grown a line each
  const tickB = lay.margin.b;
  const fit = styleMargins(lay, parts.preset, env.presets, band ? (lay.margin.b - 42) / 15 + 1 : 1, yr, under.length, band ? "xaxis2" : "xaxis");
  const notes = under.map((u, i) => ({ i: annotations.length + i, yshift: -(fit.base + fit.line * i) }));
  under.forEach((u, i) => annotations.push({ xref: u.xref, yref: "paper", x: 0.5, y: 0, xanchor: "center", yanchor: "top",
    yshift: -(fit.base + fit.line * i), showarrow: false, text: u.text, font: { size: 10, color: css("--text-2") }, name: u.name }));
  if (under.length) lay.margin.b += fit.line * under.length + 12;   // the last line's box and some air below it
  if (band) BOTTOM_EXTRA.set(dos0 || band, { extra: lay.margin.b - tickB, rows: fit.rows, rowH: fit.rowH, standoff: fit.standoff, notes });
  lay.shapes = shapes;
  if (annotations.length) lay.annotations = annotations;
  return { traces, layout: lay, legendBase: { t: lay.margin.t, r: lay.margin.r }, absShown, dosMode };
}
