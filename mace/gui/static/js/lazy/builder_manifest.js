/* The Builder's entries (BUILDER BK87-BK89, BK108): one command per kind of the kind manifest
 * (api/builder/manifest) that has a placement and no actions of its own (the cell kinds keep the
 * Phase 4 commands), in its placement's category, and the Build menu's part for them: the kinds of
 * the plain "Build" category, then one submenu per "Build: <Name>" category in BK108's order (CATEGORY_ORDER).
 * A kind that cannot run here is grayed with its reason, never hidden. Every command opens its kind's
 * panel (BK109, e.g. builder_swap.js), else the generic dialog (builder_dialog.js). Loaded once after boot, at idle (actions.js). */
import { register, registry } from "../commands.js";
import { setBuilderMenu } from "../actions.js";
import { loadCss } from "./lazy_util.js";

const NEEDS_STRUCTURE = (c) => (c.docKind === "trajectory" ? "Trajectories are view-only. Use Edit This Step" : "Needs a structure");
// placement.when -> the command's rule (actions.js: the Phase 4 builders' and Select Within's texts)
const WHEN = {
  always: {},
  structure: { when: "docKind == structure", reason: NEEDS_STRUCTURE },
  selection: { when: "docEditable && hasSelection", reason: "Select atoms first" },
  material: { when: "selectedMaterial", reason: "Select a material in the Database view" },
};
// UX-BLD1 §1.3b: a "structure" kind that takes some periodicities only (accepts) is grayed on any other one before it
// starts, never refused inside a pool worker; the open document's periodicity is its structure's periodic axes
const PER_TEXT = { 0: "0D", 1: "1D", 2: "2D", 3: "3D" };
function periodicityOf(H) {
  const S = H.shell(), d = S.activeDoc(), s = d && d.kind === "structure" ? H.structureOf(d) : null;
  if (!s) return null;
  if (!s.cell) return 0;
  return Array.isArray(s.pbc) ? s.pbc.filter(Boolean).length : 3;
}
function acceptsRule(H, k) {
  const acc = (k.accepts || []).map(Number);
  const why = acc.length === 1 && acc[0] === 0 ? "Needs a molecule (a 0D structure)"
    : `Needs a ${[...acc].sort((a, b) => b - a).map((p) => PER_TEXT[p]).join(" or ")} structure`;
  return { when: "docKind == structure", enabled: () => acc.includes(periodicityOf(H)),
    reason: (c) => (c.docKind === "structure" ? why : NEEDS_STRUCTURE(c)) };
}
const narrows = (k) => (k.accepts || []).length > 0 && !(k.accepts.length === 4 && [0, 1, 2, 3].every((p) => k.accepts.includes(p)));
// the Build submenus in BK108's order (later categories after them, in manifest order) and each one's icon
const CATEGORY_ORDER = ["Molecule", "Fetch", "Fragments", "Frameworks", "Enumerate", "Generate", "Surfaces", "Nanostructures",
  "Packing", "Polymers", "Biomolecules", "Screen"];
const CATEGORY_ICON = { Molecule: "hexagon", Fetch: "download", Fragments: "scissors", Frameworks: "polyhedron", Enumerate: "list",
  Generate: "zap", Surfaces: "layers", Nanostructures: "orbit", Packing: "boxes", Polymers: "activity", Biomolecules: "link-2", Screen: "filter" };
const FAILED = "The builders could not be listed";
// the failure row's own label (it fits the menu); its tooltip and its description hold the whole text
const FAILED_SHORT = `${FAILED}: the tooltip says why`;

let pending = null, toasted = false, last = null, asking = false;

// a kind grayed because a package or program is missing here (deps.refusal's category)
const missing = (m) => !!m && entries(m).some((k) => (k.refusals || []).some((r) => r.category === "build"));

/** Fetch the manifest once and register its kinds; a second call returns the first one's promise. While a kind
 * is grayed because a package or program is missing, the next Build menu open asks again (one request per open,
 * shared while it runs) and registers the kinds anew, so one installed meanwhile is offered without a restart. */
export function install(H) {
  if (pending && (asking || !missing(last))) return pending;
  return fetchManifest(H);
}

/** The manifest asked again (a license acknowledged in the GUI: the kind it refused is offered now). */
export const reload = (H) => { if (!asking) pending = null; return install(H); };

function fetchManifest(H) {
  asking = true;
  pending = H.api("builder/manifest").then((m) => {
    asking = false;
    const prior = new Map();                // the commands of the last manifest, re-registered with the new rules
    for (const k of last ? entries(last) : []) {
      const id = `build.${k.id}`;
      if (registry.has(id)) { prior.set(id, registry.get(id)); registry.delete(id); }
    }
    last = m;
    const menu = add(H, m);
    for (const [id, c] of prior) if (registry.has(id)) Object.assign(registry.get(id), { keys: c.keys, chords: c.chords });
    menu.retry = missing(m);
    return m;
  }, (e) => {
    asking = false;
    pending = null;                        // the next Build menu open asks again
    setBuilderMenu({ retry: true, items: [{ label: FAILED_SHORT, title: `${FAILED}: ${e.message}`, disabled: true, run: () => {} }] });
    if (!toasted) { toasted = true; H.toast(`${FAILED}: ${e.message}`, "warning"); }
    return null;
  });
  return pending;
}

/** BK109: a kind opens in its resolved panel (js/lazy/<panel>.js), else in the generic dialog. A panel module
 * that does not load (declared before its file exists) opens the generic dialog instead, logged once. */
const unloaded = new Set();
const openKind = (H, k) => (k.panel ? import(`./${k.panel}.js`).then(() => k.panel, (e) => {
  if (!unloaded.has(k.panel)) { unloaded.add(k.panel); console.warn(`Builder panel ${k.panel} did not load (${e.message}); the generic dialog opens`); }
  return "builder_dialog";
}) : Promise.resolve("builder_dialog")).then((m) => H.shell().builder(m, "open", k));

/** The kinds that get a command, in manifest order (BK89). */
export const entries = (m) => (m.kinds || []).filter((k) => k.placement && !(k.action_ids || []).length);

/** The rule the open document sets for kind k (its placement's), whatever its setup: the menu's own rule, which
 * the Needs Setup dialog also reads. */
export const docRule = (H, k) => (k.placement.when === "structure" && narrows(k) ? acceptsRule(H, k) : WHEN[k.placement.when] || WHEN.structure);
/** What a "(needs setup)" entry needs, in a few words: its components, a key, an acknowledgment (deps.how's routes). */
function needsWords(k) {
  const out = [];
  for (const r of k.refusals) {
    const route = (r.how || {}).route;
    const w = route === "key" ? "a Materials Project API key" : route === "acknowledge" ? "an acknowledgment of non-commercial use" : r.value;
    if (w && !out.includes(w)) out.push(w);
  }
  return `Needs ${out.join(", ")}`;
}

function add(H, m) {
  const plain = [], subs = new Map();
  for (const k of entries(m)) {
    const p = k.placement, id = `build.${k.id}`, refs = k.refusals || [];
    // refused only by licenses: enabled, the dialog offers the acknowledgment (F456-30)
    const ack = k.available === false && refs.length > 0 && refs.every((r) => r.fix === "acknowledge" && r.value);
    // refused by a missing component, a key or a license: enabled as "(needs setup)", its run opens the Needs Setup
    // dialog (builder_needs.js), whatever the open document; it says what it needs under its title
    const needs = k.available === false && !ack && refs.length > 0 && refs.every((r) => ["build", "license"].includes(r.category));
    const rule = k.available === false && !ack && !needs
      ? { enabled: () => false, reason: refs.map((r) => r.reason).join("; ") || "Not available here" }
      : ack || needs ? { enabled: () => true } : docRule(H, k);
    const name = p.category.startsWith("Build: ") ? p.category.slice(7) : "";
    if (!registry.has(id)) {
      register({ id, title: (p.menu_title || `${k.title}…`) + (ack ? " (needs acknowledgment)" : needs ? " (needs setup)" : ""), category: p.category,
        icon: CATEGORY_ICON[name] || "", ...rule, desc: "", whyShown: true,
        ...(needs ? { note: needsWords(k), tip: refs.map((r) => r.reason).join("; ") } : {}),
        aliases: [k.id, ...k.title.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean)],
        run: needs ? (ctx) => import("./builder_needs.js").then((n) => n.open(H, k, ctx)) : () => openKind(H, k) });
    }
    const list = name ? (subs.get(name) || subs.set(name, []).get(name)) : plain;
    list.push({ id, order: p.order || 0 });
  }
  const ids = (l) => l.sort((a, b) => a.order - b.order).map((x) => x.id);
  const rank = (label) => { const i = CATEGORY_ORDER.indexOf(label); return i < 0 ? CATEGORY_ORDER.length : i; };
  const cats = [...subs].map((x, i) => [x, i]).sort((a, b) => rank(a[0][0]) - rank(b[0][0]) || a[1] - b[1]).map((x) => x[0]);
  // a long kind title wraps in its menu row instead of being cut (builder_form.css)
  loadCss(import.meta.url, "../../css/builder_form.css");
  const menu = { items: [...ids(plain), ...cats.map(([label, l]) => ({ label, icon: CATEGORY_ICON[label] || "", sub: ids(l) }))] };
  setBuilderMenu(menu);
  H.refresh();
  return menu;
}
