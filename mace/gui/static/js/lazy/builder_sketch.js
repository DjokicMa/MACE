/* Sketch Molecule… (BUILDER §15.2 molecule.sketch, BK109; BUILDER_UX_AUDIT.md §4.2): the generic document-free
 * panel (builder_dialog.js: the form, the live 3D preview, Name, Cancel, Create) with a sketch area at the head of
 * its form column:
 *  - Ketcher set up (the `ketcher` asset, `mace build setup ketcher`): Ketcher in a sandboxed frame
 *    (sandbox="allow-scripts", never allow-same-origin) from the asset path, under the asset policy; each change
 *    asks the frame for its molfile, which fills the Molfile field (carried, not shown) and previews after the
 *    pool kind's delay; Paste SMILES or Molfile… puts a text into the drawing; the last sketch is drawn again;
 *  - not set up (RB8): the Molfile or SMILES box, and one line "Ketcher (the drawing tool) is not set up ·
 *    Set Up Ketcher…", which shows the license, the size and where it goes before anything is downloaded,
 *    runs the setup as a task, then loads the drawing without closing the panel.
 * Messages (protocol "sketch/1", mace/builder/ketcher.py HOST_SCRIPT_TEXT): one is taken only from this panel's
 * own frame window, with origin "null" (the sandbox's opaque origin) and the protocol's shape; molfile text only,
 * at most MAX characters; anything else is dropped without a word. No URL, HTML or script crosses. */
import { open as openDialog } from "./builder_dialog.js";
import { loadCss } from "./lazy_util.js";
import { dialog } from "../ui.js";

const P = "sketch/1", KEY = "sketch.molfile", MAX = 200000, TOOL = "ketcher", OPS = new Set(["ready", "changed", "molfile", "error"]);
// mace/builder/ketcher.py: VERSION, FRAME_QUERY, the archive's size and the kept files' (the e2e test compares them)
export const KETCHER = { version: "3.18.0", downloadMb: 35, diskMb: 32,
  query: "disableMacromoleculesEditor=true&hiddenControls=save,miew,recognize,fullscreen,help,arrows,reaction-plus,"
    + "reaction-mapping-tools,images" };
const HINT_DRAW = "Draw a molecule to see it in 3D", HINT_TYPE = "Paste a molfile or SMILES to see it in 3D";
const NOT_SET = "Ketcher (the drawing tool) is not set up";
const css = loadCss(import.meta.url, "../../css/builder_sketch.css");
let gui = null;

/** The asset path of the Ketcher bundle (the manifest's capability), relative to the page. */
async function assetBase(H) {
  if (!gui) gui = H.api("builder/manifest").then((m) => m.gui, (e) => { gui = null; throw e; });
  const g = await gui;
  return `${g.asset_prefix}${TOOL}/${encodeURIComponent(g.asset_cap)}/`;
}

/** Whether the bundle is set up and passes its check (the host page answers 200; the first request checks every
 * file's SHA-256 against the bundle manifest). */
async function ready(H) {
  try { const r = await fetch((await assetBase(H)) + "mace_host.html", { cache: "no-store", credentials: "same-origin" }); return r.ok; } catch (e) { return false; }
}

/** The text the dialog kept from the last Create (builder_dialog.js keeps each kind's values in this browser). */
function saved(kind) {
  try { return String((JSON.parse(localStorage.getItem(`mace.gui.builder.${kind.id}.v1`) || "{}") || {})[KEY] || ""); } catch (e) { return ""; }
}

/** An empty drawing's molfile: no atoms (V2000 counts line, or V3000 COUNTS 0). */
export const emptyMolfile = (t) => { const l = String(t || "").split(/\r?\n/); return !String(t || "").trim() || /^\s*0\s+0/.test(l[3] || "") && !/V3000/.test(l[3] || "") || /M {2}V30 COUNTS 0 /.test(t); };

/** Open `kind` (molecule.sketch) in this panel. */
export async function open(H, kind) {
  await css;
  const old = document.getElementById(`builder-${kind.id}`), reopened = !!(old && old.open);
  const dlg = await openDialog(H, kind);
  if (!dlg || reopened || dlg.dataset.panel === "builder_sketch") return dlg;
  dlg.dataset.panel = "builder_sketch";
  dlg.classList.add("bsk-dialog");
  const body = dlg.querySelector(".bld-body"), params = dlg.querySelector(".bld-params");
  const area = document.createElement("section");
  area.className = "bsk-area";
  area.setAttribute("aria-label", "Sketch");
  area.innerHTML = `<div class="bsk-head"><span class="bsk-title">Sketch</span><span class="bsk-gap"></span>
      <button type="button" class="tb-btn-text bsk-paste" hidden>Paste SMILES or Molfile…</button></div>
    <div class="bsk-stage"></div><p class="bsk-refusal" role="alert" hidden></p>
    <p class="bsk-line" role="status" hidden></p>`;
  body.insertBefore(area, params);
  const q = (s) => area.querySelector(s), stage = q(".bsk-stage"), line = q(".bsk-line"), refusal = q(".bsk-refusal");
  // the field's text: the form draws it as a one-line input (a molfile's lines lost), so the panel keeps it
  const st = { frame: null, ready: false, mode: "", seq: 0, wanted: 0, timer: 0, errors: [], value: saved(kind), seen: 0, taken: 0 };
  dlg.__sketch = st;

  const row = () => dlg.querySelector(`.sf-field[data-key="${KEY}"]`);
  const box = () => { const r = row(); return r && r.querySelector("[data-part]"); };
  const value = () => st.value;
  /** The form's one-line input as a box that keeps a molfile's lines (the same attributes, the value it held). */
  function ensureBox() {
    const r = row(), b = r && r.querySelector("[data-part]");
    if (!b || b.tagName === "TEXTAREA") return;
    const t = document.createElement("textarea");
    for (const a of b.attributes) if (!["type", "value", "class"].includes(a.name)) t.setAttribute(a.name, a.name === "maxlength" ? String(MAX) : a.value);
    t.className = "sf-mono bsk-box";
    t.rows = 10;
    t.spellcheck = false;
    t.placeholder = "Paste a molfile, or type one line of SMILES";
    t.value = st.value.replace(/[\r\n]/g, "") === b.value ? st.value : b.value;
    st.value = t.value;
    b.replaceWith(t);
  }
  /** The field's value as typing would set it (the form, then the preview's delay). */
  function setValue(text) {
    ensureBox();
    const b = box();
    if (!b || b.value === text) return;
    b.value = st.value = text;
    b.dispatchEvent(new Event("input", { bubbles: true }));
    b.dispatchEvent(new Event("change", { bubbles: true }));
  }
  /** Ketcher mode: the field and its section are carried, not shown; a refusal under the field shows under the sketch. */
  function arrange() {
    ensureBox();
    const r = row();
    if (!r) return;
    const carried = st.mode === "ketcher";
    r.classList.toggle("bsk-carried", carried);
    const sec = r.closest(".sf-sec");
    if (sec && sec.querySelectorAll(".sf-field").length === 1) sec.classList.toggle("bsk-carried", carried);
    const p = r.querySelector(".bld-field-refusal");
    refusal.hidden = !(carried && p);
    refusal.textContent = carried && p ? p.textContent : "";
  }
  new MutationObserver(arrange).observe(params, { childList: true, subtree: true });
  params.addEventListener("input", (e) => { if (e.target === box()) st.value = e.target.value; }, true);
  // the pane's hint for an empty sketch (the frame's "Enter …" text says nothing of drawing)
  const hint = dlg.querySelector(".bp-hint");
  const reword = () => { if (hint && /^Enter molfile or SMILES$/.test(hint.textContent)) hint.textContent = st.mode === "ketcher" ? HINT_DRAW : HINT_TYPE; };
  if (hint) new MutationObserver(reword).observe(hint, { childList: true, characterData: true, subtree: true });

  const send = (m) => { if (st.frame && st.ready) st.frame.contentWindow.postMessage({ ...m, mace: P }, "*"); };
  const ask = () => { clearTimeout(st.timer); st.timer = setTimeout(() => { st.wanted = ++st.seq; send({ op: "get", id: st.wanted }); }, 150); };
  function onMessage(e) {
    const d = e.data;
    if (d && typeof d === "object" && "eventType" in d) return;     // Ketcher's own "init", for its demo pages
    st.seen += 1;
    if (!st.frame || e.source !== st.frame.contentWindow || e.origin !== "null") return;
    if (!d || typeof d !== "object" || Array.isArray(d) || d.mace !== P || !OPS.has(d.op)) return;
    if (d.op === "molfile" && (typeof d.molfile !== "string" || d.molfile.length > MAX || d.id !== st.wanted)) return;
    st.taken += 1;
    if (d.op === "ready") {
      st.ready = true;
      dlg.dataset.sketch = "ready";
      const v = value();
      if (v) send({ op: "set", id: ++st.seq, molfile: v });       // the last sketch, drawn again
    } else if (d.op === "changed") ask();
    else if (d.op === "molfile") setValue(emptyMolfile(d.molfile) ? "" : d.molfile); else if (d.op === "error" && typeof d.message === "string") {
      st.errors.push(d.message.slice(0, 200));
      dlg.dataset.sketchErrors = String(st.errors.length);
    }
  }
  window.addEventListener("message", onMessage);
  dlg.addEventListener("close", () => { window.removeEventListener("message", onMessage); clearTimeout(st.timer); }, { once: true });

  async function loadFrame() {
    const f = document.createElement("iframe");
    f.className = "bsk-frame";
    f.title = "Ketcher, the drawing tool";
    f.setAttribute("sandbox", "allow-scripts");
    f.setAttribute("referrerpolicy", "no-referrer");
    f.src = `${await assetBase(H)}mace_host.html?${KETCHER.query}`;
    st.frame = f;
    st.ready = false;
    stage.replaceChildren(f);
  }
  async function setMode(on) {
    st.mode = on ? "ketcher" : "box";
    dlg.dataset.sketchMode = st.mode;
    q(".bsk-paste").hidden = !on;
    line.hidden = on;
    if (on) await loadFrame();
    else {
      stage.replaceChildren();
      line.innerHTML = `${NOT_SET} · <button type="button" class="tb-btn-text bsk-setup">Set Up Ketcher…</button>`;
      line.querySelector(".bsk-setup").addEventListener("click", () => setUp());
    }
    arrange();
    reword();
    // the panel keeps the focus (Esc closes it; inside the frame Esc is Ketcher's own key)
    const a = document.activeElement;
    if (!a || !dlg.contains(a) || !a.offsetParent) (on ? q(".bsk-paste") : box() || dlg).focus({ preventScroll: true });
  }

  /** Set Up Ketcher…: the license (the setup route's 409), the size and the place first; then the setup task. */
  async function setUp() {
    let lic = null;
    try { await H.api(`builder/setup/${TOOL}`, { body: {} }); } catch (e) { if (e.status === 409) lic = e.data && e.data.license; else { say(`Set Up Ketcher failed: ${e.message}`); return; } }
    if (!lic) { say("Set Up Ketcher failed: the server sent no license"); return; }
    if (!(await confirmSetup(H, lic))) return;
    say(`Setting up Ketcher: downloading ${KETCHER.downloadMb} MB…`, true);
    try {
      await H.apiTask(`builder/setup/${TOOL}`, { accept: true }, () => {});
    } catch (e) {
      say(`Setting up Ketcher stopped: ${e.message}${e.hint ? ` (${e.hint.split("\n").pop()})` : ""}`);
      return;
    }
    if (dlg.open && (await ready(H))) await setMode(true);
    else if (dlg.open) say("Ketcher was downloaded but did not pass its check: run mace build setup ketcher in a terminal");
  }
  function say(text, busy = false) {
    line.hidden = false;
    line.textContent = text;
    line.classList.toggle("bsk-busy", busy);
    if (!busy && st.mode === "box") {
      line.insertAdjacentHTML("beforeend", ' · <button type="button" class="tb-btn-text bsk-setup">Set Up Ketcher…</button>');
      line.querySelector(".bsk-setup").addEventListener("click", () => setUp());
    }
  }

  q(".bsk-paste").addEventListener("click", () => pasteDialog(H, (text) => send({ op: "set", id: ++st.seq, molfile: text })));
  await setMode(await ready(H));
  return dlg;
}

/** The setup confirmation: what is downloaded, under which license, how big, where to; nothing before the click. */
function confirmSetup(H, lic) {
  return new Promise((resolve) => {
    let ok = false;
    const esc = H.esc, k = KETCHER;
    const d = dialog({ id: "bsk-setup-dlg", title: "Set Up Ketcher", narrow: true,
      body: `<p>Ketcher ${esc(k.version)}, the drawing tool for Sketch Molecule, is downloaded once from its GitHub release
        (github.com/epam/ketcher) and checked against its pinned SHA-256. It runs inside this window in a sandboxed frame.</p>
        <table class="bsk-kv"><tr><td>License</td><td><b>${esc(lic.license || "Apache-2.0")}</b>; it contains Indigo (Apache-2.0), compiled to WebAssembly</td></tr>
        <tr><td>Size</td><td>${k.downloadMb} MB download, about ${k.diskMb} MB on disk</td></tr>
        <tr><td>Where</td><td>MACE's Builder data folder, <code>mace-tool/builder/ketcher</code></td></tr></table>
        <p class="bsk-note">${esc(cap(lic.text || ""))}</p>`,
      foot: '<button type="button" class="tb-btn-text" data-r="no">Cancel</button><button type="button" class="tb-btn-text primary" data-r="yes">Download and Set Up</button>',
      onClose: () => resolve(ok) });
    d.querySelectorAll("[data-r]").forEach((b) => b.addEventListener("click", () => { ok = b.dataset.r === "yes"; d.close(); }));
    d.querySelector('[data-r="yes"]').focus();
  });
}

const cap = (t) => (t ? t[0].toUpperCase() + t.slice(1) : t);

/** Paste SMILES or Molfile…: the text goes into the drawing (Ketcher reads either). */
function pasteDialog(H, put) {
  const d = dialog({ id: "bsk-paste-dlg", title: "Paste SMILES or Molfile", narrow: true,
    body: '<label class="bsk-paste-label" for="bsk-paste-text">A SMILES or a molfile</label><textarea id="bsk-paste-text" class="sf-mono bsk-box" rows="10" spellcheck="false"></textarea>',
    foot: '<button type="button" class="tb-btn-text" data-r="no">Cancel</button><button type="button" class="tb-btn-text primary" data-r="yes">Put in the Drawing</button>' });
  const t = d.querySelector("textarea");
  d.querySelector('[data-r="no"]').addEventListener("click", () => d.close());
  d.querySelector('[data-r="yes"]').addEventListener("click", () => {
    const v = t.value.trim();
    if (v && v.length <= MAX) put(t.value);
    d.close();
  });
}
