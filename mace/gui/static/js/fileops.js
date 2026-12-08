/* The Explorer's file operations (Marcus, 2026-11-05: "do it in 1.1.7"): New Folder…, Rename…, Move to… (and a drop on a folder row),
 * Move to Trash with Undo, and Empty Trash. Loaded with the first of them (actions.js); the routes are
 * mace/gui/file_routes.py, the Trash dialog js/lazy/trash_dialog.js. A step that cannot be undone, or Move
 * to Trash on more than one item, asks first, naming the count; a single item goes to the Trash at once,
 * with Undo in the notice. Every refusal (a name that exists, a file a job uses) says why. */
import { dialog, esc, icon } from "./ui.js";
import { loadCss } from "./lazy/lazy_util.js";
import * as docprefs from "./docprefs.js";

const M = () => window.MACE;
const css = () => Promise.all([loadCss(import.meta.url, "../css/dialogs.css"), loadCss(import.meta.url, "../css/files.css")]);
/** A drag began in the Explorer: the drop target's look (files.css). */
export const prepare = () => css();
const base = (p) => (p || "").split("/").pop();
const dirOf = (p) => (p && p.includes("/") ? p.slice(0, p.lastIndexOf("/")) : "");
const where = (d) => d || "this folder";
const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
export const SHOW = 5;          // names a confirmation lists (the refusal's five lines too)

/** Ask before a step: resolves true for the primary button. */
export function confirm({ id, title, body, yes, danger = false }) {
  return new Promise((resolve) => {
    let ok = false;
    const d = dialog({ id, title, narrow: true, body,
      foot: `<button class="tb-btn-text" data-r="no">Cancel</button>` +
        `<button class="tb-btn-text ${danger ? "danger" : "primary"}" data-r="yes">${esc(yes)}</button>`,
      onClose: () => resolve(ok) });
    d.classList.add("fo-dlg");
    d.querySelectorAll("[data-r]").forEach((b) => b.addEventListener("click", () => { ok = b.dataset.r === "yes"; d.close(); }));
    // a step that cannot be undone starts on Cancel; the others on their own button
    d.querySelector(danger ? '[data-r="no"]' : '[data-r="yes"]').focus();
  });
}
/** One name, asked in a small dialog (New Folder…, Rename…, Restore As…): resolves the name, or null.
 * `submit(name)` runs on OK and returns an error text to show (the dialog stays), or "" to close. */
export function askName({ id, title, label, value = "", hint = "", yes, submit }) {
  return new Promise((resolve) => {
    let done = null;
    const d = dialog({ id, title, narrow: true,
      body: `<label class="fo-label" for="${id}-name">${esc(label)}</label>
        <input class="field fo-name" id="${id}-name" type="text" spellcheck="false" autocomplete="off" value="${esc(value)}" aria-describedby="${id}-err ${id}-hint">
        ${hint ? `<p class="muted small fo-hint" id="${id}-hint">${esc(hint)}</p>` : `<span id="${id}-hint" hidden></span>`}
        <p class="fo-err" id="${id}-err" role="alert"></p>`,
      foot: `<button class="tb-btn-text" data-r="no">Cancel</button><button class="tb-btn-text primary" data-r="yes">${esc(yes)}</button>`,
      onClose: () => resolve(done) });
    d.classList.add("fo-dlg");
    const input = d.querySelector(".fo-name"), err = d.querySelector(".fo-err"), ok = d.querySelector('[data-r="yes"]');
    // a file's name is picked without its extension, as file managers do
    const dot = value.lastIndexOf(".");
    input.focus();
    input.setSelectionRange(0, dot > 0 ? dot : value.length);
    const go = async () => {
      const name = input.value;
      ok.disabled = true;
      const why = await submit(name).catch((e) => e.message);
      ok.disabled = false;
      if (why) { err.textContent = why; input.setAttribute("aria-invalid", "true"); input.focus(); return; }
      done = name; d.close();
    };
    input.addEventListener("input", () => { err.textContent = ""; input.removeAttribute("aria-invalid"); });
    input.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); go(); } });
    d.querySelector('[data-r="no"]').addEventListener("click", () => d.close());
    ok.addEventListener("click", go);
  });
}

/** The lines of a refusal (409 in_use: one per path, at most five and "… and N more"), else the message. */
function refusal(e) {
  const shown = e && e.data && Array.isArray(e.data.shown) ? e.data.shown : null;
  return shown && shown.length ? shown : [e.message || String(e)];
}
function refused(S, title, e) {
  const lines = refusal(e);
  if (lines.length === 1) { S.toast(`${title}: ${lines[0]}`, "error"); return; }
  const d = dialog({ id: "fo-refused", title, narrow: true,
    body: `<ul class="fo-lines">${lines.map((l) => `<li>${esc(l)}</li>`).join("")}</ul>`,
    foot: `<button class="tb-btn-text primary" data-r="ok">OK</button>` });
  d.classList.add("fo-dlg");
  d.querySelector('[data-r="ok"]').addEventListener("click", () => d.close());
  d.querySelector('[data-r="ok"]').focus();
}
const failedText = (r) => (r && r.failed && r.failed.length ? r.failed.map((f) => f.error).join("; ") : "");
async function reload(S) { try { await M().loadFiles(); } catch (e) { /* the next files-changed lists it */ } }

/* ---------------------------------------------------------------- New Folder… */
export async function newFolder(S, dir = "") {
  await css();
  return askName({ id: "fo-new", title: "New Folder", label: "Name", hint: `In ${where(dir)}`, yes: "Create",
    submit: async (name) => {
      try {
        const r = await M().api("files/mkdir", { body: { dir, name } });
        await reload(S);
        S.toast(`Created ${r.created}`, "success");
        return "";
      } catch (e) { return e.message; }
    } });
}

/* ---------------------------------------------------------------- Rename… */
export async function rename(S, path) {
  await css();
  const old = base(path);
  return askName({ id: "fo-rename", title: `Rename ${old}`, label: "New name", value: old, hint: `In ${where(dirOf(path))}`, yes: "Rename",
    submit: async (name) => {
      if (name === old) return "";
      try {
        const r = await M().api("files/rename", { body: { path, name } });
        afterMove(S, r);
        await reload(S);
        S.toast(`Renamed ${old} to ${name}${r.note ? ` · ${r.note}` : ""}`, "success");
        return "";
      } catch (e) { return refusal(e).join("\n"); }
    } });
}
/* open documents, their view options and the Explorer's picks follow a renamed or moved file (their paths) */
function afterMove(S, r) {
  const moved = (r && r.moved) || {};
  if (!Object.keys(moved).length) return;
  docprefs.carry(moved);          // the server's copy went with the move (file_routes.carry_with)
  if (S.pathsMoved) S.pathsMoved(moved);
  const sel = M().state.selected;
  if (sel && sel.size) {
    const next = new Set();
    for (const p of sel) {
      const hit = Object.keys(moved).find((o) => p === o || p.startsWith(o + "/"));
      next.add(hit ? moved[hit] + p.slice(hit.length) : p);
    }
    M().state.selected = next;
  }
}

/* ---------------------------------------------------------------- Move to… and drops */
export async function move(S, paths, to) {
  const n = paths.length;
  try {
    const r = await S.apiTask("files/move", { paths, to });
    afterMove(S, r);
    await reload(S);
    const k = Object.keys(r.moved || {}).length, bad = failedText(r);
    if (k) S.toast(`Moved ${plural(k, "item")} to ${where(to)}${r.note ? ` · ${r.note}` : ""}`, "success");
    if (bad) S.toast(`Move: ${bad}`, "error");
    return r;
  } catch (e) {
    refused(S, `Move ${plural(n, "item")}`, e);
    return null;
  }
}
/** Move to…: a folder picker over the served folder (the folders holding a picked item, or inside one, are left out). */
export async function moveTo(S, paths) {
  await css();
  let dirs = [];
  try { dirs = (await M().api("files/dirs")).dirs || []; } catch (e) { S.toast(`Move to: ${e.message}`, "error"); return null; }
  const inside = (d) => paths.some((p) => d === p || d.startsWith(p + "/"));
  const here = new Set(paths.map(dirOf));
  const rows = ["", ...dirs].filter((d) => !inside(d));
  const pick = await new Promise((resolve) => {
    let chosen = null;
    const first = rows.find((d) => !here.has(d));
    const list = rows.map((d, k) => {
      const cur = here.size === 1 && here.has(d);
      return `<label class="fo-dir${cur ? " cur" : ""}" data-dir="${esc(d)}"><input type="radio" name="fo-dir" value="${esc(d)}"${d === first ? " checked" : ""}${cur ? " disabled" : ""}>` +
        `${icon("folder")}<span class="nm">${esc(d || "This folder")}</span>${cur ? `<span class="muted small">already here</span>` : ""}</label>`;
    }).join("");
    const d = dialog({ id: "fo-move", title: `Move ${plural(paths.length, "Item")} to…`,
      body: `<input type="search" class="field fo-filter" placeholder="Filter folders" aria-label="Filter folders" autocomplete="off">
        <fieldset class="fo-dirs"><legend class="sr-only">Folders</legend>${list}</fieldset>
        <p class="muted small fo-hint">${esc(paths.length === 1 ? base(paths[0]) : `${base(paths[0])} and ${plural(paths.length - 1, "more")}`)}</p>`,
      foot: `<button class="tb-btn-text" data-r="no">Cancel</button><button class="tb-btn-text primary" data-r="yes"${first === undefined ? " disabled" : ""}>Move Here</button>`,
      onClose: () => resolve(chosen) });
    d.classList.add("fo-dlg", "fo-move-dlg");
    const filt = d.querySelector(".fo-filter");
    filt.addEventListener("input", () => {
      const q = filt.value.trim().toLowerCase();
      d.querySelectorAll(".fo-dir").forEach((el) => { el.hidden = !!q && !(el.dataset.dir || "this folder").toLowerCase().includes(q); });
    });
    d.querySelector('[data-r="no"]').addEventListener("click", () => d.close());
    d.querySelector('[data-r="yes"]').addEventListener("click", () => {
      const r = d.querySelector('input[name="fo-dir"]:checked');
      if (r) { chosen = r.value; d.close(); }
    });
    d.querySelector(".fo-dirs").addEventListener("dblclick", (e) => {
      const r = e.target.closest(".fo-dir") && e.target.closest(".fo-dir").querySelector("input");
      if (r && !r.disabled) { chosen = r.value; d.close(); }
    });
    const checked = d.querySelector('input[name="fo-dir"]:checked');
    if (checked) checked.focus(); else filt.focus();
  });
  return pick === null ? null : move(S, paths, pick);
}

/* ---------------------------------------------------------------- Move to Trash */
/** The trash's summary for a confirmation: where it is, what it holds, whether jobs can be checked here. */
async function trashFacts() {
  try { return await M().api("files/trash"); } catch (e) { return null; }
}
/** ``jobs``: also whether running jobs can be checked here (the Trash dialog); a confirmation leaves it out, since
 * the move's own notice says so only when the items hold a job's files. */
export function factsLines(f, jobs = true) {
  if (!f) return [];
  const out = [];
  if (f.in_scratch) out.push("Trash is in $SCRATCH: its files count against your scratch quota");
  out.push(`The Trash holds ${plural(f.count, "item")} (${plural(f.files_total || 0, "file")})`);
  if (jobs && f.jobs_checked === false) out.push("Running jobs could not be checked here");
  return out;
}
export async function trash(S, paths) {
  if (!paths.length) return null;
  await css();
  if (paths.length > 1) {
    const f = await trashFacts();
    const names = paths.slice(0, SHOW).map((p) => `<li>${esc(p)}</li>`).join("") + (paths.length > SHOW ? `<li class="muted">… and ${paths.length - SHOW} more</li>` : "");
    const ok = await confirm({ id: "fo-trash", title: `Move ${paths.length} Items to Trash?`, yes: "Move to Trash",
      body: `<p>Move ${paths.length} items to Trash?</p><ul class="fo-lines">${names}</ul>` +
        factsLines(f, false).map((l) => `<p class="muted small fo-fact">${esc(l)}</p>`).join("") });
    if (!ok) return null;
  }
  const info = M().state.info || {}, one = paths.length === 1 ? paths[0] : "";
  if (one && !one.includes("/") && info.home && info.root === info.home && !M().state.files.some((f) => f.path === one)) {
    // a top-level folder of the served home asks first, starting on Cancel; nothing moves before the answer and the
    // count arrives while the question is open
    const asked = confirm({ id: "fo-trash-home", title: `Move ${one} to Trash?`, yes: "Move to Trash", danger: true,
      body: `<p>Move ${esc(one)} to Trash? <span class="fo-count">Counting its files…</span> Undo is in the notice; Trash… restores it later.</p>` });
    const sz = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.ceil(b / 1e3)} KB`);
    const put = (t) => { const el = document.querySelector("#fo-trash-home .fo-count"); if (el) el.textContent = t; };
    M().api("files/trash", { body: { paths, measure: true } }).then((m) => put(`It holds ${m.capped ? "more than 100,000 files"
      : `${plural(m.files, "file")} (${sz(m.bytes)})`}.`), () => put("Its files could not be counted."));
    if (!(await asked)) return null;
  }
  let r;
  try { r = await S.apiTask("files/trash", { paths }); } catch (e) { refused(S, `Move to Trash`, e); return null; }
  await reload(S);
  const sel = M().state.selected;
  if (sel) for (const p of r.trashed || []) sel.delete(p);
  const k = (r.ids || []).length, bad = failedText(r);
  if (k) {
    const what = k === 1 ? base(r.trashed[0]) : `${k} items`;
    S.toast(`Moved ${what} to Trash${r.note ? ` · ${r.note}` : ""}`, "success",
      { label: "Undo", ms: 15000, run: () => restore(S, r.ids), extra: { label: "Trash…", run: () => trashDialog(S) } });
  }
  if (bad) S.toast(`Move to Trash: ${bad}`, "error");
  return r;
}
/** Undo, and the Trash dialog's Restore: back where they were. */
export async function restore(S, ids, as = undefined) {
  try {
    const r = await M().api("files/restore", { body: { ids, ...(as ? { as } : {}) } });
    await reload(S);
    const k = (r.restored || []).length, bad = failedText(r);
    if (k) S.toast(k === 1 ? `Restored ${r.restored[0].path}` : `Restored ${k} items`, "success");
    if (bad) S.toast(`Restore: ${bad}`, "error");
    return r;
  } catch (e) {
    S.toast(`Restore: ${e.message}`, "error");
    throw e;
  }
}

/* ---------------------------------------------------------------- the Trash */
export async function trashDialog(S) {
  const m = await import("./lazy/trash_dialog.js");
  return m.open(S, { restore: (ids, as) => restore(S, ids, as), confirm, askName, factsLines });
}
/** Empty Trash: every item of the user's trash, after "Delete N items forever?". */
export async function emptyTrash(S, ids = null) {
  await css();
  const f = await trashFacts();
  const n = ids ? ids.length : (f ? f.count : 0);
  if (!n) { S.toast("The Trash is empty", "info"); return null; }
  const ok = await confirm({ id: "fo-empty", title: "Delete Forever?", yes: "Delete Forever", danger: true,
    body: `<p>Delete ${plural(n, "item")} forever? This cannot be undone.</p>` });
  if (!ok) return null;
  try {
    const r = await M().api("files/trash/empty", { body: ids ? { ids } : {} });
    S.toast(`Deleted ${plural(r.deleted, "item")} forever`, "success");
    return r;
  } catch (e) { S.toast(`Empty Trash: ${e.message}`, "error"); return null; }
}
