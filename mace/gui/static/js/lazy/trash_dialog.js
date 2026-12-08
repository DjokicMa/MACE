/* File › Trash… (Marcus, 2026-11-06: the trash "should be up to the user and in the settings"): the user's one trash, whichever folder each item came from. Each item: Restore (back
 * where it was; an item of another served folder says which folder to open first) and Delete Forever; the
 * footer's Empty Trash deletes every item. Where the trash is and when it empties are Settings › Files and data
 * (the trash routes: mace/gui/file_routes.py). Loaded on first use. */
import { dialog, esc, icon } from "../ui.js";
import { loadCss } from "./lazy_util.js";

const fmtTime = (iso) => {
  const t = Date.parse(iso || "");
  return Number.isFinite(t) ? new Date(t).toLocaleString("en-US", { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
};
const fmtSize = (n) => (n >= 1073741824 ? `${(n / 1073741824).toFixed(1)} GB` : n >= 1048576 ? `${(n / 1048576).toFixed(1)} MB` : n >= 1024 ? `${(n / 1024).toFixed(1)} KB` : `${n || 0} B`);
const SRC = { settings: "Settings", "site.toml": "site.toml", MACE: "MACE" };
const plural = (n, one) => `${n} ${n === 1 ? one : one + "s"}`;

/** h: {restore(ids, as), confirm, askName, factsLines} from js/fileops.js. */
export async function open(S, h) {
  await Promise.all([loadCss(import.meta.url, "../../css/dialogs.css"), loadCss(import.meta.url, "../../css/files.css")]);
  let state = null;
  const d = dialog({ id: "trash-dlg", title: "Trash",
    body: `<div class="tr-facts"></div><div class="tr-list" role="list" aria-label="Items in the Trash"></div>`,
    foot: `<span class="grow muted small tr-foot"></span><button class="tb-btn-text danger" data-act="empty">${icon("trash-2")}<span>Empty Trash…</span></button>` +
      `<button class="tb-btn-text" data-act="close">Close</button>` });
  d.classList.add("trash-dlg");
  const facts = d.querySelector(".tr-facts"), list = d.querySelector(".tr-list"), foot = d.querySelector(".tr-foot");

  async function load(focusId = null) {
    try { state = await window.MACE.api("files/trash"); }
    catch (e) { list.innerHTML = `<p class="fo-err">${esc(e.message)}</p>`; return; }
    // the server's sentence ("After 7 days, at start": trash.retention_text) read on after "Emptied" (U-174)
    const when = String(state.retention_text || "").replace(/^./, (c) => c.toLowerCase());
    const src = SRC[state.retention_source] || state.retention_source;
    facts.innerHTML = `<p class="small"><span class="muted">Trash folder</span> <code>${esc(state.dir)}</code> <span class="muted">· ${esc(SRC[state.dir_source] || state.dir_source)}</span></p>` +
      `<p class="small tr-when">Emptied ${esc(when)} <span class="muted">· ${esc(src)} (Settings › Files and data)</span></p>` +
      h.factsLines({ ...state, jobs_checked: true }).map((l) => `<p class="muted small fo-fact">${esc(l)}</p>`).join("") +
      (state.warnings || []).map((w) => `<p class="small fo-warn">${icon("triangle-alert")}<span>${esc(w)}</span></p>`).join("");
    if (!state.items.length) {
      // an empty Trash is a sentence, not a list with no item (U-214)
      list.removeAttribute("role");
      list.removeAttribute("aria-label");
      list.innerHTML = `<p class="muted tr-empty">The Trash is empty.</p>`;
    } else {
      list.setAttribute("role", "list");
      list.setAttribute("aria-label", "Items in the Trash");
      list.innerHTML = state.items.map((it) => {
        const from = it.here ? (it.rel.includes("/") ? it.rel.slice(0, it.rel.lastIndexOf("/")) : "this folder") : it.root;
        const why = !it.complete ? "Not complete: its move was cut short, and its original was never removed"
          : !it.here ? `Trashed from ${it.root}: open that folder (File › Open Folder…) to restore it` : "";
        return `<div class="tr-row${it.here ? "" : " other"}" role="listitem" data-id="${esc(it.id)}">
          ${icon(it.kind === "folder" ? "folder" : "file")}
          <div class="tr-meta"><b class="tr-name">${esc(it.name)}</b>
            <span class="muted small">from ${esc(from)} · ${esc(fmtTime(it.trashed_utc))} · ${esc(fmtSize(it.bytes))}${it.kind === "folder" ? ` · ${plural(it.files || 0, "file")}` : ""}${it.host ? ` · ${esc(it.host)}` : ""}</span></div>
          <div class="tr-acts"><button class="tb-btn-text" data-act="restore"${why ? ` aria-disabled="true" title="${esc(why)}"` : ""}>${icon("undo-2")}<span>Restore</span></button>
            <button class="tb-btn-text danger" data-act="delete">Delete Forever</button></div></div>`;
      }).join("");
    }
    foot.textContent = state.items.length ? `${plural(state.count, "item")} · ${fmtSize(state.bytes_total)}` : "";
    d.querySelector('[data-act="empty"]').disabled = !state.items.length;
    const again = focusId && d.querySelector(`.tr-row[data-id="${CSS.escape(focusId)}"] button`);
    (again || d.querySelector(".tr-row button:not([aria-disabled])") || d.querySelector('[data-act="close"]')).focus();
  }

  d.addEventListener("click", async (ev) => {
    const b = ev.target.closest("[data-act]");
    if (!b) return;
    const act = b.dataset.act;
    if (act === "close") { d.close(); return; }
    if (b.getAttribute("aria-disabled") === "true") { S.toast(b.title, "info"); return; }
    if (act === "empty") {
      const n = state ? state.count : 0;
      const ok = await h.confirm({ id: "fo-empty", title: "Delete Forever?", yes: "Delete Forever", danger: true,
        body: `<p>Delete ${plural(n, "item")} forever? This cannot be undone.</p>` });
      if (!ok) return;
      try { const r = await window.MACE.api("files/trash/empty", { body: {} }); S.toast(`Deleted ${plural(r.deleted, "item")} forever`, "success"); }
      catch (e) { S.toast(`Empty Trash: ${e.message}`, "error"); }
      if (d.open) await load(); else open(S, h);
      return;
    }
    const row = b.closest(".tr-row"), id = row && row.dataset.id, it = state && state.items.find((x) => x.id === id);
    if (!it) return;
    if (act === "delete") {
      const ok = await h.confirm({ id: "fo-empty", title: "Delete Forever?", yes: "Delete Forever", danger: true,
        body: `<p>Delete ${esc(it.name)} forever? This cannot be undone.</p>` });
      if (!ok) return;
      try { await window.MACE.api("files/trash/empty", { body: { ids: [id] } }); S.toast(`Deleted ${it.name} forever`, "success"); }
      catch (e) { S.toast(`Delete Forever: ${e.message}`, "error"); }
    } else if (act === "restore") {
      try { await h.restore([id]); }
      catch (e) {
        // the name is taken where it was: offer another name there
        if (e.status === 400 && /already exists/.test(e.message)) {
          await h.askName({ id: "fo-restore-as", title: `Restore ${it.name} As`, label: "New name", value: it.name,
            hint: e.message, yes: "Restore", submit: async (name) => { try { await h.restore([id], name); return ""; } catch (e2) { return e2.message; } } });
        }
      }
    }
    if (!d.open) { open(S, h); return; }
    await load(id);
  });
  await load();
  return d;
}
