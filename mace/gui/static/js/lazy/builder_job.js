/* The Builder's folder rows (BUILDER §8, BK59-BK61; BUILDER_UX_AUDIT.md §3.5): loaded by the generic dialog
 * (builder_dialog.js) for a pool kind, and by the Enumerate panel (builder_enumerate.js).
 *  - a pool build's Work folder (Advanced, under the Name): where the build keeps its work files while it runs
 *    (Packmol's), sent as `out` with every preview and build of the kind; prefilled with the open document's
 *    folder (the served folder without one), adjustable; an empty or outside folder is the server's refusal,
 *    shown under the row;
 *  - the Enumerate panel's Job section: the Job folder (the job's own folder: new, or holding this job for
 *    Resume), Maximum candidates (the common jobs.max_candidates, moved here from the top of the form) and the
 *    estimate's line; the extra footer button (Resume) and the primary's label and reason (Create All N). */
import { loadCss } from "./lazy_util.js";

export const css = loadCss(import.meta.url, "../../css/builder_enumerate.css");
// the server's texts (mace/gui/builder_routes.py NO_OUT, NO_WORK), shown before anything is asked
export const NO_OUT = "{kind} writes a job folder: choose a folder inside the served folder";
export const NO_WORK = "{kind} works in a folder: choose one inside the served folder";
export const say = (text, kind) => text.replace("{kind}", kind.title);
const CAP_KEY = "jobs.max_candidates";

/** The folder of the open document inside the served folder ("." for the served folder itself). */
export function folderOf(H) {
  const d = H.shell().activeDoc(), p = d && !d.untitled && d.path ? String(d.path) : "";
  return p.includes("/") ? p.slice(0, p.lastIndexOf("/")) : ".";
}
const join = (dir, name) => (dir && dir !== "." ? `${dir}/${name}` : name);

/** A folder for a new job: `<source stem or kind>_<kind>_job` in the open document's folder, numbered when one of
 * that name holds files already. */
export function jobFolder(H, kind) {
  const d = H.shell().activeDoc(), short = kind.id.split(".").pop();
  const stem = d && (d.path || d.title) ? String(d.path || d.title).split("/").pop().replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9_.-]+/g, "_") : "";
  const base = join(folderOf(H), `${stem && stem !== short ? `${stem}_` : ""}${short}_job`);
  const used = (p) => (H.files() || []).some((f) => String(f.path).startsWith(`${p}/`));
  let p = base;
  for (let i = 2; used(p) && i < 1000; i += 1) p = `${base}_${i}`;
  return p;
}

/** One folder row: the label, a text field and the line under it for its refusal. */
function folderRow(H, label, value, help, form = false) {
  const row = document.createElement("div"), id = `bld-${label.toLowerCase().replace(/\W+/g, "-")}`;
  // the Job section's rows are the form's (schema_form's .sf-field: the same label column); the Work folder sits
  // with the Name row (builders.css .bld-row)
  row.className = form ? "sf-field bld-folder" : "bld-folder";
  row.innerHTML = form
    ? `<label for="${id}" title="${H.esc(help)}">${H.esc(label)}</label><div class="sf-ctl"><input id="${id}" type="text"
      spellcheck="false" autocomplete="off"></div><p class="bld-field-refusal bld-folder-why" role="alert" hidden></p>`
    : `<label class="bld-row"><span>${H.esc(label)}</span><input type="text" spellcheck="false" autocomplete="off"
      aria-label="${H.esc(label)}" title="${H.esc(help)}"></label><p class="bld-field-refusal bld-folder-why" role="alert" hidden></p>`;
  const input = row.querySelector("input"), why = row.querySelector("p");
  input.value = value;
  return { row, input, why: (text) => { why.textContent = text || ""; why.hidden = !text; }, value: () => input.value.trim() };
}

/* ---------------------------------------------------------------- the Work folder of a pool build */
/** `H` for a pool kind's dialog: each of its preview and build requests carries the Work folder as `out`. */
export function wrap(H, kind) {
  if (kind.enumerates) return H;
  const h = Object.create(H), route = `builder/run/${kind.id}`;
  // the folder's own refusal goes under its row (and opens Advanced), not to the top of the form: answered at
  // once or through the run's task, the same rule
  const place = (e) => {
    const w = h.work, rs = (e && e.data && e.data.refusals) || [], mine = rs.filter((x) => x.axis === "out");
    if (w && mine.length) {
      w.why(mine.map((x) => x.reason).join(" "));
      w.adv.open = true;
      e.data.refusals = rs.filter((x) => x.axis !== "out");
      if (!e.data.refusals.length) e.message = "";
    }
    return e;
  };
  h.api = async (r, o = {}) => {
    const w = h.work;
    if (r !== route || !o.body || "out" in o.body) return H.api(r, o);
    // before the row is drawn (the dialog's first preview): its prefill
    if (!w) return H.api(r, { ...o, body: { ...o.body, out: folderOf(H) } });
    w.why("");
    try {
      return await H.api(r, { ...o, body: { ...o.body, out: w.value() } });
    } catch (e) {
      throw place(e);
    }
  };
  // the dialog's run and the preview pane wait for a 202's task through this host's shell
  h.shell = () => {
    const S = H.shell(), s = Object.create(S);
    s.awaitTask = (rec, onUpdate) => S.awaitTask(rec, onUpdate).catch((e) => { throw place(e); });
    return s;
  };
  return h;
}

/** The Work folder row of a pool kind's dialog (`r`: the frame, or the panel's dialog), in Advanced under the Name. */
export function attach(h, kind, r) {
  const dlg = r && (r.dlg || r);
  if (kind.enumerates || !dlg || !dlg.querySelector || h.work || dlg.dataset.workFolder) return r;
  // at once, in the same task as the dialog (its stylesheet, asked for when this module loaded, follows)
  const w = folderRow(h, "Work folder", folderOf(h), "Where the build keeps its work files while it runs (inside the served folder)");
  w.adv = document.createElement("details");
  w.adv.className = "bld-adv";
  w.adv.innerHTML = "<summary>Advanced</summary>";
  w.adv.appendChild(w.row);
  const out = dlg.querySelector(".bld-out");
  if (out) out.appendChild(w.adv);
  h.work = w;
  dlg.dataset.workFolder = "1";
  // a changed folder asks again (a refused preview waits for a change of the form otherwise)
  w.input.addEventListener("change", () => { const u = dlg.querySelector(".bp-update"); if (u) u.click(); });
  return r;
}

/* ---------------------------------------------------------------- the Enumerate panel's Job section */
/** The Job section after the form (`dlg`'s .bld-params): {el, folder, cap, line(text), ...}. Maximum candidates
 * stands for the form's own jobs.max_candidates field (hidden by this stylesheet), which keeps the value. */
export function jobSection(H, kind, dlg, o = {}) {
  const el = document.createElement("section");
  el.className = "bld-job";
  el.setAttribute("aria-label", "Job");
  el.innerHTML = `<div class="sf-sec-h"><h4>Job</h4></div><p class="bld-note bld-estimate" role="status" aria-live="polite"></p>`;
  const folder = folderRow(H, "Job folder", jobFolder(H, kind), "A new folder for the candidates (inside the served folder), or one that holds this job to resume it", true);
  el.insertBefore(folder.row, el.querySelector(".bld-estimate"));
  const capRow = document.createElement("div");
  capRow.className = "sf-field bld-cap";
  capRow.innerHTML = `<label for="bld-job-cap">Maximum candidates</label><div class="sf-ctl"><input id="bld-job-cap" type="number" min="1" step="1"></div>`;
  el.insertBefore(capRow, el.querySelector(".bld-estimate"));
  const cap = capRow.querySelector("input"), est = el.querySelector(".bld-estimate");
  const own = () => dlg.querySelector(`.bld-form .sf-field[data-key="${CAP_KEY}"] input`);
  const syncCap = () => {
    const i = own();
    if (!i) { capRow.hidden = true; return; }
    capRow.hidden = false;
    if (document.activeElement !== cap) { cap.value = i.value; cap.placeholder = i.placeholder; }
    capRow.querySelector("label").title = (i.closest(".sf-field").querySelector("label") || {}).title || "";
  };
  cap.addEventListener("input", () => {
    const i = own();
    if (!i) return;
    i.value = cap.value;
    i.dispatchEvent(new Event("input", { bubbles: true }));
    i.dispatchEvent(new Event("change", { bubbles: true }));
  });
  const params = dlg.querySelector(".bld-params");
  params.insertAdjacentElement("afterend", el);
  new MutationObserver(syncCap).observe(dlg.querySelector(".bld-form") || params, { childList: true, subtree: true });
  syncCap();
  folder.input.addEventListener("input", () => o.changed && o.changed());
  return { el, folder, cap, line: (text, warn = false) => { est.textContent = text || ""; est.classList.toggle("bld-warn", !!warn); } };
}

/** An extra footer button before the primary (Resume), hidden until shown. */
export function footButton(dlg, label, act) {
  const go = dlg.querySelector(".bld-go"), b = document.createElement("button");
  b.className = "tb-btn-text";
  b.dataset.act = act;
  b.textContent = label;
  b.hidden = true;
  go.insertAdjacentElement("beforebegin", b);
  return b;
}

/** A candidate's thumbnail (the pattern of the gallery's atomsSvg, docs/gallery.js, and the preview pane's): the
 * atoms projected onto the two directions of largest extent, far atoms first, in the element colors. */
export function thumbSvg(H, s, label = "") {
  const M = window.MACE, P = (s && s.cart) || [];
  if (!P.length) return "";
  const ext = [0, 1, 2].map((k) => Math.max(...P.map((p) => p[k])) - Math.min(...P.map((p) => p[k])));
  const [i, j, k] = [0, 1, 2].sort((a, b) => ext[b] - ext[a]), pad = 1.6;
  const xs = P.map((p) => p[i]), ys = P.map((p) => p[j]);
  const x0 = Math.min(...xs) - pad, y1 = Math.max(...ys) + pad, w = Math.max(...xs) + pad - x0, h = y1 - Math.min(...ys) + pad;
  const c = P.map((_, n) => n).sort((a, b) => P[a][k] - P[b][k]).map((n) => `<circle cx="${(P[n][i] - x0).toFixed(2)}" cy="${(y1 - P[n][j]).toFixed(2)}"
    r="${s.symbols[n] === "H" ? 0.3 : 0.55}" fill="${H.esc(M && M.elementColor ? M.elementColor(s.symbols[n]) : "var(--text-3)")}" stroke="var(--text-2)"
    stroke-width="${(Math.max(w, h) / 180).toFixed(3)}"/>`).join("");
  return `<svg class="bld-thumb-svg" viewBox="0 0 ${w.toFixed(2)} ${h.toFixed(2)}" preserveAspectRatio="xMidYMid meet" role="img"
    aria-label="${H.esc(label)}">${c}</svg>`;
}
