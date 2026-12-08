/* The frame of each page of Settings › Install and set up (ML potentials' form, mlip_setup.js): one muted line of what
 * the page is, a state line, the actions row ending in Recheck, then one table per group (Item | Used by | Status |
 * action). The rows are GET install/status?page=<page>'s, the same as mace setup list --page <page>; Recheck asks
 * POST install/recheck, which asks every owner again. A row's status is its word and its reason in text (never only a
 * color or a tooltip); its action is the page's own (spec.act). Opened at a row ("<page>:<row id>"), the page scrolls
 * it into view, focuses its action and marks it for 2 s. Nothing is installed, set up or acknowledged before a click. */
import { loadCss } from "./lazy_util.js";

export const WORDS = { found: "found", missing: "not found", installing: "installing", failed: "failed",
  not_here: "not installable here", needs_ack: "needs your acknowledgment" };
/* each page's groups, in the order the page shows them (mace/setup/status.py GROUPS) */
export const GROUPS = {
  builder: [["packages", "Python packages"], ["environments", "Environments"], ["downloads", "Downloads"], ["programs", "Programs"], ["access", "Data access"]],
  python: [["phonons", "Phonons"], ["export", "Export"], ["isosurfaces", "Isosurfaces"], ["mcp", "MCP"], ["builder", "Builder"]],
  programs: [["codes", "Codes"], ["programs", "Programs"], ["pseudopotentials", "Quantum ESPRESSO pseudopotential families"]],
  access: [["keys", "Keys and sign-ins"], ["acknowledgments", "Acknowledgments"], ["accepted", "Licenses accepted"]],
};

/** A row id as the pages and the Python packages installer name it (status.normalized: PeptideBuilder -> peptidebuilder). */
export const normalized = (name) => String(name || "").toLowerCase().replace(/[-_.]+/g, "-");

/** The page in el: spec = {page, line, buttons(state, esc), act(row, esc, state), wire(host, ctl), at}. Returns its
 * controller {state, rows, refresh(recheck), esc}. */
export async function mountPage(el, H, spec) {
  const esc = (t) => H.esc(String(t == null ? "" : t));
  const ctl = { state: null, rows: [], esc, refresh, page: spec.page };
  await Promise.all([loadCss(import.meta.url, "../../css/mlip.css"), loadCss(import.meta.url, "../../css/install.css")]);
  el.innerHTML = `<p class="muted">Looking at what MACE can use here…</p>`;
  let at = spec.at || null;
  async function refresh(recheck = false) {
    try {
      ctl.state = recheck ? await H.api("install/recheck", { body: { page: spec.page } }) : await H.api(`install/status?page=${spec.page}`);
    } catch (e) { if (el.isConnected) el.innerHTML = `<p class="mlip-note">${esc(e.message)}</p>`; return; }
    ctl.rows = ctl.state.rows || [];
    draw();
  }
  function draw() {
    if (!el.isConnected) return;
    const s = ctl.state, rows = ctl.rows;
    const known = new Set(GROUPS[spec.page].map((g) => g[0]));
    const groups = GROUPS[spec.page].concat([...new Set(rows.map((r) => r.group))].filter((g) => !known.has(g)).map((g) => [g, ""]));
    const found = rows.filter((r) => r.state === "found").length;
    const tables = groups.map(([g, title]) => {
      const rs = rows.filter((r) => r.group === g);
      if (!rs.length) return "";
      return `<h4 class="ins-group" id="ins-g-${esc(spec.page)}-${esc(g)}">${esc(title)}</h4>
        <table class="ins-table" aria-labelledby="ins-g-${esc(spec.page)}-${esc(g)}"><thead><tr><th>Item</th><th>Used by</th><th>Status</th><th></th></tr></thead>
        <tbody>${rs.map((r) => rowHtml(r, s)).join("")}</tbody></table>`;
    }).join("");
    el.innerHTML = `<div class="mlip-pane ins-pane" data-page="${esc(spec.page)}">
      <p class="muted">${spec.line}</p>
      <p class="ins-state">${found} of ${rows.length} found here.</p>
      <div class="mlip-actions">${spec.buttons ? spec.buttons(s, esc) : ""}<button type="button" class="tb-btn-text" data-ins="recheck">Recheck</button></div>
      ${tables}</div>`;
    el.querySelector('[data-ins="recheck"]').addEventListener("click", async (e) => { e.currentTarget.disabled = true; await refresh(true); });
    el.querySelectorAll("[data-copy]").forEach((b) => b.addEventListener("click", () => {
      const code = b.closest(".bns-cmd").querySelector("code").textContent;
      H.copyText(code, `Copied: ${code}`);
    }));
    if (spec.wire) spec.wire(el, ctl);
    if (at) { mark(at); at = null; }
  }
  function rowHtml(r, s) {
    const under = r.state === "found" ? [r.version, r.where].filter(Boolean).join(" in ")
      : r.state === "installing" ? [r.reason, r.where].filter(Boolean).join(": ") : r.reason;
    const seen = r.state === "found" ? "" : (r.state === "failed" && r.where ? `<div class="ins-why small">${esc(r.where)}</div>` : "");
    return `<tr data-row-id="${esc(r.id)}" data-state="${esc(r.state)}"><td><span class="ins-label">${esc(r.label)}</span>
        ${r.license ? `<div class="muted small">${esc(r.license)}</div>` : ""}
        ${r.academic ? '<div class="mlip-academic small"><b>Academic, non-commercial use only</b> (opt-in)</div>' : ""}</td>
      <td class="small">${usedBy(r.used_by || [])}</td>
      <td><span class="mlip-status ins-st ${r.state === "found" ? "ready" : `ins-${esc(r.state)}`}">${esc(WORDS[r.state] || r.state)}</span>
        ${under ? `<div class="${r.state === "found" ? "muted" : "ins-why"} small">${esc(under)}</div>` : ""}${seen}</td>
      <td><div class="ins-act">${spec.act(r, esc, s)}<p class="ins-out small" role="status"></p></div></td></tr>`;
  }
  /* the kinds or commands that use an item: the first three, the rest folded */
  function usedBy(u) {
    if (u.length <= 3) return esc(u.join("; "));
    return `${esc(u.slice(0, 3).join("; "))}<details class="ins-more"><summary>and ${u.length - 3} more</summary>${esc(u.slice(3).join("; "))}</details>`;
  }
  /* the row of id: in view, its action focused, marked for 2 s */
  function mark(id) {
    const tr = [...el.querySelectorAll("tr[data-row-id]")].find((x) => x.dataset.rowId === id);
    if (!tr) return;
    tr.scrollIntoView({ block: "center" });
    const act = tr.querySelector(".ins-act button, .ins-act a[href]");
    if (act) act.focus(); else { tr.tabIndex = -1; tr.focus(); }
    tr.classList.add("ins-mark");
    setTimeout(() => tr.classList.remove("ins-mark"), 2000);
  }
  ctl.out = (id, text) => {
    const tr = [...el.querySelectorAll("tr[data-row-id]")].find((x) => x.dataset.rowId === id);
    if (tr) tr.querySelector(".ins-out").textContent = text;
  };
  await refresh();
  return ctl;
}

/** The running task of a row in state "installing" (the row does not carry it): the Python installer's, or the
 * Builder's setup of that tool. */
export async function cancelRow(H, kind) {
  const { tasks } = await H.api("tasks");
  const t = (tasks || []).find((x) => x.kind === kind && ["queued", "running"].includes(x.state));
  if (t) await H.api(`tasks/${t.id}/cancel`, { body: {} });
  return !!t;
}
