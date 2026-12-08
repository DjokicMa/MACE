/* Settings › Python packages: the optional-only lines of requirements-optional.txt (mace setup list --page python), each
 * found or not, and the installer of mace setup install python (mace/setup/pyextras.py): the rows to install ticked,
 * the plan asked with POST install/python/plan on every change (what pip runs, sizes, files against the quota, free
 * space, compiler, GPU, licenses), Start only with a plan without problems (it sends the plan's digest), then the live
 * log of POST install/python/run (task_log.js) with Cancel, which removes what the run added. A conda-forge build in a
 * writable conda environment and a Python this server cannot write are Copy rows: MACE runs no line of theirs. */
import { dialog } from "../ui.js";
import { mountPage, cancelRow } from "./install_common.js";
import { runTask } from "./task_log.js";
import { command } from "./builder_needs.js";

const LINE = "Optional Python packages for MACE's features, installed into the Python that runs MACE; the same list as "
  + "<code>mace setup list --page python</code>. Nothing is installed until you press Start.";
const installable = (r) => r.action && r.action.kind === "install" && ["missing", "failed"].includes(r.state);

export function mount(el, H, at) {
  return mountPage(el, H, { page: "python", line: LINE, at,
    buttons: (s, esc) => `<button type="button" class="tb-btn-text primary" data-ins="missing"${(s.rows || []).some(installable) ? "" : " disabled"}>Install Missing…</button>`,
    act: (r, esc) => actionOf(r, esc),
    wire: (host, ctl) => {
      const again = () => ctl.refresh();
      host.querySelector('[data-ins="missing"]').addEventListener("click", () => installer(H, ctl.rows.filter(installable).map((r) => r.id), again, ctl.rows));
      host.querySelectorAll("[data-install]").forEach((b) => b.addEventListener("click", () => installer(H, [b.dataset.install], again, ctl.rows)));
      host.querySelectorAll("[data-cancel]").forEach((b) => b.addEventListener("click", () => cancelRow(H, "install-python").then(again)));
    } });
}

/** A row's action: Install… (the installer, its plan first), Cancel while it installs, else the line to copy. */
export function actionOf(r, esc) {
  const a = r.action || {};
  if (r.state === "installing") return `<button type="button" class="tb-btn-text" data-cancel aria-label="Cancel the install of ${esc(r.label)}">Cancel</button>`;
  if (installable(r)) return `<button type="button" class="tb-btn-text" data-install="${esc(r.id)}" aria-label="Install ${esc(r.label)}…">Install…</button>`;
  if (r.state === "found") return "";
  if (a.command) return `<p class="ins-how small">How to Install</p>${command({ how: a }, esc)}`;
  return a.where ? `<p class="bns-where">${esc(a.where)}</p>` : "";
}

/** The installer, the rows of `pre` ticked (the user unticks any); `after` redraws the page that opened it. */
export async function installer(H, pre, after, known = null) {
  const esc = (t) => H.esc(String(t == null ? "" : t));
  let rows = known;
  if (!rows) {
    try { rows = (await H.api("install/status?page=python")).rows || []; } catch (e) { H.toast(e.message, "error"); return null; }
  }
  const can = rows.filter(installable);
  const body = `<p class="muted">The packages you tick, installed into the Python that runs MACE. Nothing is installed until you press Start.</p>
    <fieldset><legend>Packages</legend><ul class="mlip-pkgs">${can.map((r) => `<li><label class="chk"><input type="checkbox" data-item="${esc(r.id)}"${pre.includes(r.id) ? " checked" : ""}>
      <b>${esc(r.label)}</b> <span class="muted">${esc(r.license)}</span></label></li>`).join("")}</ul></fieldset>
    <div class="mlip-plan ins-plan" id="ins-plan" role="status">Checking…</div><ul class="mlip-warn" id="ins-warn" hidden></ul>
    <pre class="mlip-log" id="ins-log" role="log" hidden aria-label="Install log"></pre><p id="ins-result" hidden></p>`;
  const foot = `<button type="button" class="tb-btn-text" id="ins-cancel">Close</button><button type="button" class="tb-btn-text primary" id="ins-start" disabled>Start</button>`;
  const dlg = dialog({ id: "install-python-dlg", title: "Install Python Packages", body, foot });
  dlg.classList.add("mlip-dlg");
  const q = (sel) => dlg.querySelector(sel);
  // the dialog element is the same at every opening: the last opening's listeners and its plan answers go, or they
  // would set this opening's Start from that plan
  if (dlg.insOpening) dlg.insOpening.abort();
  const on = (dlg.insOpening = new AbortController()).signal;
  let plan = null, running = null, seq = 0, stale = false;
  const items = () => [...dlg.querySelectorAll("[data-item]:checked")].map((x) => x.dataset.item);
  const ready = () => { q("#ins-start").disabled = !!running || !plan || plan.problems.length > 0 || !items().length || !plan.install.length; };
  async function check() {
    const mine = ++seq;
    plan = null; ready();
    const box = q("#ins-plan"), warn = q("#ins-warn");
    warn.hidden = true;
    if (!items().length) { box.className = "mlip-plan ins-plan"; box.textContent = "Choose at least one package."; return; }
    box.className = "mlip-plan ins-plan"; box.textContent = "Checking…";
    try {
      const p = await H.api("install/python/plan", { body: { items: items() } });
      if (mine !== seq || on.aborted) return;
      plan = p;
      box.className = "mlip-plan ins-plan" + (p.problems.length ? " bad" : "");
      const copies = p.rows.filter((r) => r.route !== "install");
      box.innerHTML = `<p>Install into the Python that runs MACE: <code>${esc(p.python)}</code> (<code>${esc(p.target)}</code>; ${esc(p.free)})</p>`
        + p.lines.map((l) => `<p class="ins-runs">${esc(l)}</p>`).join("")
        + (p.dists.length ? `<p>Would install: ${esc(p.dists.map((d) => `${d.name} ${d.version}${d.sdist ? " (from source)" : ""}`).join(", "))}</p>` : "")
        + `<p>${esc(p.size)}</p>` + (p.quota || []).map((l) => `<p>${esc(l)}</p>`).join("")
        + `<p>${esc(p.rows.filter((r) => r.route === "install").map((r) => `${r.dist} (${r.license})`).join(", "))}</p>`
        + (copies.length ? `<p>Not run by MACE:</p><ul>${copies.map((r) => `<li>${esc(r.dist)} (${esc(r.license)}): ${esc(r.where)}${r.command ? ` <code>${esc(r.command)}</code>` : ""}</li>`).join("")}</ul>` : "")
        + (p.problems.length ? `<ul class="ins-problems">${p.problems.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : "");
      warn.hidden = !p.warnings.length;
      warn.innerHTML = p.warnings.map((x) => `<li>${esc(x)}</li>`).join("");
    } catch (e) {
      if (mine !== seq || on.aborted) return;
      box.className = "mlip-plan ins-plan bad"; box.textContent = e.message;
    }
    ready();
  }
  dlg.addEventListener("change", (e) => { if (e.target.matches("[data-item]")) check(); }, { signal: on });
  dlg.addEventListener("mlip-idle", () => {
    running = null; q("#ins-cancel").textContent = "Close";
    q("#ins-result").scrollIntoView({ block: "nearest" });
    dlg.querySelectorAll("[data-item]").forEach((x) => { x.disabled = false; });
    if (stale) { stale = false; check(); } else { plan = null; ready(); }
  }, { signal: on });
  q("#ins-cancel").addEventListener("click", () => { if (running) running.cancel(); else dlg.close(); });
  q("#ins-start").addEventListener("click", () => {
    if (!plan) return;
    dlg.querySelectorAll("[data-item]").forEach((x) => { x.disabled = true; });
    q("#ins-cancel").textContent = "Cancel";
    running = runTask(H, dlg, "install/python/run", { items: items(), digest: plan.digest, accept: true }, { logSel: "#ins-log", resultSel: "#ins-result",
      onDone: (r, out) => {
        out.textContent = [r.text, ...Object.values(r.failed_imports || {})].filter(Boolean).join(" ");
        H.toast(r.text || "Installed", "success");
      },
      onRefresh: () => { if (after) after(); },
      onFail: (e) => { stale = e.status === 409 && !!(e.data && e.data.plan); },
      canceledText: (t) => String(t.log || "").trim().split("\n").pop() || "Canceled." });
    q("#ins-log").scrollIntoView({ block: "nearest" });
    ready();
  });
  check();
  return dlg;
}
