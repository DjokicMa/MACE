/* Settings › Builder tools: every optional component of the Builder (mace setup list --page builder), grouped Python
 * packages, environments, downloads, programs and data access, each with the kinds that use it. The actions are the
 * Needs Setup dialog's own (builder_needs.js, mace/builder/deps.py how): a Python package's Install… opens the Python
 * packages installer with it and its kind-mates ticked; Set Up <tool>… shows the setup's plan and starts it only on
 * Start; Acknowledge and Download… sends the academic acknowledgment only after its own click; a program gets its one
 * runnable line to copy, or its steps and its upstream page; the key and the data acknowledgment link to Data access. */
import { mountPage, cancelRow, normalized } from "./install_common.js";
import { setUp, acknowledge, command } from "./builder_needs.js";

const LINE = "The Builder's optional tools: Python packages, its own environments (PORMAKE, MatterGen), downloads (Ketcher, "
  + "EPINET) and programs. A missing one grays out only the kinds that name it; nothing is installed until you press Start "
  + "(<code>mace setup list --page builder</code>).";

export function mount(el, H, at) {
  return mountPage(el, H, { page: "builder", line: LINE, at,
    act: (r, esc) => actionOf(r, esc),
    wire: (host, ctl) => {
      const byId = (id) => ctl.rows.find((r) => r.id === id);
      const ui = (r) => ({ out: (text) => ctl.out(r.id, text), recheck: () => ctl.refresh(true) });
      host.querySelectorAll("[data-b]").forEach((b) => b.addEventListener("click", async () => {
        const r = byId(b.closest("tr").dataset.rowId), a = r.action, x = { tool: a.tool, how: a, reason: r.reason, value: r.id };
        if (b.dataset.b === "install") {
          // this package and the other missing packages of the kinds that use it, ticked in the Python packages installer
          const mates = ctl.rows.filter((o) => o.group === "packages" && o.action.kind === "install" && o.used_by.some((k) => r.used_by.includes(k)));
          const { installer } = await import("./install_python.js");
          installer(H, [...new Set([r, ...mates].map((o) => normalized(o.label)))], () => ctl.refresh());
        } else if (b.dataset.b === "setup" || b.dataset.b === "acksetup") setUp(H, x, b.dataset.b === "acksetup", ui(r));
        else if (b.dataset.b === "acknowledge") acknowledge(H, x, ui(r));
        else if (b.dataset.b === "page") H.openSettings(a.link);
        else if (b.dataset.b === "cancel") cancelRow(H, `builder.setup.${r.id}`).then(() => ctl.refresh());
      }));
    } });
}

/** A row's control: its route's (the Needs Setup dialog's words), the line to copy, or the page that holds it. */
function actionOf(r, esc) {
  const a = r.action || {}, btn = (k, text, name) => `<button type="button" class="tb-btn-text" data-b="${k}" aria-label="${esc(name)}">${esc(text)}</button>`;
  if (r.state === "installing") return btn("cancel", "Cancel", `Cancel the setup of ${r.label}`);
  if (a.kind === "install") return btn("install", "Install…", `Install ${r.label}…`);
  if (a.kind === "setup") return btn("setup", a.label, a.label);
  if (a.kind === "acksetup") return btn("acksetup", "Acknowledge and Download…", `Acknowledge and Download ${r.label}…`);
  if (a.kind === "acknowledge") return btn("acknowledge", "Acknowledge…", `Acknowledge ${r.label}…`);
  if (a.kind === "link" && String(a.link).includes(":") && !/^https?:/.test(a.link)) {
    return (a.where ? `<p class="bns-where">${esc(a.where)}</p>` : "") + btn("page", a.label, `${a.label}: ${r.label}`);
  }
  if (r.state === "found") return "";
  if (a.command || a.link) return (a.command ? '<p class="ins-how small">How to Install</p>' : "") + command({ how: a }, esc);
  return a.where ? `<p class="bns-where">${esc(a.where)}</p>` : "";
}
